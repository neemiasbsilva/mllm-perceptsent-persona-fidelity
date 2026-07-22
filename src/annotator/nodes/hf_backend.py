"""HuggingFace/PyTorch inference backend for the vision annotator.

Ollama is the backend the published experiment used, and it remains the default.
This module adds a second backend for local bf16 weights, which on this
hardware annotates faster than Ollama does once extended reasoning is enabled:
Ollama spends ~800 tokens per call on chain-of-thought before emitting the JSON,
while a direct HF ``generate`` produces the ~80-token answer alone.

Nothing about the *methodology* changes.  ``HFVisionChat`` deliberately mimics
the surface of ``ChatOllama`` that the annotator uses — ``ainvoke(messages)``
returning an object with ``.content`` — so the pipeline keeps the same
LangGraph, the same system prompt from ``prompts.vision``, the same JSON
parse/retry ladder, and the same output schema.  Only the transport differs.

Weights are cached per (model_id, dtype) across calls: a run issues thousands of
generations against one model, and reloading 15 GB from disk each time would
dominate the runtime.
"""

import asyncio
import base64
import io
import threading

from persona_generator.logging_config import get_logger

log = get_logger(__name__)

# (model_id, device) -> (processor, model)
_HF_MODEL_CACHE: dict[tuple[str, str], tuple] = {}
_CACHE_LOCK = threading.Lock()

# torch/transformers sampling reads process-global RNG, and a single GPU cannot
# usefully run two generations at once anyway.  Serialising here keeps the async
# pipeline correct even if it is run with concurrency > 1.
_GENERATE_LOCK = threading.Lock()


class HFBackendError(RuntimeError):
    """Infrastructure failure — bad weights, missing deps, or out of VRAM.

    Distinct from a bad generation.  The annotator's retry ladder deliberately
    lets this propagate: re-attempting a 15 GB model load once per annotation
    turns one clear failure into thousands of empty records and a flood of hub
    requests, while never being able to succeed.
    """


def _resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_hf_model(model_id: str, device: str | None = None):
    """Load and cache the processor/model pair for *model_id*."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    resolved_device = device or _resolve_device()
    key = (model_id, resolved_device)

    with _CACHE_LOCK:
        cached = _HF_MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        log.info("hf_model_load_start", model_id=model_id, device=resolved_device)
        try:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map=resolved_device if resolved_device == "cuda" else None,
            )
            if resolved_device != "cuda":
                model = model.to(resolved_device)
            model.eval()
        except torch.cuda.OutOfMemoryError as exc:
            free, total = torch.cuda.mem_get_info()
            raise HFBackendError(
                f"Out of VRAM loading {model_id}: {free / 2**30:.1f} GiB free of "
                f"{total / 2**30:.1f} GiB. Another job is most likely holding the "
                f"GPU — check `nvidia-smi` and run the experiments sequentially."
            ) from exc
        except Exception as exc:
            raise HFBackendError(
                f"Could not load {model_id}: {exc}"
            ) from exc

        _HF_MODEL_CACHE[key] = (processor, model, resolved_device)
        log.info("hf_model_load_complete", model_id=model_id, device=resolved_device)
        return _HF_MODEL_CACHE[key]


class _Response:
    """Minimal stand-in for a LangChain message, which is read as ``.content``."""

    __slots__ = ("content",)

    def __init__(self, content: str) -> None:
        self.content = content


def _split_messages(messages: list) -> tuple[str, str, str]:
    """Unpack the annotator's message list into (system, user text, image b64).

    The annotator builds messages as
    ``[("system", str), ("human", [{"type": "text", ...},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}])]``.
    """
    system_prompt = ""
    user_text = ""
    image_b64 = ""

    for role, content in messages:
        if role == "system":
            system_prompt = content
            continue
        if isinstance(content, str):
            user_text = content
            continue
        for part in content:
            if part.get("type") == "text":
                user_text = part["text"]
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                image_b64 = url.split(",", 1)[1] if "," in url else url

    return system_prompt, user_text, image_b64


# Gemma-4 closes its reasoning channel with this special token; everything up
# to and including it is chain-of-thought, and the annotation JSON follows.
_THOUGHT_CLOSE_TOKEN = "<channel|>"


class HFVisionChat:
    """``ChatOllama``-shaped wrapper around a local HF image-text-to-text model.

    Args:
        model_id:       HuggingFace repo id, e.g. ``'google/gemma-4-E4B-it'``.
        temperature:    Sampling temperature.  0.0 switches to greedy decoding
                        (``do_sample=False``); transformers warns and ignores a
                        temperature of 0 while sampling, so the distinction is
                        made explicitly here.
        max_new_tokens: Generation cap.  The annotation JSON runs ~80-120
                        tokens; the default leaves room for the longer retry
                        responses without letting a degenerate loop run away.
        think:          When True, request the model's extended-reasoning mode
                        via the chat template's ``enable_thinking`` flag.  The
                        model then emits a reasoning channel before the JSON;
                        ``_generate`` strips it so the caller sees only the
                        answer.  Only models whose chat template honours
                        ``enable_thinking`` (e.g. gemma-4) are affected — for
                        others the flag is a no-op and the two modes coincide.
        device:         Overrides auto-detection (cuda > mps > cpu).
    """

    def __init__(
        self,
        model_id: str,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        think: bool = False,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.think = think
        self.device = device

    def _strip_reasoning(self, gen_ids, processor) -> str:
        """Decode *gen_ids*, dropping any reasoning channel that precedes the JSON.

        Under ``enable_thinking`` gemma-4 emits ``<|channel>thought … <channel|>``
        before the answer.  Slicing in token space (rather than on the decoded
        string) keeps the boundary exact and lets ``skip_special_tokens=True``
        remove every marker in one pass.  If the close token is absent — the
        model answered directly despite the flag — the full generation is
        returned and the annotator's parse ladder handles it.
        """
        tokenizer = processor.tokenizer
        if self.think:
            close_id = tokenizer.convert_tokens_to_ids(_THOUGHT_CLOSE_TOKEN)
            if close_id is not None and close_id != tokenizer.unk_token_id:
                positions = (gen_ids == close_id).nonzero(as_tuple=True)[0]
                if len(positions) > 0:
                    answer_ids = gen_ids[positions[0] + 1:]
                    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
                    if answer.strip():
                        return answer
        return tokenizer.decode(gen_ids, skip_special_tokens=True)

    def _generate(self, messages: list) -> str:
        import torch
        from PIL import Image

        processor, model, device = load_hf_model(self.model_id, self.device)
        system_prompt, user_text, image_b64 = _split_messages(messages)
        image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")

        chat = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        inputs = processor.apply_chat_template(
            chat,
            add_generation_prompt=True,
            enable_thinking=self.think,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        n_in = inputs["input_ids"].shape[-1]

        do_sample = self.temperature > 0
        gen_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        with _GENERATE_LOCK:
            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

        return self._strip_reasoning(output_ids[0, n_in:], processor)

    async def ainvoke(self, messages: list) -> _Response:
        """Async entry point matching ``ChatOllama.ainvoke``."""
        text = await asyncio.to_thread(self._generate, messages)
        return _Response(text)
