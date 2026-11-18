"""HuggingFace/PyTorch inference backend for the vision annotator.

Ollama is the backend the published experiment used, and it remains the default.
This module adds a second backend for local weights, which on this hardware
annotates faster than Ollama does once extended reasoning is enabled: Ollama
spends ~800 tokens per call on chain-of-thought before emitting the JSON, while
a direct HF ``generate`` produces the ~80-token answer alone.

Nothing about the *methodology* changes.  ``HFVisionChat`` deliberately mimics
the surface of ``ChatOllama`` that the annotator uses — ``ainvoke(messages)``
returning an object with ``.content`` — so the pipeline keeps the same
LangGraph, the same system prompt from ``prompts.vision``, the same JSON
parse/retry ladder, and the same output schema.  Only the transport differs.

What the journal extension added
--------------------------------
* **4-bit loading** (``precision="4bit"``) for the 27B to 31B models on a 32 GB
  card.  Full precision (``"bf16"``) stays the default.
* **Label probabilities** (``label_probs=True``): the probability of each of the
  five sentiment labels for the request, read from the logits.  See
  ``label_scoring``.
* **Reasoning split per model family.**  Gemma 4 closes its reasoning channel
  with ``<channel|>`` and Qwen with ``</think>``; whatever precedes the marker
  is kept as reasoning text and the rest is the answer.
* **Per-call metadata** on the response: token counts, reasoning text, timings.
* **Two checks on the first request**, because both failures are silent and
  would invalidate a whole run: the persona text must be present in the prompt
  the model actually receives, and a requested reasoning mode the chat template
  cannot switch is reported.

Weights are cached per (model_id, device, precision) across calls: a run issues
thousands of generations against one model, and reloading 15 GB from disk each
time would dominate the runtime.
"""

import asyncio
import base64
import io
import re
import threading
import time

from annotator.nodes.label_scoring import (
    LabelPlan,
    LabelScoringError,
    build_label_plan,
    score_labels,
)
from annotator.state import SENTIMENT_LABELS
from persona_generator.logging_config import get_logger

log = get_logger(__name__)

PRECISIONS = ("bf16", "4bit")
"""``bf16``: full-precision weights in bfloat16.  ``4bit``: NF4 quantisation with
bitsandbytes, bfloat16 compute — the loading the population-fidelity paper used
for models that do not fit in memory."""

# (model_id, device, precision) -> (processor, model, device)
_HF_MODEL_CACHE: dict[tuple[str, str, str], tuple] = {}
_CACHE_LOCK = threading.Lock()

# torch/transformers sampling reads process-global RNG, and a single GPU cannot
# usefully run two generations at once anyway.  Serialising here keeps the async
# pipeline correct even if it is run with concurrency > 1.
_GENERATE_LOCK = threading.Lock()

# What each loaded backend reported about itself, for the run manifest.
_DESCRIPTIONS: dict[str, dict] = {}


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


def load_hf_model(model_id: str, device: str | None = None, precision: str = "bf16"):
    """Load and cache the processor/model pair for *model_id*.

    Args:
        model_id:  HuggingFace repo id.
        device:    Overrides auto-detection (cuda > mps > cpu).
        precision: ``'bf16'`` (default) or ``'4bit'``; see ``PRECISIONS``.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if precision not in PRECISIONS:
        raise HFBackendError(f"precision must be one of {PRECISIONS}, got '{precision}'")

    resolved_device = device or _resolve_device()
    key = (model_id, resolved_device, precision)

    if precision == "4bit" and resolved_device != "cuda":
        raise HFBackendError(
            "4-bit loading needs a CUDA GPU (bitsandbytes); this machine "
            f"resolved to '{resolved_device}'."
        )

    with _CACHE_LOCK:
        cached = _HF_MODEL_CACHE.get(key)
        if cached is not None:
            return cached

        log.info(
            "hf_model_load_start",
            model_id=model_id, device=resolved_device, precision=precision,
        )
        try:
            processor = AutoProcessor.from_pretrained(model_id)
            if precision == "4bit":
                try:
                    from transformers import BitsAndBytesConfig
                    import bitsandbytes  # noqa: F401 - fail here, with a clear hint
                except ImportError as exc:
                    raise HFBackendError(
                        "4-bit loading needs the bitsandbytes package: "
                        "run `uv sync --group hf` on the GPU machine."
                    ) from exc
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    quantization_config=BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    ),
                    device_map={"": resolved_device},
                )
            else:
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    dtype=torch.bfloat16,
                    device_map=resolved_device if resolved_device == "cuda" else None,
                )
                if resolved_device != "cuda":
                    model = model.to(resolved_device)
            model.eval()
        except HFBackendError:
            raise
        except torch.cuda.OutOfMemoryError as exc:
            free, total = torch.cuda.mem_get_info()
            raise HFBackendError(
                f"Out of VRAM loading {model_id} ({precision}): "
                f"{free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB. Another "
                "job is most likely holding the GPU — check `nvidia-smi` and run "
                "the experiments sequentially. A 27B to 31B model needs "
                "--precision 4bit on a 32 GB card."
            ) from exc
        except Exception as exc:
            raise HFBackendError(
                f"Could not load {model_id}: {exc}"
            ) from exc

        _HF_MODEL_CACHE[key] = (processor, model, resolved_device)
        log.info(
            "hf_model_load_complete",
            model_id=model_id, device=resolved_device, precision=precision,
        )
        return _HF_MODEL_CACHE[key]


def checkpoint_revision(model_id: str) -> str | None:
    """Commit hash of the locally cached snapshot of *model_id*, if resolvable."""
    try:
        from pathlib import Path

        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return None


def loaded_descriptions() -> dict[str, dict]:
    """What every backend used in this process reported about itself."""
    return {key: dict(value) for key, value in _DESCRIPTIONS.items()}


class _Response:
    """Minimal stand-in for a LangChain message, which is read as ``.content``.

    ``annotation_meta`` carries what the annotator node stores beside the
    answer: token counts, reasoning text, timings and label scores.
    """

    __slots__ = ("content", "annotation_meta")

    def __init__(self, content: str, annotation_meta: dict | None = None) -> None:
        self.content = content
        self.annotation_meta = annotation_meta or {}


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


# ── Reasoning ─────────────────────────────────────────────────────────────────

# The token that closes the reasoning block, per model family.  Everything up to
# and including it is chain-of-thought, and the annotation JSON follows.
#   <channel|>  Gemma 4 (reasoning channel)
#   </think>    Qwen thinking checkpoints
REASONING_CLOSE_MARKERS = ("<channel|>", "</think>")


def split_reasoning(gen_ids, tokenizer) -> tuple[str, str, int]:
    """Separate the reasoning block from the answer in a generation.

    Slicing happens in token space, so the boundary is exact and
    ``skip_special_tokens=True`` removes every marker in one pass.

    Returns:
        ``(answer, reasoning, n_reasoning_tokens)``.  When no close marker is
        found, or nothing follows it, the whole generation is the answer and the
        annotator's parse ladder handles it.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for marker in REASONING_CLOSE_MARKERS:
        close_id = tokenizer.convert_tokens_to_ids(marker)
        if close_id is None or close_id == unk_id or isinstance(close_id, list):
            continue
        positions = (gen_ids == close_id).nonzero(as_tuple=True)[0]
        if len(positions) == 0:
            continue
        cut = int(positions[0]) + 1
        answer = tokenizer.decode(gen_ids[cut:], skip_special_tokens=True)
        if answer.strip():
            reasoning = tokenizer.decode(gen_ids[:cut], skip_special_tokens=True)
            return answer, reasoning.strip(), cut
    return tokenizer.decode(gen_ids, skip_special_tokens=True), "", 0


def thinking_switchable(processor) -> bool | None:
    """Whether the chat template reacts to ``enable_thinking``.

    Templates that lack the switch ignore it silently, so a run that asks for
    reasoning on (or off) would get the model's default without any error.
    Returns None when the template cannot be rendered as text.
    """
    chat = [
        {"role": "system", "content": [{"type": "text", "text": "System."}]},
        {"role": "user", "content": [{"type": "text", "text": "Question?"}]},
    ]
    try:
        rendered = [
            processor.apply_chat_template(
                chat, add_generation_prompt=True, enable_thinking=flag, tokenize=False
            )
            for flag in (True, False)
        ]
    except Exception:
        return None
    return rendered[0] != rendered[1]


# ── Prompt checks ─────────────────────────────────────────────────────────────

def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def system_prompt_missing_lines(
    rendered_prompt: str, system_prompt: str, n_lines: int = 3
) -> list[str]:
    """Lines of the system prompt's opening that are absent from the rendered prompt.

    The persona sits in the first lines of the system prompt.  A chat template
    that drops or rewrites the system role would remove it without any error, and
    every persona of the run would then produce the no-persona answer.

    Compares the first *n_lines* non-empty ASCII lines, ignoring whitespace runs.
    """
    haystack = _squash(rendered_prompt)
    probes: list[str] = []
    for line in system_prompt.splitlines():
        candidate = _squash(line)
        if candidate and candidate.isascii():
            probes.append(candidate)
        if len(probes) == n_lines:
            break
    return [probe for probe in probes if probe not in haystack]


def extend_inputs(inputs: dict, new_ids):
    """Append token ids to processor outputs, keeping per-token tensors aligned.

    ``input_ids`` gets the new ids, ``attention_mask`` gets ones, and every other
    per-token tensor (same ``(1, sequence)`` shape, e.g. Gemma 4's
    ``mm_token_type_ids``) gets zeros, the value for a text token.  Image tensors
    are left alone.
    """
    import torch

    old = inputs["input_ids"]
    n_new = int(new_ids.shape[-1])
    if n_new == 0:
        return dict(inputs)
    extended = dict(inputs)
    extended["input_ids"] = torch.cat([old, new_ids.to(old.device, old.dtype)], dim=1)
    for key, value in inputs.items():
        if key == "input_ids" or not torch.is_tensor(value):
            continue
        if value.dim() == 2 and tuple(value.shape) == tuple(old.shape):
            fill = torch.ones if key == "attention_mask" else torch.zeros
            pad = fill((value.shape[0], n_new), dtype=value.dtype, device=value.device)
            extended[key] = torch.cat([value, pad], dim=1)
    return extended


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
                        model then emits a reasoning block before the JSON;
                        ``split_reasoning`` separates the two.  Only models
                        whose chat template honours ``enable_thinking`` (e.g.
                        gemma-4) are affected — for others the flag is a no-op,
                        which the first request reports.
        device:         Overrides auto-detection (cuda > mps > cpu).
        precision:      ``'bf16'`` or ``'4bit'``; see ``PRECISIONS``.
        label_probs:    When True, every response carries the probability of
                        each sentiment label (``annotation_meta['label_scores']``).
        labels:         The label strings to score.
    """

    def __init__(
        self,
        model_id: str,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        think: bool = False,
        device: str | None = None,
        precision: str = "bf16",
        label_probs: bool = False,
        labels: tuple[str, ...] = SENTIMENT_LABELS,
    ) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got '{precision}'")
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.think = think
        self.device = device
        self.precision = precision
        self.label_probs = label_probs
        self.labels = tuple(labels)

        self._checked = False
        self._think_switchable: bool | None = None
        self._label_plan: LabelPlan | None = None
        self._logits_to_keep = True

    # ── Description, for the run manifest ─────────────────────────────────────

    @property
    def description_key(self) -> str:
        return (
            f"{self.model_id}|{self.precision}|think={self.think}"
            f"|t={self.temperature}|label_probs={self.label_probs}"
        )

    def _describe(self, model, device: str) -> dict:
        from importlib.metadata import PackageNotFoundError, version

        def _version(name: str) -> str | None:
            try:
                return version(name)
            except PackageNotFoundError:
                return None

        generation_config = getattr(model, "generation_config", None)
        sampling = {
            name: getattr(generation_config, name, None)
            for name in ("top_k", "top_p", "repetition_penalty")
        }
        plan = self._label_plan
        return {
            "model_id": self.model_id,
            "revision": checkpoint_revision(self.model_id),
            "precision": self.precision,
            "device": device,
            "temperature": self.temperature,
            "do_sample": self.temperature > 0,
            "checkpoint_sampling_defaults": sampling,
            "max_new_tokens": self.max_new_tokens,
            "think_requested": self.think,
            "think_switchable": self._think_switchable,
            "label_probs": self.label_probs,
            "label_scoring_passes": plan.n_passes if plan else None,
            "label_token_ids": (
                {label: list(seq) for label, seq in plan.sequences.items()} if plan else None
            ),
            "versions": {
                name: _version(name)
                for name in ("torch", "transformers", "accelerate", "bitsandbytes")
            },
        }

    # ── First-request checks ──────────────────────────────────────────────────

    def _first_request_checks(self, processor, model, device, inputs, system_prompt) -> None:
        """Verify what cannot be seen from the output alone.  Runs once."""
        tokenizer = processor.tokenizer
        rendered = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)
        missing = system_prompt_missing_lines(rendered, system_prompt)
        if missing:
            raise HFBackendError(
                f"The chat template of {self.model_id} does not carry the system "
                f"prompt into the model input: these opening lines are missing: "
                f"{missing}. Every persona would silently behave like no persona. "
                "Check how this model takes a system role before running it."
            )

        self._think_switchable = thinking_switchable(processor)
        if self._think_switchable is False:
            log.warning(
                "hf_enable_thinking_not_switchable",
                model_id=self.model_id,
                think_requested=self.think,
                hint=(
                    "the chat template ignores enable_thinking; reasoning is "
                    "whatever this checkpoint does by default"
                ),
            )

        if self.label_probs:
            try:
                self._label_plan = build_label_plan(
                    lambda text: tokenizer.encode(text, add_special_tokens=False),
                    self.labels,
                )
            except LabelScoringError as exc:
                raise HFBackendError(
                    f"Cannot score sentiment labels with the tokenizer of "
                    f"{self.model_id}: {exc}"
                ) from exc
            log.info(
                "hf_label_plan",
                model_id=self.model_id,
                passes=self._label_plan.n_passes,
                common_tokens=len(self._label_plan.common),
            )

        _DESCRIPTIONS[self.description_key] = self._describe(model, device)
        self._checked = True

    # ── Label probabilities ───────────────────────────────────────────────────

    def _path_logits(self, model, context_inputs: dict, path: tuple[int, ...]):
        """Next-token logits after the context and after each token of *path*.

        Returns a float32 tensor of shape ``(len(path) + 1, vocabulary)``.
        """
        import torch

        ids = context_inputs["input_ids"]
        new_ids = torch.tensor([list(path)], dtype=ids.dtype, device=ids.device)
        extended = extend_inputs(context_inputs, new_ids)
        n_rows = len(path) + 1

        # Only the last positions are needed.  Asking the model to compute the
        # vocabulary projection for those alone avoids a (sequence × vocabulary)
        # tensor of a few GiB; models that lack the argument get the full pass.
        if self._logits_to_keep:
            try:
                out = model(**extended, logits_to_keep=n_rows)
            except TypeError:
                self._logits_to_keep = False
                out = model(**extended)
        else:
            out = model(**extended)
        return out.logits[0, -n_rows:, :].float()

    def _sampling_warpers(self, model):
        """The logit transforms ``generate`` applies when it samples here.

        Temperature comes from this run; top-k and top-p come from the
        checkpoint's own generation config, which ``generate`` uses because the
        call does not override them.
        """
        from transformers import (
            LogitsProcessorList,
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        config = getattr(model, "generation_config", None)
        top_k = getattr(config, "top_k", None)
        top_p = getattr(config, "top_p", None)
        warpers = LogitsProcessorList()
        if self.temperature != 1.0:
            warpers.append(TemperatureLogitsWarper(self.temperature))
        if top_k:
            warpers.append(TopKLogitsWarper(top_k=int(top_k)))
        if top_p is not None and top_p < 1.0:
            warpers.append(TopPLogitsWarper(top_p=float(top_p)))
        return warpers

    def _score_labels(self, model, context_inputs: dict) -> dict:
        """Label probabilities for one request; see ``label_scoring``."""
        import torch

        plan = self._label_plan
        columns = torch.tensor(
            plan.token_ids, dtype=torch.long, device=context_inputs["input_ids"].device
        )
        raw: dict[tuple[int, ...], object] = {}

        def _logits(path: tuple[int, ...]):
            if path not in raw:
                raw[path] = self._path_logits(model, context_inputs, path)
            return raw[path]

        def _model_rows(path: tuple[int, ...]):
            logp = torch.log_softmax(_logits(path), dim=-1)
            return logp.index_select(1, columns).double().cpu().numpy()

        scores = score_labels(plan, _model_rows)

        # The distribution the sampler draws the label from: the same logits
        # after the temperature, top-k and top-p that generate() applies.  This
        # is what repeated agents of one profile sample, so it replaces them.
        scores["sampled"] = None
        if self.temperature > 0:
            warpers = self._sampling_warpers(model)
            first_id = context_inputs["input_ids"][:, :1]

            def _sampled_rows(path: tuple[int, ...]):
                logits = _logits(path)
                # The warpers work row by row and ignore the token ids; they
                # only need an id tensor with one row per row of logits.
                ids = first_id.expand(logits.shape[0], -1)
                warped = warpers(ids, logits.clone())
                logp = torch.log_softmax(warped, dim=-1)
                return logp.index_select(1, columns).double().cpu().numpy()

            try:
                sampled = score_labels(plan, _sampled_rows)
                scores["sampled"] = {
                    "temperature": self.temperature,
                    "probs": sampled["probs"],
                    "mass": sampled["mass"],
                }
            except LabelScoringError:
                # Every label was cut by top-k/top-p at this temperature: the
                # sampler would not write a valid label after the prefix.
                scores["sampled"] = None
        return scores

    # ── Generation ────────────────────────────────────────────────────────────

    def _generate(self, messages: list) -> tuple[str, dict]:
        import torch
        from PIL import Image

        processor, model, device = load_hf_model(
            self.model_id, self.device, self.precision
        )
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

        if not self._checked:
            self._first_request_checks(processor, model, device, inputs, system_prompt)

        do_sample = self.temperature > 0
        gen_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        label_scores = None
        scoring_ms = None
        with _GENERATE_LOCK:
            with torch.no_grad():
                t0 = time.monotonic()
                output_ids = model.generate(**inputs, **gen_kwargs)
                generation_ms = int((time.monotonic() - t0) * 1000)
                gen_ids = output_ids[0, n_in:]
                answer, reasoning, n_reasoning = split_reasoning(
                    gen_ids, processor.tokenizer
                )

                if self.label_probs:
                    # Without reasoning the label depends on the prompt alone.
                    # With reasoning it depends on what the model just wrote, so
                    # the reasoning tokens join the context.
                    t1 = time.monotonic()
                    try:
                        context = (
                            extend_inputs(dict(inputs), gen_ids[:n_reasoning].unsqueeze(0))
                            if n_reasoning
                            else dict(inputs)
                        )
                        label_scores = self._score_labels(model, context)
                    except torch.cuda.OutOfMemoryError as exc:
                        raise HFBackendError(
                            f"Out of VRAM scoring labels for {self.model_id}: {exc}"
                        ) from exc
                    except LabelScoringError as exc:
                        raise HFBackendError(
                            f"Label scoring failed for {self.model_id}: {exc}"
                        ) from exc
                    label_scores["context"] = "post_reasoning" if n_reasoning else "prompt"
                    scoring_ms = int((time.monotonic() - t1) * 1000)

        meta = {
            "n_input_tokens": int(n_in),
            "n_output_tokens": int(gen_ids.shape[-1]),
            "n_reasoning_tokens": int(n_reasoning),
            "reasoning": reasoning,
            "generation_ms": generation_ms,
            "scoring_ms": scoring_ms,
            "think_switchable": self._think_switchable,
            "label_scores": label_scores,
        }
        return answer, meta

    async def ainvoke(self, messages: list) -> _Response:
        """Async entry point matching ``ChatOllama.ainvoke``."""
        text, meta = await asyncio.to_thread(self._generate, messages)
        return _Response(text, meta)
