"""Node: vision_annotator.

Calls the configured vision model via Ollama with the assembled system prompt
and base64 image, then parses the structured JSON response.

Each call is bounded by ``LLM_TIMEOUT_S`` (default 180 s) via asyncio.wait_for
and capped at ``ANNOTATION_NUM_PREDICT`` tokens to prevent hangs on slow hardware.

Retry logic:
  - On timeout: re-invoke up to ``max_parse_retries`` times with a compact prompt.
  - On malformed JSON: re-invoke with a correction instruction appended.
  - On invalid sentiment label: attempt to fuzzy-correct before retrying.
  - After exhausting retries: record the failure and surface the raw output.

Public API
----------
  vision_annotator        — default async node (baseline, qwen3-vl, think=True)
  build_annotator_node()  — factory: returns a node with custom model/think args
"""

import asyncio
import json
import re
import time
from typing import Callable

from langchain_ollama import ChatOllama

from annotator.config import AnnotatorSettings, annotator_settings
from annotator.nodes.hf_backend import HFBackendError
from annotator.state import AnnotationState, SENTIMENT_LABELS
from persona_generator.logging_config import get_logger

log = get_logger(__name__)

# ── Default LLM (baseline condition) ─────────────────────────────────────────
#
# NOTE — preserved as-is for reproducibility of the published run.
#
# ``ChatOllama`` (langchain-ollama 1.0.1) declares neither ``think`` nor
# ``options`` as fields, and inherits ``extra="ignore"``, so both arguments
# below are silently dropped at construction: ``reasoning`` is the field that
# drives the API's ``think`` flag, and ``seed``/``num_ctx`` are top-level
# fields rather than members of an ``options`` dict.  The published results
# were therefore produced with temperature 0.1 and num_predict -1 applied, but
# with no seed, no explicit num_ctx, and think left at the model default.
#
# Correcting this here would change the published baseline, so the singleton
# keeps its original (effective) behaviour.  ``build_annotator_node`` below
# passes every parameter as a declared field and is what the gemma sanity
# check, the temperature ablation, and the no-persona re-runs use.
_llm = ChatOllama(
    model=annotator_settings.vision_model,
    base_url=annotator_settings.ollama_base_url,
    temperature=0.1,
    num_predict=annotator_settings.annotation_num_predict,
    think=True,
    options={
        "seed":    annotator_settings.random_seed,
        "num_ctx": annotator_settings.num_ctx,
    },
)

# ── Sentiment label normalisation map ────────────────────────────────────────
_SENTIMENT_ALIASES: dict[str, str] = {
    "positive":          "Positive",
    "slightlypositive":  "SlightlyPositive",
    "slightly positive": "SlightlyPositive",
    "neutral":           "Neutral",
    "slightlynegative":  "SlightlyNegative",
    "slightly negative": "SlightlyNegative",
    "negative":          "Negative",
}


def _normalise_sentiment(raw: str) -> str | None:
    key = raw.strip().lower().replace("_", " ")
    for label in SENTIMENT_LABELS:
        if key == label.lower():
            return label
    return _SENTIMENT_ALIASES.get(key)


def _extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise json.JSONDecodeError("No JSON object found in output", text, 0)
    return json.loads(match.group())


# ── Response metadata ─────────────────────────────────────────────────────────

# What the published singleton effectively ran with (see the note on ``_llm``).
_PUBLISHED_RUN_META: dict = {
    "model": annotator_settings.vision_model,
    "backend": "ollama",
    "precision": "ollama",
    "think": None,
    "temperature": 0.1,
    "published_parity": False,
    "published_singleton": True,
}

_META_NUMBERS = (
    "n_input_tokens", "n_output_tokens", "n_reasoning_tokens",
    "generation_ms", "scoring_ms", "think_switchable",
)


def _response_meta(response) -> dict:
    """Per-call metadata of a response, whatever backend produced it.

    The HF backend attaches ``annotation_meta``.  A LangChain message from
    Ollama carries token usage and, when reasoning is on, the reasoning text.
    """
    meta = getattr(response, "annotation_meta", None)
    if meta is not None:
        return dict(meta)

    out: dict = {}
    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        out["n_input_tokens"] = usage.get("input_tokens")
        out["n_output_tokens"] = usage.get("output_tokens")
    reasoning = (getattr(response, "additional_kwargs", None) or {}).get(
        "reasoning_content"
    )
    if reasoning:
        out["reasoning"] = str(reasoning)
    return out


def _pick_label_scores(first: dict | None, last_meta: dict) -> dict | None:
    """Which attempt's label scores describe this annotation.

    Scores read from the prompt alone belong to the first attempt: a retry
    appends a correction to the prompt, and the label distribution of interest
    is the one under the published prompt.  Scores read after a reasoning block
    belong to the attempt whose reasoning produced the accepted answer.
    """
    latest = last_meta.get("label_scores")
    if latest and latest.get("context") == "post_reasoning":
        return latest
    return first or latest


def _generation_record(run_meta: dict | None, meta: dict, duration_ms: int) -> dict:
    """How the response was produced, for the annotation record."""
    record = dict(run_meta or {})
    for key in _META_NUMBERS:
        if meta.get(key) is not None:
            record[key] = meta[key]
    record["reasoning"] = meta.get("reasoning") or ""
    record["latency_ms"] = duration_ms
    return record


# ── Core annotation logic (shared by default node and factory nodes) ──────────

async def _run_annotation(
    state: AnnotationState,
    llm: ChatOllama,
    cfg: AnnotatorSettings,
    run_meta: dict | None = None,
) -> AnnotationState:
    """Execute the annotation retry loop using the given *llm* instance.

    *run_meta* holds what is constant for the node (model, backend, precision,
    reasoning flag, temperature); it is stored with every annotation.
    """
    persona_id    = state["persona_id"]
    image_id      = state["image_id"]
    condition     = state["condition"]
    system_prompt = state["system_prompt"]
    image_b64     = state["image_b64"]

    user_message = [
        {"type": "text",      "text": "What is the sentiment of this image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]
    correction_suffix = ""
    raw_response      = ""
    parse_retries     = 0
    last_meta: dict   = {}
    first_label_scores: dict | None = None
    t0 = time.monotonic()

    for attempt in range(cfg.max_parse_retries + 1):
        parse_retries = attempt

        messages = [
            ("system", system_prompt),
            ("human",  user_message if attempt == 0
                       else [{"type": "text",
                              "text": f"What is the sentiment of this image?{correction_suffix}"},
                             {"type": "image_url",
                              "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]),
        ]

        try:
            response = await asyncio.wait_for(
                llm.ainvoke(messages),
                timeout=cfg.llm_timeout_s,
            )
            raw_response = response.content.strip()
            last_meta = _response_meta(response)
            if first_label_scores is None:
                first_label_scores = last_meta.get("label_scores")
            parsed = _extract_json(raw_response)
        except asyncio.TimeoutError:
            log.warning(
                "annotator_timeout",
                persona_id=persona_id, image_id=image_id,
                condition=condition, attempt=attempt,
                timeout_s=cfg.llm_timeout_s,
            )
            correction_suffix = (
                "\n\nPrevious attempt timed out. "
                "Return ONLY a compact JSON object with keys "
                "'sentiment', 'perceptions', 'caption', 'justification'."
            )
            continue
        except HFBackendError:
            # Infrastructure, not a bad generation.  Abort the whole run: a
            # retry cannot fix missing weights or an occupied GPU, and looping
            # over 5,000 triples would bury the real cause under empty records.
            raise
        except (json.JSONDecodeError, Exception) as exc:
            log.warning(
                "annotator_parse_error",
                persona_id=persona_id, image_id=image_id,
                condition=condition, attempt=attempt,
                error=str(exc), raw=raw_response[:200],
            )
            correction_suffix = (
                "\n\nYour previous response was not valid JSON. "
                "Return ONLY a JSON object with keys "
                "'sentiment', 'perceptions', 'caption', 'justification'."
            )
            continue

        raw_sentiment = parsed.get("sentiment", "")
        sentiment = _normalise_sentiment(raw_sentiment)

        if sentiment is None:
            log.warning(
                "annotator_invalid_sentiment",
                persona_id=persona_id, image_id=image_id,
                condition=condition, attempt=attempt,
                raw_sentiment=raw_sentiment,
            )
            correction_suffix = (
                f"\n\nYour previous 'sentiment' value '{raw_sentiment}' is invalid. "
                f"It must be exactly one of: {list(SENTIMENT_LABELS)}."
            )
            continue

        caption       = str(parsed.get("caption", "")).strip()
        justification = str(parsed.get("justification", "")).strip()

        # A truncated generation frequently yields a well-formed sentiment but
        # an empty caption/justification — the two fields the text analysis is
        # built on.  Without this check such records are written as successes
        # and silently thin out the corpus, since the caller only tests
        # ``predicted_sentiment``.  Retry instead: the same ladder that repairs
        # malformed JSON handles it.
        empty_fields = [
            name for name, value in (("caption", caption),
                                     ("justification", justification))
            if not value
        ]
        if empty_fields:
            log.warning(
                "annotator_empty_text_field",
                persona_id=persona_id, image_id=image_id,
                condition=condition, attempt=attempt,
                empty_fields=empty_fields,
            )
            correction_suffix = (
                f"\n\nYour previous response left {' and '.join(empty_fields)} "
                "empty. Every one of the four keys must have a non-empty value. "
                "Keep the response compact so it is not cut off."
            )
            continue

        duration_ms = int((time.monotonic() - t0) * 1000)
        perceptions = parsed.get("perceptions", [])
        if isinstance(perceptions, str):
            perceptions = [perceptions]

        log.info(
            "annotator_success",
            persona_id=persona_id, image_id=image_id, condition=condition,
            sentiment=sentiment, parse_retries=parse_retries,
            duration_ms=duration_ms,
        )

        return {
            **state,
            "predicted_sentiment":   sentiment,
            "predicted_perceptions": [str(p) for p in perceptions],
            "caption":               caption,
            "justification":         justification,
            "raw_response":          raw_response,
            "parse_retries":         parse_retries,
            "label_scores":          _pick_label_scores(first_label_scores, last_meta),
            "generation":            _generation_record(run_meta, last_meta, duration_ms),
        }

    duration_ms = int((time.monotonic() - t0) * 1000)
    log.error(
        "annotator_failed",
        persona_id=persona_id, image_id=image_id, condition=condition,
        parse_retries=parse_retries, duration_ms=duration_ms,
        raw=raw_response[:300],
    )

    return {
        **state,
        "predicted_sentiment":   "",
        "predicted_perceptions": [],
        "caption":               "",
        "justification":         "",
        "raw_response":          raw_response,
        "parse_retries":         parse_retries,
        "label_scores":          _pick_label_scores(first_label_scores, last_meta),
        "generation":            _generation_record(run_meta, last_meta, duration_ms),
    }


# ── Default node (used by baseline graph) ────────────────────────────────────

async def vision_annotator(state: AnnotationState) -> AnnotationState:
    """Default annotation node — uses baseline LLM singleton (think=True)."""
    return await _run_annotation(state, _llm, annotator_settings, _PUBLISHED_RUN_META)


# ── Factory for custom model / think setting ──────────────────────────────────

def build_annotator_node(
    model: str,
    think: bool,
    cfg: AnnotatorSettings | None = None,
    temperature: float | None = None,
    backend: str = "ollama",
    published_parity: bool = False,
    precision: str = "bf16",
    label_probs: bool = False,
) -> Callable[[AnnotationState], "Coroutine[AnnotationState]"]:
    """Return an async annotation node using *model* and the given *think* flag.

    Every parameter is passed as a **declared** ``ChatOllama`` field.  The class
    inherits ``extra="ignore"``, so anything it does not declare — notably
    ``think`` (the field is ``reasoning``) and ``options`` — is dropped without
    warning.  See the note on the ``_llm`` singleton above.

    No seed is set, deliberately.  All agents of a profile share one system
    prompt, so a fixed seed would make them produce identical annotations and
    collapse within-persona variance to zero.  Unseeded sampling is what makes
    replicate agents meaningful, and matches the published run.

    Args:
        model:       Ollama model tag, e.g. ``'qwen3-vl:8b'``.
        think:       When True, chain-of-thought thinking tokens are generated
                     before the final JSON response.  When False, the model
                     responds directly without a reasoning prefix.
        cfg:         Optional settings override; falls back to the module singleton.
        temperature: Sampling temperature.  Falls back to
                     ``cfg.annotation_temperature`` (0.1) when None.  0.0 is
                     honoured — it is passed through explicitly rather than
                     being treated as unset.
        backend:     ``'ollama'`` (default, as the published run) or ``'hf'``
                     for local bf16 weights via transformers.  With ``'hf'``,
                     *model* is a HuggingFace repo id rather than an Ollama tag.
                     *think* is honoured for models whose chat template supports
                     ``enable_thinking`` (e.g. gemma-4); for others it is a no-op.
        published_parity:
                     Reproduce the *effective* generation settings of the
                     published corpus, so a new model is directly comparable to
                     it.  Only ``temperature`` and ``num_predict`` ever reached
                     Ollama in that run — ``think``, ``num_ctx``, and ``seed``
                     were silently dropped by ChatOllama (see the note on
                     ``_llm``).  Parity therefore leaves all three unset rather
                     than "fixing" them: a corrected parameter would make the
                     new run differ from the corpus it is meant to be compared
                     against.

                     Under ``backend='ollama'`` the match is exact.  Under
                     ``'hf'`` it is as close as the backend permits — the token
                     cap is raised so it never binds (standing in for
                     ``num_predict=-1``), no reasoning prefix is requested, and
                     the full model context is available.  Weight precision
                     still differs (bf16 vs the published Q4_K_M) and cannot be
                     reconciled; note it when reporting.
        precision:   Weight precision under ``'hf'``: ``'bf16'`` (default) or
                     ``'4bit'`` for the large models on a 32 GB card.  Under
                     ``'ollama'`` the precision is whatever the model tag ships.
        label_probs: Under ``'hf'``, also return the probability of each of the
                     five sentiment labels for every request.

    Returns:
        An async callable with the same signature as ``vision_annotator``.
    """
    resolved_cfg = cfg or annotator_settings
    resolved_temp = (
        resolved_cfg.annotation_temperature if temperature is None else temperature
    )

    if backend not in ("ollama", "hf"):
        raise ValueError(f"backend must be 'ollama' or 'hf', got '{backend}'")
    if backend == "ollama" and (label_probs or precision != "bf16"):
        raise ValueError(
            "--label-probs and --precision apply to the hf backend only: Ollama "
            "exposes neither the logits nor a choice of weight precision."
        )

    run_meta = {
        "model": model,
        "backend": backend,
        "precision": precision if backend == "hf" else "ollama",
        "think": think,
        "temperature": resolved_temp,
        "published_parity": published_parity,
    }

    if published_parity and backend == "ollama":
        # Exactly the parameters that took effect in the published run.
        # Nothing else is passed, deliberately: see the docstring.
        llm = ChatOllama(
            model=model,
            base_url=resolved_cfg.ollama_base_url,
            temperature=resolved_temp,
            num_predict=resolved_cfg.annotation_num_predict,
        )
        # ``think`` never reached Ollama in this configuration.
        parity_meta = {**run_meta, "think": None}

        async def _parity_node(state: AnnotationState) -> AnnotationState:
            return await _run_annotation(state, llm, resolved_cfg, parity_meta)

        _parity_node.__name__ = (
            f"vision_annotator_parity_{model.replace(':', '_')}"
        )
        return _parity_node

    if backend == "hf":
        from annotator.nodes.hf_backend import HFVisionChat

        # Token budget: thinking prepends a ~800-token reasoning channel, so it
        # needs its own larger cap.  Otherwise, under parity mirror the published
        # ``num_predict = -1`` with a bound high enough never to bind (annotation
        # JSON runs ~80-120 tokens); the plain path uses the tighter default.
        if think:
            max_new_tokens = resolved_cfg.hf_think_max_new_tokens
        elif published_parity:
            max_new_tokens = resolved_cfg.hf_parity_max_new_tokens
        else:
            max_new_tokens = resolved_cfg.hf_max_new_tokens

        hf_llm = HFVisionChat(
            model_id=model,
            temperature=resolved_temp,
            max_new_tokens=max_new_tokens,
            think=think,
            precision=precision,
            label_probs=label_probs,
        )
        hf_meta = {**run_meta, "max_new_tokens": max_new_tokens}

        async def _hf_node(state: AnnotationState) -> AnnotationState:
            return await _run_annotation(state, hf_llm, resolved_cfg, hf_meta)

        _hf_node.__name__ = (
            f"vision_annotator_hf_{'think' if think else 'no_think'}_"
            f"{model.replace('/', '_')}"
        )
        return _hf_node

    if backend != "ollama":
        raise ValueError(f"backend must be 'ollama' or 'hf', got '{backend}'")

    llm = ChatOllama(
        model=model,
        base_url=resolved_cfg.ollama_base_url,
        temperature=resolved_temp,
        num_predict=resolved_cfg.annotation_num_predict,
        num_ctx=resolved_cfg.num_ctx,
        reasoning=think,
    )

    async def _node(state: AnnotationState) -> AnnotationState:
        return await _run_annotation(state, llm, resolved_cfg, run_meta)

    _node.__name__ = f"vision_annotator_{'think' if think else 'no_think'}_{model.replace(':', '_')}"
    return _node
