import asyncio
import difflib
import json
import re
import time
from typing import Callable

from langchain_ollama import ChatOllama

from annotator.config import AnnotatorSettings, annotator_settings
from annotator.nodes.hf_backend import HFBackendError
from annotator.state import AnnotationState, SENTIMENT_LABELS
from annotator.logging_config import get_logger

log = get_logger(__name__)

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


SENTIMENT_TYPO_CUTOFF = 0.85
SENTIMENT_TYPO_MARGIN = 0.1
SENTIMENT_TYPO_MAX_LENGTH_GAP = 1


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def _closest_sentiment(raw: str) -> str | None:
    key = _letters(raw)
    if not key:
        return None
    ranked = sorted(
        (
            (difflib.SequenceMatcher(None, key, _letters(label)).ratio(), label)
            for label in SENTIMENT_LABELS
        ),
        reverse=True,
    )
    (best, label), (runner_up, _) = ranked[0], ranked[1]
    if abs(len(key) - len(_letters(label))) > SENTIMENT_TYPO_MAX_LENGTH_GAP:
        return None
    if best >= SENTIMENT_TYPO_CUTOFF and best - runner_up >= SENTIMENT_TYPO_MARGIN:
        return label
    return None


def _extract_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise json.JSONDecodeError("No JSON object found in output", text, 0)
    return json.loads(match.group())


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
    "generation_ms", "scoring_ms", "think_switchable", "reasoning_unfinished",
)


def _response_meta(response) -> dict:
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
    latest = last_meta.get("label_scores")
    if latest and latest.get("context") == "post_reasoning":
        return latest
    return first or latest


def _generation_record(run_meta: dict | None, meta: dict, duration_ms: int) -> dict:
    record = dict(run_meta or {})
    for key in _META_NUMBERS:
        if meta.get(key) is not None:
            record[key] = meta[key]
    record["reasoning"] = meta.get("reasoning") or ""
    record["latency_ms"] = duration_ms
    return record


async def _run_annotation(
    state: AnnotationState,
    llm: ChatOllama,
    cfg: AnnotatorSettings,
    run_meta: dict | None = None,
) -> AnnotationState:
    persona_id    = state["persona_id"]
    image_id      = state["image_id"]
    condition     = state["condition"]
    system_prompt = state["system_prompt"]
    image_b64     = state["image_b64"]

    user_message = [
        {"type": "text",      "text": "What is the sentiment of this image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]
    published = bool(run_meta) and bool(
        run_meta.get("published_parity") or run_meta.get("published_singleton")
    )
    correct_typos = cfg.sentiment_typo_correction and not published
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
            raise
        except (json.JSONDecodeError, Exception) as exc:
            log.warning(
                "annotator_parse_error",
                persona_id=persona_id, image_id=image_id,
                condition=condition, attempt=attempt,
                error=str(exc), raw=raw_response[:200],
            )
            correction_suffix = (
                "\n\nYour previous reasoning ran out of room before the answer. "
                "Reason briefly, then return ONLY a JSON object with keys "
                "'sentiment', 'perceptions', 'caption', 'justification'."
                if last_meta.get("reasoning_unfinished") else
                "\n\nYour previous response was not valid JSON. "
                "Return ONLY a JSON object with keys "
                "'sentiment', 'perceptions', 'caption', 'justification'."
            )
            continue

        raw_sentiment = parsed.get("sentiment", "")
        sentiment = _normalise_sentiment(raw_sentiment)
        corrected_from = None

        if sentiment is None and correct_typos:
            sentiment = _closest_sentiment(raw_sentiment)
            if sentiment is not None:
                corrected_from = raw_sentiment
                log.warning(
                    "annotator_sentiment_corrected",
                    persona_id=persona_id, image_id=image_id,
                    condition=condition, attempt=attempt,
                    raw_sentiment=raw_sentiment, sentiment=sentiment,
                )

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

        generation = _generation_record(run_meta, last_meta, duration_ms)
        if corrected_from is not None:
            generation["sentiment_corrected_from"] = corrected_from

        return {
            **state,
            "predicted_sentiment":   sentiment,
            "predicted_perceptions": [str(p) for p in perceptions],
            "caption":               caption,
            "justification":         justification,
            "raw_response":          raw_response,
            "parse_retries":         parse_retries,
            "label_scores":          _pick_label_scores(first_label_scores, last_meta),
            "generation":            generation,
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


async def vision_annotator(state: AnnotationState) -> AnnotationState:
    return await _run_annotation(state, _llm, annotator_settings, _PUBLISHED_RUN_META)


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
        llm = ChatOllama(
            model=model,
            base_url=resolved_cfg.ollama_base_url,
            temperature=resolved_temp,
            num_predict=resolved_cfg.annotation_num_predict,
        )
        parity_meta = {**run_meta, "think": None}

        async def _parity_node(state: AnnotationState) -> AnnotationState:
            return await _run_annotation(state, llm, resolved_cfg, parity_meta)

        _parity_node.__name__ = (
            f"vision_annotator_parity_{model.replace(':', '_')}"
        )
        return _parity_node

    if backend == "hf":
        from annotator.nodes.hf_backend import HFVisionChat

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
