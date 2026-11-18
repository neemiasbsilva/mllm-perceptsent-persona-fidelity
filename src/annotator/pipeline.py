"""Async batch orchestrator for the image annotation pipeline.

Outer loop: images × personas
Execution: semaphore-bounded concurrency (ANNOTATION_MAX_CONCURRENT slots).
           Set ANNOTATION_MAX_CONCURRENT = OLLAMA_NUM_PARALLEL to saturate
           all GPU inference slots without overwhelming the server queue.
           When ANNOTATION_MAX_CONCURRENT=1 the behaviour is fully sequential.
Outputs: append-safe JSONL (one file per condition) + annotation_failures.jsonl

Image set
---------
One of three sources, in this order of precedence:
- ``image_ids_file``    a plain list of image IDs, run in the order of the file
                        (the extension's sets in ``data/image_sets/``);
- ``images_from_jsonl`` the image IDs found in an existing annotations file
                        (pins a run to the workshop's 50 images);
- a fresh sample of ``n_images``, stratified by ``sentiment × in_out_door``.

Persona source
--------------
- ``baseline``    → ``outputs/personas_baseline.jsonl`` (four demographic tags);
                    sampled down to ``n_personas``, stratified by
                    ``political_spectrum × economic_status``.
- ``nationality`` → a file given with ``personas_jsonl``
                    (``data/personas/nationality.jsonl``).

Output layout
-------------
Each arm writes to its own ``--output-dir``; the published Qwen3-VL corpus
lives in ``outputs/qwen-vl/``.  The directory's ``run_manifest.json`` records
what the arm was run with and refuses a different arm: see ``annotator.manifest``.
"""

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from annotator import manifest as run_manifest
from annotator.config import AnnotatorSettings, annotator_settings as default_cfg
from annotator.graph import build_annotation_graph
from annotator.nodes.hf_backend import HFBackendError, loaded_descriptions
from annotator.prompts.vision import instruction_sha256
from annotator.state import (
    AnnotationState,
    PERSONA_CONDITIONS,
    PROMPT_VARIANTS,
)

# Dummy persona record used for no-persona conditions (no demographic conditioning).
_NO_PERSONA_RECORD = {
    "persona_id":       "no_persona",
    "raw_demographics": {},
}
from persona_generator.logging_config import get_logger

log = get_logger(__name__)

ORDERS = ("persona", "image")
"""Order of the triples.  ``persona`` finishes one persona over every image
before the next (the workshop's order).  ``image`` finishes every persona on one
image before the next, so an interrupted run leaves complete images."""


# ── Sampling helpers ──────────────────────────────────────────────────────────

def _stratified_sample_personas(
    personas: list[dict],
    n: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Stratify personas by political_spectrum × economic_status, sample n total."""
    if n >= len(personas):
        return personas

    groups: dict[str, list] = defaultdict(list)
    for p in personas:
        demo = p["raw_demographics"]
        key = f"{demo.get('political_spectrum', '?')}|{demo.get('economic_status', '?')}"
        groups[key].append(p)

    selected: list[dict] = []
    per_group = max(1, n // len(groups))
    for group in groups.values():
        take = min(per_group, len(group))
        indices = rng.choice(len(group), size=take, replace=False)
        selected.extend(group[i] for i in indices)

    # Top up or trim to exactly n
    rng.shuffle(selected)  # type: ignore[arg-type]
    return selected[:n]


def _stratified_sample_images(
    images: list[dict],
    n: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Stratify images by sentiment × in_out_door, sample n unique images."""
    # Deduplicate images (dataset has 5 annotations per image; keep one per id)
    seen: set[str] = set()
    unique: list[dict] = []
    for img in images:
        if img["id"] not in seen:
            seen.add(img["id"])
            unique.append(img)

    if n >= len(unique):
        return unique

    groups: dict[str, list] = defaultdict(list)
    for img in unique:
        key = f"{img.get('sentiment', '?')}|{img.get('in_out_door', '?')}"
        groups[key].append(img)

    selected: list[dict] = []
    per_group = max(1, n // len(groups))
    for group in groups.values():
        take = min(per_group, len(group))
        indices = rng.choice(len(group), size=take, replace=False)
        selected.extend(group[i] for i in indices)

    rng.shuffle(selected)  # type: ignore[arg-type]
    return selected[:n]


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_baseline_personas(personas_jsonl: Path) -> list[dict]:
    """Load persona records from ``personas_baseline.jsonl``.

    Baseline records have flat top-level demographic fields.  This function
    normalises each record by wrapping those fields into a ``raw_demographics``
    sub-dict so the downstream assembler is condition-agnostic.
    """
    personas = []
    with open(personas_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            # Normalise: wrap flat fields into raw_demographics
            p["raw_demographics"] = {
                "gender":             p.get("gender", "Unknown"),
                "economic_status":    p.get("economic_status", "Unknown"),
                "political_spectrum": p.get("political_spectrum", "Unknown"),
                "personality":        p.get("personality", "Unknown"),
            }
            personas.append(p)
    return personas


def load_nationality_personas(personas_jsonl: Path) -> list[dict]:
    """Load nationality personas: one record per line with ``persona_id`` and
    ``nationality``.

    The baseline loader would fill the four workshop attributes with
    "Unknown"; a nationality persona carries that one attribute and nothing
    else, so it has its own loader and its own prompt block.
    """
    personas = []
    with open(personas_jsonl, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            nationality = str(p.get("nationality", "")).strip()
            if not p.get("persona_id") or not nationality:
                raise ValueError(
                    f"{personas_jsonl}:{number}: a nationality persona needs "
                    "'persona_id' and 'nationality'"
                )
            p["raw_demographics"] = {"nationality": nationality}
            personas.append(p)
    prefixes = [str(p["persona_id"])[:8] for p in personas]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(
            f"{personas_jsonl}: persona IDs must differ in their first 8 "
            "characters, which is what an annotation ID keeps"
        )
    return personas


def load_personas(personas_jsonl: Path, condition: str) -> list[dict]:
    """Load the persona file of a persona condition."""
    if condition == "nationality":
        return load_nationality_personas(personas_jsonl)
    return load_baseline_personas(personas_jsonl)


def load_images(dataset_json: Path) -> list[dict]:
    """Flatten all image records from the perceptsent dataset.json tasks list."""
    with open(dataset_json, encoding="utf-8") as fh:
        data = json.load(fh)
    images = [img for task in data["tasks"] for img in task["images"]]
    return images


def read_image_ids_file(path: Path) -> list[str]:
    """Read an image-ID list: one ID per line, order kept, duplicates dropped.

    Blank lines and lines starting with ``#`` are skipped.
    """
    seen: set[str] = set()
    ids: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            image_id = line.strip()
            if not image_id or image_id.startswith("#") or image_id in seen:
                continue
            seen.add(image_id)
            ids.append(image_id)
    return ids


def _images_in_file_order(all_images: list[dict], image_ids_file: Path) -> list[dict]:
    """The dataset records of the images listed in *image_ids_file*, in its order."""
    ids = read_image_ids_file(image_ids_file)
    if not ids:
        raise ValueError(f"No image IDs found in {image_ids_file}.")
    first_record: dict[str, dict] = {}
    for img in all_images:
        first_record.setdefault(img["id"], img)
    unknown = [image_id for image_id in ids if image_id not in first_record]
    if unknown:
        raise ValueError(
            f"{len(unknown)} of the {len(ids)} image IDs in {image_ids_file} are "
            f"not in the dataset (first: {unknown[0]})."
        )
    return [first_record[image_id] for image_id in ids]


def _resolve_images(
    all_images: list[dict],
    image_ids_file: Path | None,
    images_from_jsonl: Path | None,
    n_images: int,
    rng: np.random.Generator,
) -> tuple[list[dict], str]:
    """Choose the image set of a run; returns the images and where they came from."""
    if image_ids_file is not None and images_from_jsonl is not None:
        raise ValueError(
            "Give either an image-ID file or an annotations file to take the "
            "images from, not both."
        )

    if image_ids_file is not None:
        images = _images_in_file_order(all_images, image_ids_file)
        log.info(
            "image_set_from_id_file",
            source=str(image_ids_file),
            n_images=len(images),
        )
        return images, str(image_ids_file)

    if images_from_jsonl is not None:
        # Pin to an existing run's image set so results are directly comparable.
        pinned_ids = _load_image_ids_from_baseline(images_from_jsonl)
        if not pinned_ids:
            raise ValueError(
                f"No image IDs found in {images_from_jsonl}. "
                "Pass a populated annotations JSONL, or omit --images-from-jsonl "
                "to draw a fresh stratified sample."
            )
        seen: set[str] = set()
        images = []
        for img in all_images:
            if img["id"] in pinned_ids and img["id"] not in seen:
                seen.add(img["id"])
                images.append(img)
        log.info(
            "image_set_pinned",
            source=str(images_from_jsonl),
            pinned_ids=len(pinned_ids),
            matched_images=len(images),
        )
        return images, str(images_from_jsonl)

    return _stratified_sample_images(all_images, n_images, rng), "stratified sample"


def _image_set_details(images: list[dict], source: str) -> dict:
    ids = [img["id"] for img in images]
    return {
        "source": source,
        "n_images": len(ids),
        "sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
    }


# ── Resume helper ─────────────────────────────────────────────────────────────

def _load_done_annotation_ids(jsonl_path: Path) -> set[str]:
    """Return the set of annotation_ids already written to *jsonl_path*.

    Used by ``run_annotation_batch`` to skip already-completed triples on
    restart, avoiding redundant llava calls.
    """
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                aid = record.get("annotation_id")
                if aid:
                    done.add(str(aid))
            except json.JSONDecodeError:
                pass
    return done


# ── Per-triple runner ─────────────────────────────────────────────────────────

def _build_annotation_id(persona_id: str, image_id: str, condition: str) -> str:
    # Use first 8 chars of the UUID for a compact but unique prefix
    prefix = str(persona_id)[:8]
    return f"p{prefix}_img_{image_id}_{condition}"


def _serialize_result(state: AnnotationState, persona: dict) -> dict:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    scores = state.get("label_scores") or {}
    sampled = scores.get("sampled") or {}
    return {
        "annotation_id":          _build_annotation_id(
                                      state["persona_id"],
                                      state["image_id"],
                                      state["condition"],
                                  ),
        "persona_id":             state["persona_id"],
        "image_id":               state["image_id"],
        "condition":              state["condition"],
        "raw_demographics":       persona["raw_demographics"],
        "predicted_sentiment":    state["predicted_sentiment"],
        "predicted_perceptions":  state["predicted_perceptions"],
        "caption":                state["caption"],
        "justification":          state["justification"],
        "parse_retries":          state["parse_retries"],
        "timestamp_utc":          ts,
        # ── Added for the journal extension ──────────────────────────────────
        "prompt_variant":         state.get("prompt_variant") or "published",
        "raw_response":           state.get("raw_response", ""),
        # Probability of each label under the model (temperature one) and under
        # the sampler of this run; None when the backend cannot score labels.
        "label_probs":            scores.get("probs"),
        "label_mass":             scores.get("mass"),
        "label_prefix_logprob":   scores.get("prefix_logprob"),
        "label_context":          scores.get("context"),
        "label_probs_sampled":    sampled.get("probs"),
        "label_mass_sampled":     sampled.get("mass"),
        "generation":             state.get("generation") or {},
    }


async def _preload_image_cache(
    images: list[dict],
    image_dir: Path,
) -> dict[str, str]:
    """Base64-encode every unique image once, concurrently, before annotation.

    Eliminates N-fold redundant disk I/O for N personas × M images: each
    image is read and encoded once, then shared across all personas.

    Args:
        images:    List of unique image dicts (each must have an ``"id"`` key).
        image_dir: Directory containing ``{image_id}.jpg`` files.

    Returns:
        Mapping of ``image_id → base64-encoded JPEG string``.
    """
    import base64

    async def _load_one(image_id: str) -> tuple[str, str]:
        path = image_dir / f"{image_id}.jpg"
        raw = await asyncio.to_thread(path.read_bytes)
        return image_id, base64.b64encode(raw).decode("utf-8")

    pairs = await asyncio.gather(*(_load_one(img["id"]) for img in images))
    return dict(pairs)


async def _annotate_one(
    graph,
    persona: dict,
    image: dict,
    condition: str,
    success_fh,
    failed_fh,
    image_cache: dict[str, str] | None = None,
    prompt_variant: str = "published",
) -> bool:
    """Run one (persona × image × condition) triple through the annotation graph."""
    persona_id = persona["persona_id"]
    image_id   = image["id"]

    initial_state = AnnotationState(
        persona_id=persona_id,
        image_id=image_id,
        condition=condition,
        persona_record=persona,
        prompt_variant=prompt_variant,
        image_b64=image_cache.get(image_id, "") if image_cache else "",
        system_prompt="",
        predicted_sentiment="",
        predicted_perceptions=[],
        caption="",
        justification="",
        raw_response="",
        parse_retries=0,
        label_scores=None,
        generation={},
    )

    try:
        final_state: AnnotationState = await graph.ainvoke(initial_state)
    except HFBackendError:
        # Missing weights or an occupied GPU: fail the run, not the triple.
        raise
    except Exception as exc:
        log.error(
            "annotation_triple_error",
            persona_id=persona_id,
            image_id=image_id,
            condition=condition,
            error=str(exc),
        )
        record = {
            "annotation_id": _build_annotation_id(persona_id, image_id, condition),
            "persona_id": persona_id,
            "image_id": image_id,
            "condition": condition,
            "error": str(exc),
        }
        failed_fh.write(json.dumps(record) + "\n")
        failed_fh.flush()
        return False

    success = bool(final_state.get("predicted_sentiment"))
    record = _serialize_result(final_state, persona)

    if success:
        success_fh.write(json.dumps(record) + "\n")
        success_fh.flush()
    else:
        record["error"] = "parse_retries_exhausted"
        failed_fh.write(json.dumps(record) + "\n")
        failed_fh.flush()

    return success


def _check_arm_arguments(
    model: str | None,
    backend: str,
    precision: str,
    label_probs: bool,
    prompt_variant: str,
) -> None:
    """Reject argument combinations that would be ignored without any error."""
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(
            f"prompt_variant must be one of {PROMPT_VARIANTS}, got '{prompt_variant}'"
        )
    if model is None and (backend != "ollama" or label_probs or precision != "bf16"):
        raise ValueError(
            "The hf backend, a weight precision and label probabilities need an "
            "explicit model: without one the published Ollama annotator is "
            "used and these settings would not take effect."
        )


# ── Public entry point ────────────────────────────────────────────────────────

async def run_annotation_batch(
    condition: str,
    cfg: AnnotatorSettings | None = None,
    n_personas: int = 200,
    n_images: int = 500,
    limit: int | None = None,
    model: str | None = None,
    think: bool = True,
    temperature: float | None = None,
    personas_jsonl: Path | None = None,
    images_from_jsonl: Path | None = None,
    backend: str = "ollama",
    published_parity: bool = False,
    image_ids_file: Path | None = None,
    precision: str = "bf16",
    label_probs: bool = False,
    prompt_variant: str = "published",
    order: str = "persona",
) -> dict:
    """Annotate ``n_personas × n_images`` for a single persona condition.

    Args:
        condition:         'baseline' (four-attribute profiles) or 'nationality'.
        cfg:               Settings override (defaults to module singleton).
        n_personas:        Number of personas to sample (stratified).
        n_images:          Number of unique images to sample (stratified).
        limit:             If set, cap total triples (for smoke-testing).
        model:             Ollama model tag.  When None the default annotator
                           singleton is used, reproducing the published run
                           exactly.  When set (e.g. ``'gemma4:e4b'``) a custom
                           annotator node is built instead.
        think:             Extended-thinking flag; only applies when *model* is set.
        temperature:       Sampling temperature; only applies when *model* is set.
                           Falls back to ``cfg.annotation_temperature``.
        personas_jsonl:    Override the persona source file.  Use this to run a
                           subset (e.g. the economic-status profiles) rather
                           than the full 1,200-agent baseline.  Required for
                           the nationality condition.
        images_from_jsonl: When provided, restrict the image set to exactly the
                           image IDs present in that annotations JSONL, instead
                           of drawing a fresh stratified sample.  Pass the
                           published ``annotations_baseline.jsonl`` to pin the
                           run to the same 50 images used in the paper.
        backend:           ``'ollama'`` (default, as published) or ``'hf'`` for
                           local weights.  With ``'hf'``, *model* is a
                           HuggingFace repo id and inference is sequential, so
                           ``annotation_max_concurrent`` should be left at 1.
        image_ids_file:    A plain list of image IDs, one per line, run in file
                           order.  Used for the extension's image sets.
        precision:         Weight precision under ``'hf'``: ``'bf16'`` or ``'4bit'``.
        label_probs:       Under ``'hf'``, store the probability of each
                           sentiment label with every annotation.
        prompt_variant:    ``'published'`` or one of the serving-setup arms.
        order:             ``'persona'`` (default) or ``'image'``; see ``ORDERS``.

    Returns:
        Summary dict: {condition, total, success, failed, duration_s}
    """
    if cfg is None:
        cfg = default_cfg

    if condition not in PERSONA_CONDITIONS:
        raise ValueError(
            f"condition must be one of {PERSONA_CONDITIONS}, got '{condition}'. "
            "The no-persona conditions run through run_no_persona_annotation_batch."
        )
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got '{order}'")
    _check_arm_arguments(model, backend, precision, label_probs, prompt_variant)

    cfg.ensure_output_dirs()

    rng = np.random.default_rng(cfg.random_seed)

    # ── Load personas ─────────────────────────────────────────────────────────
    if condition == "nationality" and personas_jsonl is None:
        raise ValueError(
            "The nationality condition needs a persona file "
            "(data/personas/nationality.jsonl)."
        )
    personas_path = personas_jsonl or cfg.personas_baseline_jsonl
    log.info("loading_personas", condition=condition, path=str(personas_path))
    personas = load_personas(personas_path, condition)

    log.info("loaded_personas", count=len(personas))

    all_images = load_images(cfg.dataset_json)
    log.info("loaded_images", total_annotations=len(all_images))

    personas = _stratified_sample_personas(personas, n_personas, rng)

    images, image_source = _resolve_images(
        all_images, image_ids_file, images_from_jsonl, n_images, rng
    )

    log.info(
        "sampled",
        condition=condition,
        n_personas=len(personas),
        n_images=len(images),
    )

    # ── Output files ──────────────────────────────────────────────────────────
    out_path = cfg.annotations_jsonl_for(condition)
    failed_path = cfg.annotation_failures_jsonl

    # ── Run manifest: refuse a directory that holds a different arm ───────────
    resolved_temp = (
        cfg.annotation_temperature if temperature is None else temperature
    )
    if model is None:
        # The published singleton: fixed model and temperature, think not applied.
        identity = run_manifest.run_identity(
            cfg.vision_model, "ollama", "ollama", 0.1, prompt_variant, False
        )
        manifest_think = None
    else:
        identity = run_manifest.run_identity(
            model, backend, precision, resolved_temp, prompt_variant, published_parity
        )
        manifest_think = think
    run_manifest.register_run(
        cfg.output_dir,
        identity,
        condition,
        manifest_think,
        details={
            "label_probs": label_probs,
            "order": order,
            "n_personas": len(personas),
            "personas": run_manifest.file_fingerprint(personas_path),
            "image_set": _image_set_details(images, image_source),
            "prompt_sha256": instruction_sha256(prompt_variant),
            "output": str(out_path),
        },
    )

    # ── Build triples ─────────────────────────────────────────────────────────
    if order == "image":
        triples = [(p, img) for img in images for p in personas]
    else:
        triples = [(p, img) for p in personas for img in images]
    if limit is not None:
        triples = triples[:limit]

    # Skip triples already written to the output JSONL (resume support)
    done_ids = _load_done_annotation_ids(out_path)
    if done_ids:
        before = len(triples)
        triples = [
            (p, img) for p, img in triples
            if _build_annotation_id(p["persona_id"], img["id"], condition) not in done_ids
        ]
        log.info(
            "annotation_batch_resume",
            condition=condition,
            skipped=before - len(triples),
            remaining=len(triples),
        )

    total = len(triples)
    log.info(
        "annotation_batch_start",
        condition=condition,
        total=total,
        model=model or cfg.vision_model,
        backend=backend,
        precision=precision,
        label_probs=label_probs,
        prompt_variant=prompt_variant,
        published_parity=published_parity,
        temperature=resolved_temp,
        think=think,
    )

    # model=None keeps the published default annotator singleton untouched.
    graph = (
        build_annotation_graph(
            model=model, think=think, cfg=cfg,
            temperature=temperature, backend=backend,
            published_parity=published_parity,
            precision=precision, label_probs=label_probs,
        )
        if model is not None
        else build_annotation_graph()
    )

    # Pre-load the images still to be annotated, once, to eliminate redundant
    # per-triple disk I/O.  On a resumed run this skips images already done.
    pending_images = list({img["id"]: img for _, img in triples}.values())
    log.info("image_cache_preload_start", n_images=len(pending_images))
    image_cache = await _preload_image_cache(pending_images, cfg.image_dir)
    log.info("image_cache_preload_complete", n_images=len(image_cache))

    concurrency = cfg.annotation_max_concurrent
    log.info(
        "annotation_concurrency",
        condition=condition,
        max_concurrent=concurrency,
        num_ctx=cfg.num_ctx,
    )

    t0 = time.monotonic()
    success_count = failed_count = 0

    try:
        from tqdm import tqdm as tqdm_sync

        # Semaphore keeps exactly `concurrency` calls in-flight at any moment,
        # matching OLLAMA_NUM_PARALLEL on the server side.  When concurrency=1
        # this is identical to the old sequential behaviour.
        sem = asyncio.Semaphore(concurrency)

        async def _bounded_annotate(p, img):
            async with sem:
                return await _annotate_one(
                    graph, p, img, condition, success_fh, failed_fh, image_cache,
                    prompt_variant,
                )

        with (
            open(out_path,    "a", encoding="utf-8") as success_fh,
            open(failed_path, "a", encoding="utf-8") as failed_fh,
        ):
            with tqdm_sync(total=total, desc=f"Annotating [{condition}] ×{concurrency}", unit="triple") as pbar:
                tasks = [asyncio.create_task(_bounded_annotate(p, img)) for p, img in triples]
                for future in asyncio.as_completed(tasks):
                    result = await future
                    if result:
                        success_count += 1
                    else:
                        failed_count += 1
                    pbar.update(1)

    finally:
        duration_s = round(time.monotonic() - t0, 1)

    summary = {
        "condition":  condition,
        "total":      total,
        "success":    success_count,
        "failed":     failed_count,
        "duration_s": duration_s,
        "output":     str(out_path),
    }
    run_manifest.record_backends(cfg.output_dir, loaded_descriptions())
    run_manifest.record_summary(cfg.output_dir, condition, summary)
    log.info("annotation_batch_complete", **summary)
    return summary


# ── No-persona batch runner ───────────────────────────────────────────────────

def _load_image_ids_from_baseline(baseline_jsonl: Path) -> set[str]:
    """Return the set of image IDs present in an existing annotations JSONL file.

    Used to ensure the no-persona run covers the exact same images as the
    baseline experiment rather than drawing a new random sample.
    """
    ids: set[str] = set()
    if not baseline_jsonl.exists():
        return ids
    with open(baseline_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                img_id = rec.get("image_id")
                if img_id:
                    ids.add(str(img_id))
            except json.JSONDecodeError:
                pass
    return ids


async def run_no_persona_annotation_batch(
    think: bool,
    cfg: AnnotatorSettings | None = None,
    n_images: int = 500,
    limit: int | None = None,
    baseline_jsonl: Path | None = None,
    n_runs: int = 1,
    model: str | None = None,
    temperature: float | None = None,
    backend: str = "ollama",
    published_parity: bool = False,
    image_ids_file: Path | None = None,
    precision: str = "bf16",
    label_probs: bool = False,
    prompt_variant: str = "published",
) -> dict:
    """Annotate images with qwen3-vl:8b without any persona conditioning.

    One annotation is produced per image (no persona loop).  Results are
    written to separate JSONL files so existing baseline results are never
    modified:
      - think=True  → ``<output_dir>/annotations_no_persona_think.jsonl``
      - think=False → ``<output_dir>/annotations_no_persona_no_think.jsonl``
    Failures → ``<output_dir>/annotation_failures_no_persona.jsonl``

    Args:
        think:          When True, qwen3-vl:8b uses extended chain-of-thought.
        cfg:            Settings override; falls back to module singleton.
        n_images:       Number of unique images to sample (stratified).
                        Ignored when *baseline_jsonl* or *image_ids_file* is
                        provided.
        limit:          Cap total images — useful for smoke-testing.
        baseline_jsonl: When provided, restricts the image set to the exact
                        image IDs present in that JSONL file (e.g. the 50
                        images used in the baseline persona experiment).
                        Takes priority over *n_images*.
        n_runs:         Number of independent annotation passes over the image
                        set.  Each pass uses a distinct persona_id
                        (``np_r01``, ``np_r02``, …) so its annotation IDs
                        never collide with previous passes.  Results from all
                        passes are **appended** to the same output JSONL —
                        the file is never overwritten.  Re-running is safe:
                        already-completed pass/image pairs are skipped
                        automatically.
        model:          Ollama model tag override; falls back to
                        ``cfg.no_persona_model``.
        temperature:    Sampling temperature; falls back to
                        ``cfg.annotation_temperature``.
        backend:        ``'ollama'`` (default, as published) or ``'hf'``.  Under
                        ``'hf'`` the *think* flag drives the chat template's
                        ``enable_thinking`` switch for models that support it
                        (e.g. gemma-4), so the think / no-think variants are
                        genuinely distinct; for models without it the two
                        coincide.
        image_ids_file: A plain list of image IDs, one per line, run in file
                        order.  Used for the extension's image sets.
        precision:      Weight precision under ``'hf'``: ``'bf16'`` or ``'4bit'``.
        label_probs:    Under ``'hf'``, store the probability of each
                        sentiment label with every annotation.
        prompt_variant: ``'published'`` or one of the serving-setup arms.

    Returns:
        Summary dict: {condition, total, success, failed, duration_s, output}
    """
    if cfg is None:
        cfg = default_cfg

    condition = "no_persona_think" if think else "no_persona_no_think"
    resolved_model = model or cfg.no_persona_model
    _check_arm_arguments(resolved_model, backend, precision, label_probs, prompt_variant)

    cfg.ensure_output_dirs()
    rng = np.random.default_rng(cfg.random_seed)

    all_images = load_images(cfg.dataset_json)

    if baseline_jsonl is not None and not _load_image_ids_from_baseline(baseline_jsonl):
        raise ValueError(
            f"No image IDs found in baseline JSONL: {baseline_jsonl}. "
            "Ensure the baseline annotation has been run first."
        )
    images, image_source = _resolve_images(
        all_images, image_ids_file, baseline_jsonl, n_images, rng
    )

    if limit is not None:
        images = images[:limit]

    # Route to condition-specific output file — never touch existing baseline JSONL.
    out_path    = (cfg.annotations_no_persona_think_jsonl if think
                   else cfg.annotations_no_persona_no_think_jsonl)
    failed_path = cfg.annotation_failures_no_persona_jsonl

    resolved_temp = (
        cfg.annotation_temperature if temperature is None else temperature
    )
    run_manifest.register_run(
        cfg.output_dir,
        run_manifest.run_identity(
            resolved_model, backend, precision, resolved_temp,
            prompt_variant, published_parity,
        ),
        condition,
        think,
        details={
            "label_probs": label_probs,
            "n_runs": n_runs,
            "image_set": _image_set_details(images, image_source),
            "prompt_sha256": instruction_sha256(prompt_variant),
            "output": str(out_path),
        },
    )

    graph = build_annotation_graph(
        model=resolved_model, think=think, cfg=cfg,
        temperature=temperature, backend=backend,
        published_parity=published_parity,
        precision=precision, label_probs=label_probs,
    )

    log.info("image_cache_preload_start", n_images=len(images))
    image_cache = await _preload_image_cache(images, cfg.image_dir)
    log.info("image_cache_preload_complete", n_images=len(image_cache))

    concurrency = cfg.annotation_max_concurrent
    t0 = time.monotonic()
    total_success = total_failed = total_annotated = 0

    from tqdm import tqdm as tqdm_sync

    with (
        open(out_path,    "a", encoding="utf-8") as success_fh,
        open(failed_path, "a", encoding="utf-8") as failed_fh,
    ):
        for run_idx in range(1, n_runs + 1):
            # Each run uses a distinct persona_id so annotation IDs never
            # collide across runs, making every run idempotently resumable.
            persona_record = {
                "persona_id":       f"np_r{run_idx:02d}",
                "raw_demographics": {},
            }

            # Resume: determine which images this run still needs.
            done_ids = _load_done_annotation_ids(out_path)
            run_images = [
                img for img in images
                if _build_annotation_id(
                    persona_record["persona_id"], img["id"], condition
                ) not in done_ids
            ]

            log.info(
                "no_persona_batch_start",
                condition=condition,
                run=run_idx,
                n_runs=n_runs,
                n_images=len(run_images),
                model=resolved_model,
                think=think,
                precision=precision,
                label_probs=label_probs,
                prompt_variant=prompt_variant,
                temperature=resolved_temp,
            )

            if not run_images:
                log.info("no_persona_batch_run_already_done", run=run_idx)
                continue

            sem = asyncio.Semaphore(concurrency)

            async def _bounded_annotate(img, pr=persona_record):
                async with sem:
                    return await _annotate_one(
                        graph, pr, img, condition,
                        success_fh, failed_fh, image_cache, prompt_variant,
                    )

            run_success = run_failed = 0
            with tqdm_sync(
                total=len(run_images),
                desc=f"[{condition}] run {run_idx}/{n_runs} ×{concurrency}",
                unit="image",
            ) as pbar:
                tasks = [asyncio.create_task(_bounded_annotate(img)) for img in run_images]
                for future in asyncio.as_completed(tasks):
                    result = await future
                    if result:
                        run_success += 1
                    else:
                        run_failed += 1
                    pbar.update(1)

            total_annotated += len(run_images)
            total_success   += run_success
            total_failed    += run_failed

    duration_s = round(time.monotonic() - t0, 1)

    summary = {
        "condition":  condition,
        "n_runs":     n_runs,
        "total":      total_annotated,
        "success":    total_success,
        "failed":     total_failed,
        "duration_s": duration_s,
        "output":     str(out_path),
    }
    run_manifest.record_backends(cfg.output_dir, loaded_descriptions())
    run_manifest.record_summary(cfg.output_dir, condition, summary)
    log.info("no_persona_batch_complete", **summary)
    return summary
