from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from perceptsent.data import ROOT, SENTIMENT_ORDER, SENTIMENT_SCORE, repo_path

OUTPUTS = ROOT / "outputs"
PULL_HINT = "uv run python scripts/hub_outputs.py pull"
MANIFEST = "run_manifest.json"

PROFILE_FIELDS = ("gender", "economic_status", "political_spectrum", "personality")

FILES = {
    "baseline": "annotations_baseline.jsonl",
    "nationality": "annotations_nationality.jsonl",
    "no_persona_no_think": "annotations_no_persona_no_think.jsonl",
    "no_persona_think": "annotations_no_persona_think.jsonl",
}

KNOWN_RUNS = {
    "qwen3-vl-8b_ollama": OUTPUTS / "qwen-vl",
    "gemma-4-E4B_transformers": OUTPUTS / "gemma-4-E4B-it_t01",
}
KNOWN_SETTINGS = {
    "gemma-4-E4B_transformers": {
        "model": "google/gemma-4-E4B-it", "backend": "hf", "precision": "bf16",
        "temperature": 0.1, "prompt_variant": "published", "think": False,
    },
}
SETTING_KEYS = ("model", "backend", "precision", "temperature", "prompt_variant", "think")
REPEATED = OUTPUTS / "repeated_requests"
SCORED_OPENING = '{"sentiment": "'
PAUSE_SECONDS = 600

MODELS = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "google/gemma-4-E4B-it",
    "google/gemma-4-31B-it",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-27B",
)


def model_order(model: str) -> tuple[int, str]:
    return (MODELS.index(model) if model in MODELS else len(MODELS), str(model))


def load_annotations(path: Path | str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            sentiment = record.get("predicted_sentiment")
            if sentiment not in SENTIMENT_SCORE:
                continue
            demographics = record.get("raw_demographics") or {}
            row = {
                "annotation_id": record.get("annotation_id"),
                "persona_id": record.get("persona_id"),
                "image_id": record.get("image_id"),
                "condition": record.get("condition"),
                "sentiment": sentiment,
                "score": SENTIMENT_SCORE[sentiment],
                "perceptions": tuple(record.get("predicted_perceptions") or ()),
                "caption": record.get("caption"),
                "justification": record.get("justification"),
                "parse_retries": record.get("parse_retries", 0),
                **{field: demographics.get(field) for field in demographics},
            }
            if all(demographics.get(field) for field in PROFILE_FIELDS):
                row["profile"] = "|".join(demographics[field] for field in PROFILE_FIELDS)
            generation = record.get("generation") or {}
            if generation.get("generation_ms") is not None:
                row["seconds"] = (
                    generation["generation_ms"] + (generation.get("scoring_ms") or 0)
                ) / 1000
            for prefix, key in (("p_", "label_probs"), ("ps_", "label_probs_sampled")):
                probs = record.get(key)
                if probs:
                    for label in SENTIMENT_ORDER:
                        row[prefix + label] = probs.get(label)
            if record.get("label_mass_sampled") is not None:
                row["sampled_mass"] = record["label_mass_sampled"]
            if record.get("raw_response") is not None:
                row["scored_opening"] = record["raw_response"].startswith(SCORED_OPENING)
            rows.append(row)
    return pd.DataFrame(rows)


def run_settings(run_dir: Path | str) -> dict | None:
    path = Path(run_dir) / MANIFEST
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    identity = manifest.get("identity", {})
    conditions = manifest.get("conditions", {})
    revisions = [backend.get("revision") for backend in manifest.get("backends", {}).values()]
    return {
        "model": identity.get("model"),
        "backend": identity.get("backend"),
        "precision": identity.get("precision"),
        "temperature": identity.get("temperature"),
        "prompt_variant": identity.get("prompt_variant", "published"),
        "think": any(condition.get("think") for condition in conditions.values()),
        "finished": sorted(name for name, condition in conditions.items()
                           if "last_summary" in condition),
        "revision": next((revision for revision in revisions if revision), None),
    }


def same_settings(run_dir: Path | str, settings: dict) -> bool:
    found = run_settings(run_dir)
    return found is not None and all(found.get(key) == value for key, value in settings.items())


def run_timing(frame: pd.DataFrame) -> dict | None:
    if "seconds" not in frame.columns or frame["seconds"].isna().all():
        return None
    seconds = frame["seconds"].dropna()
    return {
        "seconds_per_request": float(seconds.mean()),
        "gpu_hours": float(seconds.sum() / 3600),
        "n_requests": int(len(seconds)),
    }


def elapsed_hours(path: Path | str, kept: set[str] | None = None) -> float | None:
    written = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                if record.get("timestamp_utc"):
                    written.append((record["timestamp_utc"], record.get("annotation_id")))
    if len(written) < 2:
        return None
    written.sort(key=lambda record: record[0])
    gaps = pd.to_datetime(pd.Series([stamp for stamp, _ in written])).diff().dt.total_seconds()
    usual = float(gaps.median())
    gaps = gaps.where(gaps <= PAUSE_SECONDS, usual)
    if kept is not None:
        gaps = gaps[[identifier in kept for _, identifier in written]]
    return float(gaps.sum() / 3600)


def run_files(run_dir: Path | str) -> dict[str, Path]:
    base = Path(run_dir)
    return {name: base / file for name, file in FILES.items() if (base / file).exists()}


def finished_files(run_dir: Path | str) -> dict[str, Path]:
    files = run_files(run_dir)
    settings = run_settings(run_dir)
    if settings is None:
        return files
    return {name: path for name, path in files.items() if name in settings["finished"]}


def running_files(run_dir: Path | str) -> dict[str, Path]:
    finished = finished_files(run_dir)
    return {name: path for name, path in run_files(run_dir).items() if name not in finished}


def require_known_runs(known: dict[str, Path] | None = None) -> None:
    missing = [repo_path(path) for path in (known or KNOWN_RUNS).values() if not path.exists()]
    if missing:
        raise SystemExit(
            f"the corpora of the earlier papers are missing ({', '.join(missing)}); "
            f"they live in the Hugging Face dataset: {PULL_HINT}"
        )


def repeated_runs(root: Path | str | None = None) -> dict[str, Path]:
    base = Path(root) if root else REPEATED
    if not base.exists():
        return {}
    return {f"{base.name}/{child.name}": child for child in sorted(base.iterdir())
            if child.is_dir() and run_settings(child) and "baseline" in finished_files(child)}


def discover_runs(root: Path | str | None = None) -> dict[str, Path]:
    runs = {name: path for name, path in KNOWN_RUNS.items() if path.exists()}
    extension = Path(root) if root else OUTPUTS / "extension"
    if extension.exists():
        for child in sorted(extension.iterdir()):
            if child.is_dir() and run_files(child):
                runs[child.name] = child
    return runs


def has_label_probs(frame: pd.DataFrame) -> bool:
    return f"p_{SENTIMENT_ORDER[0]}" in frame.columns and frame[f"p_{SENTIMENT_ORDER[0]}"].notna().any()
