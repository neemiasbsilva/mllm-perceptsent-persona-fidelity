from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from perceptsent.data import ROOT, SENTIMENT_ORDER, SENTIMENT_SCORE, repo_path

OUTPUTS = ROOT / "outputs"
PULL_HINT = "uv run python scripts/hub_outputs.py pull"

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
                "parse_retries": record.get("parse_retries", 0),
                **{field: demographics.get(field) for field in demographics},
            }
            if all(demographics.get(field) for field in PROFILE_FIELDS):
                row["profile"] = "|".join(demographics[field] for field in PROFILE_FIELDS)
            for prefix, key in (("p_", "label_probs"), ("ps_", "label_probs_sampled")):
                probs = record.get(key)
                if probs:
                    for label in SENTIMENT_ORDER:
                        row[prefix + label] = probs.get(label)
            rows.append(row)
    return pd.DataFrame(rows)


def run_files(run_dir: Path | str) -> dict[str, Path]:
    base = Path(run_dir)
    return {name: base / file for name, file in FILES.items() if (base / file).exists()}


def require_known_runs(known: dict[str, Path] | None = None) -> None:
    missing = [repo_path(path) for path in (known or KNOWN_RUNS).values() if not path.exists()]
    if missing:
        raise SystemExit(
            f"the corpora of the earlier papers are missing ({', '.join(missing)}); "
            f"they live in the Hugging Face dataset: {PULL_HINT}"
        )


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
