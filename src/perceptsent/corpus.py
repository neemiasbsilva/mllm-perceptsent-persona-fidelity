"""Annotation corpora as tables.

A *run directory* holds the output of one arm (one model and setting):
``annotations_baseline.jsonl`` (workshop profiles), ``annotations_nationality.jsonl``
(BR persona and counterpart) and the two no-persona files.  The workshop corpus
is ``outputs/qwen-vl`` and the PANDORA Gemma corpus ``outputs/gemma-4-E4B-it_t01``;
extension runs live under ``outputs/extension/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from perceptsent.data import ROOT, SENTIMENT_ORDER, SENTIMENT_SCORE

OUTPUTS = ROOT / "outputs"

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
"""Corpora that exist before any extension run."""


def load_annotations(path: Path | str) -> pd.DataFrame:
    """One row per annotation.

    Columns: the identifiers, ``sentiment`` and ``score`` (-2..+2),
    ``perceptions`` (tuple), one column per persona attribute found in
    ``raw_demographics``, ``profile`` (the four workshop attributes joined, when
    present) and, when the run stored them, ``p_<label>`` with the model's label
    probabilities and ``ps_<label>`` with the sampler's.
    """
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
    """The condition files present in a run directory."""
    base = Path(run_dir)
    return {name: base / file for name, file in FILES.items() if (base / file).exists()}


def discover_runs(root: Path | str | None = None) -> dict[str, Path]:
    """Known corpora plus every extension run found under ``outputs/extension``."""
    runs = {name: path for name, path in KNOWN_RUNS.items() if path.exists()}
    extension = Path(root) if root else OUTPUTS / "extension"
    if extension.exists():
        for child in sorted(extension.iterdir()):
            if child.is_dir() and run_files(child):
                runs[child.name] = child
    return runs


def has_label_probs(frame: pd.DataFrame) -> bool:
    """Whether the run stored label probabilities."""
    return f"p_{SENTIMENT_ORDER[0]}" in frame.columns and frame[f"p_{SENTIMENT_ORDER[0]}"].notna().any()
