from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_JSON = ROOT / "data" / "perceptsent-raw" / "dataset.json"


def repo_path(path: Path | str) -> str:
    resolved = Path(path).resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(path)

SENTIMENT_ORDER = (
    "Negative",
    "SlightlyNegative",
    "Neutral",
    "SlightlyPositive",
    "Positive",
)

SENTIMENT_SCORE = {label: index - 2 for index, label in enumerate(SENTIMENT_ORDER)}

N_LABELS = len(SENTIMENT_ORDER)

BAND_CUTOFF = 0.6
BANDS = ("negative", "middle", "positive")


def rating_band(mean_score: float) -> str:
    if mean_score <= -BAND_CUTOFF:
        return "negative"
    if mean_score >= BAND_CUTOFF:
        return "positive"
    return "middle"


def load_ratings(dataset_json: Path | str | None = None) -> pd.DataFrame:
    path = Path(dataset_json or DATASET_JSON)
    with open(path, encoding="utf-8") as fh:
        tasks = json.load(fh)["tasks"]

    rows = []
    for task in tasks:
        for image in task["images"]:
            rows.append(
                {
                    "assignment_id": task["assignment_id"],
                    "worker_id": task["worker_id"],
                    "image_id": image["id"],
                    "sentiment": image["sentiment"],
                    "score": SENTIMENT_SCORE[image["sentiment"]],
                    "scene": image.get("in_out_door"),
                    "perceptions": tuple(image.get("perceptions") or ()),
                }
            )
    return pd.DataFrame(rows)


def image_table(ratings: pd.DataFrame) -> pd.DataFrame:
    grouped = ratings.groupby("image_id", sort=True)
    table = pd.DataFrame(
        {
            "n_ratings": grouped["score"].size(),
            "mean_score": grouped["score"].mean(),
            "scene": grouped["scene"].agg(lambda s: Counter(s).most_common(1)[0][0]),
        }
    )
    table["band"] = table["mean_score"].map(rating_band)
    return table
