"""PerceptSent ratings as a long table: one row per rating.

``data/perceptsent-raw/dataset.json`` stores 2,500 tasks of ten images each.
Every image is rated by five tasks, so the table has 25,000 rows.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_JSON = ROOT / "data" / "perceptsent-raw" / "dataset.json"

SENTIMENT_ORDER = (
    "Negative",
    "SlightlyNegative",
    "Neutral",
    "SlightlyPositive",
    "Positive",
)
"""The five labels from most negative to most positive."""

SENTIMENT_SCORE = {label: index - 2 for index, label in enumerate(SENTIMENT_ORDER)}
"""Label -> score on the -2..+2 scale used in every analysis."""

N_LABELS = len(SENTIMENT_ORDER)

# Cut-offs on an image's mean rating (all five raters) for the three bands used
# to stratify image samples and to report results by image valence.
BAND_CUTOFF = 0.6
BANDS = ("negative", "middle", "positive")


def rating_band(mean_score: float) -> str:
    """Band of an image from the mean of its ratings."""
    if mean_score <= -BAND_CUTOFF:
        return "negative"
    if mean_score >= BAND_CUTOFF:
        return "positive"
    return "middle"


def load_ratings(dataset_json: Path | str | None = None) -> pd.DataFrame:
    """Return one row per rating.

    Columns: ``assignment_id`` and ``worker_id`` (both hashed in the public
    file), ``image_id``, ``sentiment``, ``score`` (-2..+2), ``scene``
    (``Indoor`` or ``Outdoor`` as that rater marked it) and ``perceptions``
    (tuple of the tags that rater chose).
    """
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
    """Return one row per image: rating count, mean score, scene and band.

    ``scene`` is the majority vote of the raters; ``band`` comes from
    :func:`rating_band` on the mean of all ratings of the image.
    """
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
