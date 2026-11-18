"""Perception fidelity: do agents report the perceptions that annotators report?

Plan section 3.5, "Perceptions".  PANDORA compared perception tags between
personas (arXiv:2605.29064); this compares them with the people who rated the
same images.  Every measure can be computed at any level of the tag map
(``perceptsent.tags``), so the literal comparison and the interpreted one are
reported side by side.

``vocabulary_coverage``  share of an agent's tag uses that fall in the tag space
                         people use (their 30 most used tags, or the form options)
``image_agreement``      cosine similarity between the tags of one annotation and
                         the tags the five human raters gave the same image
``human_agreement``      the same for one human rater against the other four:
                         how close a single person gets
``position_share``       share of tag uses taken from the start of the prompt's
                         vocabulary list
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED, bootstrap_mean
from perceptsent.tags import FORM_OPTIONS, map_label, map_tags

DEFAULT_TOP = 30


def tag_space(ratings: pd.DataFrame, level: str, top: int = DEFAULT_TOP) -> list[str]:
    """The tags people use: the form options, or their *top* most used tags."""
    if level in ("form", "form_rollup"):
        return list(FORM_OPTIONS)
    counts: dict[str, int] = {}
    for row in ratings["perceptions"]:
        for tag in map_tags(row, level):
            counts[tag] = counts.get(tag, 0) + 1
    return sorted(counts, key=lambda t: (-counts[t], t))[:top]


def indicator_matrix(perceptions: pd.Series, level: str, space: list[str]) -> np.ndarray:
    """Annotation × tag matrix of 0/1 over *space*."""
    column = {tag: j for j, tag in enumerate(space)}
    matrix = np.zeros((len(perceptions), len(space)), dtype=np.float32)
    for i, row in enumerate(perceptions):
        for tag in map_tags(row, level):
            j = column.get(tag)
            if j is not None:
                matrix[i, j] = 1.0
    return matrix


def vocabulary_coverage(perceptions: pd.Series, level: str, space: list[str]) -> dict:
    """Share of tag uses inside *space*, counting every raw label written.

    At a form level a label off the form has no value there and counts as
    outside the space.
    """
    inside = total = 0
    members = set(space)
    for row in perceptions:
        for tag in row:
            total += 1
            inside += map_label(tag, level) in members
    return {"share": inside / total if total else float("nan"), "n_uses": total}


def _cosine_rows(matrix: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Row-wise cosine; 0 when either vector is empty (no shared tag possible)."""
    dot = (matrix * targets).sum(axis=1)
    norm = np.linalg.norm(matrix, axis=1) * np.linalg.norm(targets, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, dot / norm, 0.0)


def image_agreement(
    frame: pd.DataFrame,
    ratings: pd.DataFrame,
    level: str,
    space: list[str],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Mean cosine between one annotation's tags and the image's human tags.

    The human vector of an image counts, per tag, how many of its raters used
    it.  Cosines are averaged per image, then over images.
    """
    human = indicator_matrix(ratings["perceptions"], level, space)
    human_by_image = (
        pd.DataFrame(human).groupby(ratings["image_id"].to_numpy()).sum()
    )
    shared = frame[frame["image_id"].isin(human_by_image.index)]
    if shared.empty:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    model = indicator_matrix(shared["perceptions"], level, space)
    targets = human_by_image.loc[shared["image_id"].to_numpy()].to_numpy(dtype=np.float32)
    cosines = _cosine_rows(model, targets)
    per_image = pd.Series(cosines).groupby(shared["image_id"].to_numpy()).mean()
    return bootstrap_mean(per_image.to_numpy(), n_boot, seed)


def human_agreement(
    ratings: pd.DataFrame,
    level: str,
    space: list[str],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """One human rater against the other raters of the same image."""
    human = indicator_matrix(ratings["perceptions"], level, space)
    image_ids = ratings["image_id"].to_numpy()
    totals = pd.DataFrame(human).groupby(image_ids).sum()
    others = totals.loc[image_ids].to_numpy(dtype=np.float32) - human
    cosines = _cosine_rows(human, others)
    per_image = pd.Series(cosines).groupby(image_ids).mean()
    return bootstrap_mean(per_image.to_numpy(), n_boot, seed)


def position_share(perceptions: pd.Series, order: list[str], fraction: float = 0.1) -> dict:
    """Share of tag uses taken from the first *fraction* of the prompt's list.

    Only labels that are in the list count, by exact string, because position
    is a property of the list as shown.  Without a position effect the share
    equals how much of what there is to say sits in that part of the list;
    people, who never saw the list, give that reference.
    """
    rank = {label: i for i, label in enumerate(order)}
    cutoff = int(round(len(order) * fraction))
    early = listed = 0
    for row in perceptions:
        for tag in row:
            position = rank.get(tag)
            if position is not None:
                listed += 1
                early += position < cutoff
    return {
        "share": early / listed if listed else float("nan"),
        "n_listed_uses": listed,
        "first_n_labels": cutoff,
    }


def tag_shares(perceptions: pd.Series, level: str, space: list[str]) -> dict[str, float]:
    """Share of annotations that mention each tag of *space*."""
    matrix = indicator_matrix(perceptions, level, space)
    return {tag: float(share) for tag, share in zip(space, matrix.mean(axis=0))}


def tags_per_annotation(perceptions: pd.Series) -> float:
    return float(np.mean([len(row) for row in perceptions])) if len(perceptions) else float("nan")
