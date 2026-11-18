"""How BR and non-BR annotators differ on the images both groups rated.

Plan section 3.4.  Everything is computed **within image**: an image's BR
ratings are compared with the same image's non-BR ratings, so differences
between the images the two groups happened to see cannot enter.

Two intervals are reported for each quantity, because two things were sampled:

* resampling **images** answers "would other images give the same gap?";
* resampling **annotators** answers "would other annotators give the same gap?".
  BR ratings come from 54 group IDs, so this interval is much wider, and it is
  the honest one for any claim about Brazilian annotators in general.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from perceptsent.data import N_LABELS, SENTIMENT_ORDER, image_table
from perceptsent.groups import BR, GROUPS, NON_BR, image_group_counts, shared_image_ids
from perceptsent.stats import (
    DEFAULT_BOOT,
    DEFAULT_SEED,
    _quantiles,
    benjamini_hochberg,
    bootstrap_mean,
    nemd,
    paired_p_value,
)
from perceptsent.tags import FORM_OPTIONS, map_tags


def shared_ratings(ratings: pd.DataFrame, min_per_group: int = 1) -> pd.DataFrame:
    """Ratings of the images with at least *min_per_group* ratings from each group."""
    keep = set(shared_image_ids(image_group_counts(ratings), min_per_group))
    return ratings[ratings["image_id"].isin(keep)].reset_index(drop=True)


# ── Within-image gap of any per-rating value ──────────────────────────────────

def per_image_gap(ratings: pd.DataFrame, values: np.ndarray) -> pd.Series:
    """BR mean minus non-BR mean of *values*, per image."""
    frame = pd.DataFrame(
        {"image_id": ratings["image_id"].to_numpy(), "group": ratings["group"].to_numpy(),
         "value": np.asarray(values, dtype=float)}
    )
    means = frame.groupby(["image_id", "group"])["value"].mean().unstack()
    return (means[BR] - means[NON_BR]).dropna()


def gap_over_annotators(
    ratings: pd.DataFrame,
    values: np.ndarray,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Interval of the mean within-image gap when annotators are resampled.

    Annotator IDs are drawn with replacement inside each group; a drawn
    annotator brings all of its ratings, as many times as it was drawn.  Images
    that lose every rating of one group in a replicate drop out of it.
    """
    rng = np.random.default_rng(seed)
    image_code, images = pd.factorize(ratings["image_id"])
    n_images = len(images)
    is_br = (ratings["group"] == BR).to_numpy()
    value = np.asarray(values, dtype=float)

    workers = {}
    for group, mask in ((BR, is_br), (NON_BR, ~is_br)):
        codes, uniques = pd.factorize(ratings.loc[mask, "worker_id"])
        workers[group] = (mask, codes, len(uniques))

    samples = np.empty(n_boot)
    for b in range(n_boot):
        means = {}
        for group, (mask, codes, n_workers) in workers.items():
            drawn = np.bincount(rng.integers(0, n_workers, n_workers), minlength=n_workers)
            weight = drawn[codes].astype(float)
            total = np.bincount(image_code[mask], weights=weight * value[mask], minlength=n_images)
            count = np.bincount(image_code[mask], weights=weight, minlength=n_images)
            with np.errstate(invalid="ignore", divide="ignore"):
                means[group] = np.where(count > 0, total / count, np.nan)
        samples[b] = np.nanmean(means[BR] - means[NON_BR])
    return _quantiles(samples, level)


def gap_summary(
    ratings: pd.DataFrame,
    values: np.ndarray,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Mean within-image gap with both intervals."""
    gaps = per_image_gap(ratings, values)
    over_images = bootstrap_mean(gaps.to_numpy(), n_boot, seed)
    lo, hi = gap_over_annotators(ratings, values, n_boot, seed)
    return {
        "gap": over_images["estimate"],
        "ci_images": [over_images["lo"], over_images["hi"]],
        "ci_annotators": [lo, hi],
        "n_images": over_images["n"],
    }


# ── Sentiment ─────────────────────────────────────────────────────────────────

def group_label_distributions(ratings: pd.DataFrame) -> dict[str, np.ndarray]:
    """Label distribution of each group with every image weighted equally.

    A rating weighs ``1 / (ratings of its group on its image)``, so both groups'
    distributions describe the same mix of images whatever the number of
    ratings each gave.
    """
    out = {}
    for group in GROUPS:
        sub = ratings[ratings["group"] == group]
        per_image = sub.groupby("image_id")["score"].transform("size")
        weights = 1.0 / per_image.to_numpy(dtype=float)
        counts = np.bincount(sub["score"].to_numpy() + 2, weights=weights, minlength=N_LABELS)
        out[group] = counts / counts.sum()
    return out


def gap_heterogeneity(
    ratings: pd.DataFrame, n_perm: int = 2000, seed: int = DEFAULT_SEED
) -> dict:
    """Does the sentiment gap vary across images more than rating noise alone?

    The variance of the per-image gap is compared with its distribution when
    the five ratings of each image are shuffled among the same group slots.
    Shuffling keeps each image's ratings and each image's group counts and
    removes any link between group and rating.
    """
    rng = np.random.default_rng(seed)
    ordered = ratings.sort_values("image_id")
    sizes = ordered.groupby("image_id").size()
    if sizes.nunique() != 1:
        raise ValueError("every image must have the same number of ratings")
    width = int(sizes.iloc[0])
    scores = ordered["score"].to_numpy(dtype=float).reshape(-1, width)
    is_br = (ordered["group"] == BR).to_numpy().reshape(-1, width)
    n_br = is_br.sum(axis=1)
    n_non = width - n_br

    def gaps(matrix: np.ndarray) -> np.ndarray:
        return (matrix * is_br).sum(axis=1) / n_br - (matrix * ~is_br).sum(axis=1) / n_non

    observed = float(gaps(scores).var(ddof=1))
    null = np.array(
        [gaps(rng.permuted(scores, axis=1)).var(ddof=1) for _ in range(n_perm)]
    )
    return {
        "variance_of_gap": observed,
        "expected_from_rating_noise": float(null.mean()),
        "p_value": float((np.sum(null >= observed) + 1) / (n_perm + 1)),
    }


def sentiment_analysis(
    ratings: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> dict:
    """Everything the paper reports on sentiment for the two groups."""
    scores = ratings["score"].to_numpy(dtype=float)
    result = gap_summary(ratings, scores, n_boot, seed)

    distributions = group_label_distributions(ratings)
    label_index = np.arange(N_LABELS) - 2
    result["groups"] = {
        group: {
            "n_ratings": int((ratings["group"] == group).sum()),
            "n_annotator_ids": int(ratings.loc[ratings["group"] == group, "worker_id"].nunique()),
            "mean_score": float((dist * label_index).sum()),
            "extreme": float(dist[0] + dist[-1]),
            "neutral": float(dist[2]),
            "distribution": {label: float(p) for label, p in zip(SENTIMENT_ORDER, dist)},
        }
        for group, dist in distributions.items()
    }
    result["nemd_between_groups"] = nemd(distributions[BR], distributions[NON_BR])
    result["heterogeneity"] = gap_heterogeneity(ratings, seed=seed)

    table = image_table(ratings)
    gaps = per_image_gap(ratings, scores)
    by_stratum = {}
    for column in ("scene", "band"):
        for level, ids in table.groupby(column).groups.items():
            sub = gaps.reindex(ids).dropna()
            by_stratum[f"{column}={level}"] = bootstrap_mean(sub.to_numpy(), n_boot, seed)
    result["by_stratum"] = by_stratum
    return result


# ── Perceptions ───────────────────────────────────────────────────────────────

def tag_indicator_matrix(
    ratings: pd.DataFrame, level: str, tags: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Rating × tag matrix of 0/1: does the rating mention the tag at *level*?

    When *tags* is None the columns are every tag that occurs, most used first.
    """
    mapped = [map_tags(row, level) for row in ratings["perceptions"]]
    if tags is None:
        counts: dict[str, int] = {}
        for row in mapped:
            for tag in row:
                counts[tag] = counts.get(tag, 0) + 1
        tags = sorted(counts, key=lambda t: (-counts[t], t))
    column = {tag: j for j, tag in enumerate(tags)}
    matrix = np.zeros((len(mapped), len(tags)), dtype=np.int8)
    for i, row in enumerate(mapped):
        for tag in row:
            j = column.get(tag)
            if j is not None:
                matrix[i, j] = 1
    return matrix, list(tags)


def tag_usage_by_group(
    ratings: pd.DataFrame,
    level: str = "form",
    top: int | None = 30,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
    annotator_intervals: bool = True,
) -> pd.DataFrame:
    """Share of ratings that mention each tag, per group, and the gap.

    One row per tag: the image-balanced share in each group, the within-image
    gap (BR minus non-BR) with an interval over images and, optionally, over
    annotators, a p-value and its Benjamini-Hochberg adjustment across the tags
    tested.
    """
    if level in ("form", "form_rollup"):
        matrix, tags = tag_indicator_matrix(ratings, level, list(FORM_OPTIONS))
    else:
        matrix, tags = tag_indicator_matrix(ratings, level)
        if top is not None:
            matrix, tags = matrix[:, :top], tags[:top]

    is_br = (ratings["group"] == BR).to_numpy()
    rows = []
    for j, tag in enumerate(tags):
        values = matrix[:, j].astype(float)
        gaps = per_image_gap(ratings, values)
        over_images = bootstrap_mean(gaps.to_numpy(), n_boot, seed)
        frame = pd.DataFrame({"image_id": ratings["image_id"].to_numpy(), "br": is_br, "v": values})
        shares = frame.groupby(["image_id", "br"])["v"].mean().groupby("br").mean()
        row = {
            "tag": tag,
            "share_br": float(shares.get(True, np.nan)),
            "share_non_br": float(shares.get(False, np.nan)),
            "gap": over_images["estimate"],
            "ci_images_lo": over_images["lo"],
            "ci_images_hi": over_images["hi"],
            "p_value": paired_p_value(gaps.to_numpy()),
        }
        if annotator_intervals:
            lo, hi = gap_over_annotators(ratings, values, n_boot, seed)
            row["ci_annotators_lo"], row["ci_annotators_hi"] = lo, hi
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p_adjusted"] = benjamini_hochberg(table["p_value"].to_numpy())
    table["differs"] = table["p_adjusted"] < 0.05
    if annotator_intervals:
        table["differs_over_annotators"] = (table["ci_annotators_lo"] > 0) | (
            table["ci_annotators_hi"] < 0
        )
    return table


def pair_agreement(
    ratings: pd.DataFrame, level: str = "form", n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Do two raters of the same group agree on tags more than raters of different groups?

    Jaccard similarity of the tag sets of every pair of raters of an image,
    averaged per image over same-group pairs and over cross-group pairs.
    """
    mapped = [frozenset(map_tags(row, level)) for row in ratings["perceptions"]]
    groups = ratings["group"].to_numpy()
    same, cross = [], []
    for _, index in ratings.groupby("image_id").indices.items():
        same_values, cross_values = [], []
        for a, b in combinations(index, 2):
            union = mapped[a] | mapped[b]
            if not union:
                continue
            value = len(mapped[a] & mapped[b]) / len(union)
            (same_values if groups[a] == groups[b] else cross_values).append(value)
        if same_values and cross_values:
            same.append(np.mean(same_values))
            cross.append(np.mean(cross_values))
    same_arr, cross_arr = np.array(same), np.array(cross)
    diff = bootstrap_mean(same_arr - cross_arr, n_boot, seed)
    return {
        "same_group": float(same_arr.mean()),
        "cross_group": float(cross_arr.mean()),
        "difference": diff["estimate"],
        "ci_images": [diff["lo"], diff["hi"]],
        "n_images": int(len(same_arr)),
    }
