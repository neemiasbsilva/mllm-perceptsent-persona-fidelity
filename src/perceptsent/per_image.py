"""Per-image statistics for the persona profiles (plan section 3.3).

The workshop paper tested profiles with a pooled Kruskal-Wallis test, which
treats its 59,708 annotations as independent.  They are not: all annotations of
one image share that image.  Here every persona contrast is computed **per
image** and the uncertainty comes from resampling images, which is what a model
with random image effects would give, without a new dependency.

Two kinds of corpus are handled the same way:

* **Repeated agents** (the workshop and PANDORA corpora): fifty sampled
  annotations per profile and image.  A cell's mean and variance come from the
  samples.
* **Label probabilities** (the extension runs): one request per profile and
  image.  A cell's mean and variance come from the sampler's label
  distribution (``ps_<label>`` columns), which is what the fifty agents sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from perceptsent.corpus import PROFILE_FIELDS
from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED, bootstrap_mean, nemd

CONTRASTS = (
    ("gender", "Female", "Male"),
    ("economic_status", "Low income", "High income"),
    ("political_spectrum", "Progressive", "Conservative"),
    ("personality", "Empathetic", "Analytical"),
    ("personality", "Pragmatic", "Analytical"),
    ("personality", "Empathetic", "Pragmatic"),
)
"""Attribute, first level, second level: the contrast is first minus second."""

_SAMPLED = [f"ps_{label}" for label in SENTIMENT_ORDER]
_MODEL = [f"p_{label}" for label in SENTIMENT_ORDER]
_SCALE = np.arange(N_LABELS) - 2


def cell_table(frame: pd.DataFrame, by: tuple[str, ...] = ("image_id", "profile")) -> pd.DataFrame:
    """One row per cell (image × profile by default): mean, variance, count.

    Uses the sampler's label probabilities when the run stored them and the
    sampled annotations otherwise.  ``source`` says which.
    """
    keys = list(by)
    if all(column in frame.columns for column in _SAMPLED) and frame[_SAMPLED[0]].notna().all():
        probs = frame[_SAMPLED].to_numpy(dtype=float)
        mean = probs @ _SCALE
        variance = probs @ (_SCALE**2) - mean**2
        cells = frame[keys].copy()
        cells["mean"], cells["var"], cells["n"] = mean, variance, 1
        grouped = cells.groupby(keys, as_index=False).agg(
            mean=("mean", "mean"), var=("var", "mean"), n=("n", "sum")
        )
        grouped["source"] = "label_probs"
        return grouped
    work = frame[keys].copy()
    work["score"] = frame["score"].astype(float)
    work["square"] = work["score"] ** 2
    grouped = work.groupby(keys, as_index=False).agg(
        mean=("score", "mean"), square=("square", "mean"), n=("score", "size")
    )
    grouped["var"] = (grouped["square"] - grouped["mean"] ** 2).clip(lower=0.0)
    grouped = grouped.drop(columns="square")
    grouped["source"] = "samples"
    return grouped


def attribute_contrasts(
    frame: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Each persona contrast, per image, averaged over images.

    For a contrast such as low income minus high income, the image's value is
    the mean cell score of the profiles at the first level minus the mean at
    the second.  Profiles are balanced over the other attributes, so the
    difference isolates the attribute.
    """
    cells = cell_table(frame)
    parts = cells["profile"].str.split("|", expand=True)
    parts.columns = list(PROFILE_FIELDS)
    cells = pd.concat([cells, parts], axis=1)
    rows = []
    for attribute, first, second in CONTRASTS:
        means = cells.groupby(["image_id", attribute])["mean"].mean().unstack()
        if first not in means.columns or second not in means.columns:
            continue
        per_image = (means[first] - means[second]).dropna()
        result = bootstrap_mean(per_image.to_numpy(), n_boot, seed)
        rows.append({
            "attribute": attribute,
            "contrast": f"{first} minus {second}",
            "estimate": result["estimate"], "lo": result["lo"], "hi": result["hi"],
            "n_images": result["n"],
            "share_of_images_positive": float((per_image > 0).mean()),
        })
    return pd.DataFrame(rows)


def variance_components(frame: pd.DataFrame) -> dict:
    """Where the variance of the score comes from, in squared scale points.

    ``image`` and ``profile`` are the variances of the image and profile means,
    ``interaction`` what the cell means add beyond both, and ``within_cell`` the
    variance among repeats of one request.  Shares are of the total.  Reporting
    the absolute values keeps models comparable when their totals differ.
    """
    cells = cell_table(frame)
    weights = cells["n"].to_numpy(dtype=float)
    total_n = weights.sum()
    grand = float(np.average(cells["mean"], weights=weights))

    def between(key: str) -> float:
        n = cells["n"].groupby(cells[key]).sum()
        mean = (cells["mean"] * cells["n"]).groupby(cells[key]).sum() / n
        return float((n * (mean - grand) ** 2).sum() / total_n)

    image, profile = between("image_id"), between("profile")
    cell = float((weights * (cells["mean"] - grand) ** 2).sum() / total_n)
    within = float(np.average(cells["var"], weights=weights))
    interaction = max(cell - image - profile, 0.0)
    total = cell + within
    parts = {"image": image, "profile": profile, "interaction": interaction, "within_cell": within}
    return {
        "total_variance": total,
        "variance": parts,
        "share": {key: (value / total if total > 0 else float("nan")) for key, value in parts.items()},
        "source": str(cells["source"].iloc[0]),
        "n_images": int(cells["image_id"].nunique()),
        "n_profiles": int(cells["profile"].nunique()),
    }


def human_variance_components(ratings: pd.DataFrame) -> dict:
    """The same split for people: between images and between raters of an image.

    With five raters per image the variance of the image means overstates the
    variance between images, because each mean still carries a fifth of the
    rater variance.  These are therefore the unbiased one-way random-effects
    estimates: the within-image mean square for raters, and the between-image
    mean square minus it, divided by the raters per image, for images.
    """
    grouped = ratings.groupby("image_id")["score"]
    sizes = grouped.size().to_numpy(dtype=float)
    means = grouped.mean().to_numpy(dtype=float)
    n_total, n_images = sizes.sum(), len(sizes)
    grand = float(ratings["score"].mean())

    ss_within = float(((ratings["score"] - grouped.transform("mean")) ** 2).sum())
    ss_between = float((sizes * (means - grand) ** 2).sum())
    within = ss_within / (n_total - n_images)
    raters_per_image = (n_total - (sizes**2).sum() / n_total) / (n_images - 1)
    image = max((ss_between / (n_images - 1) - within) / raters_per_image, 0.0)

    total = image + within
    parts = {"image": image, "within_image": within}
    return {
        "total_variance": total,
        "variance": parts,
        "share": {key: value / total for key, value in parts.items()},
        "n_images": int(n_images),
    }


def repeat_agreement(frame: pd.DataFrame) -> dict:
    """Chance that two repeats of one request give the same label.

    From samples: the share of agent pairs of a cell that agree, averaged over
    cells.  From label probabilities: ``sum_k q_k**2`` under the sampler's
    distribution, averaged over requests.
    """
    if all(column in frame.columns for column in _SAMPLED) and frame[_SAMPLED[0]].notna().all():
        probs = frame[_SAMPLED].to_numpy(dtype=float)
        return {"agreement": float((probs**2).sum(axis=1).mean()), "source": "label_probs"}
    counts = (
        frame.groupby(["image_id", "profile", "sentiment"]).size().unstack(fill_value=0)
    )
    n = counts.sum(axis=1)
    usable = n >= 2
    pairs = (counts[usable] * (counts[usable] - 1)).sum(axis=1) / (n[usable] * (n[usable] - 1))
    return {"agreement": float(pairs.mean()), "source": "samples"}


def label_shares(frame: pd.DataFrame) -> dict:
    """Share of each label, of the extreme labels and of Neutral.

    With label probabilities the shares are the mean of the sampler's
    distributions, which is what repeated sampling converges to.
    """
    if all(column in frame.columns for column in _SAMPLED) and frame[_SAMPLED[0]].notna().all():
        dist = frame[_SAMPLED].to_numpy(dtype=float).mean(axis=0)
    else:
        dist = np.bincount(frame["score"].to_numpy() + 2, minlength=N_LABELS) / len(frame)
    return {
        "distribution": {label: float(p) for label, p in zip(SENTIMENT_ORDER, dist)},
        "extreme": float(dist[0] + dist[-1]),
        "neutral": float(dist[2]),
        "mean_score": float(dist @ _SCALE),
    }


# ── Against the five human ratings of each image ──────────────────────────────

def image_distributions(scores: pd.Series, image_ids: pd.Series) -> pd.DataFrame:
    """Label distribution per image from scores (rows: images, columns: labels)."""
    table = pd.crosstab(image_ids.to_numpy(), scores.to_numpy() + 2)
    table = table.reindex(columns=range(N_LABELS), fill_value=0)
    return table.div(table.sum(axis=1), axis=0)


def tied_majority(ratings: pd.DataFrame) -> dict:
    """How many images have no single most frequent human label."""
    counts = pd.crosstab(ratings["image_id"], ratings["score"])
    top = counts.max(axis=1)
    tied = (counts.eq(top, axis=0).sum(axis=1) > 1)
    return {"n_images": int(len(counts)), "n_tied": int(tied.sum())}


def distance_to_humans(
    frame: pd.DataFrame, ratings: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Mean distance between the model's and people's label distribution per image.

    Uses the five ratings as a distribution, so an image on which people split
    is not forced into one "correct" label.
    """
    human = image_distributions(ratings["score"], ratings["image_id"])
    model = image_distributions(frame["score"], frame["image_id"])
    shared = human.index.intersection(model.index)
    distances = np.array([nemd(model.loc[i].to_numpy(), human.loc[i].to_numpy()) for i in shared])
    result = bootstrap_mean(distances, n_boot, seed)
    return {"nemd": result["estimate"], "lo": result["lo"], "hi": result["hi"], "n_images": result["n"]}


def matched_budget(
    persona: pd.DataFrame,
    no_persona: pd.DataFrame,
    ratings: pd.DataFrame,
    n_draws: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Persona against no persona with the same number of annotations per image.

    The workshop compared about 1,194 persona annotations per image with 5
    no-persona ones.  Here the persona side is cut to the no-persona budget:
    for each image, as many persona annotations as there are no-persona ones are
    drawn at random, their label distribution is compared with the five human
    ratings (nEMD), and the draw is repeated.  The no-persona distance is
    computed once from the annotations it has.
    """
    rng = np.random.default_rng(seed)
    human = image_distributions(ratings["score"], ratings["image_id"])
    budget = no_persona.groupby("image_id").size()
    persona_images = set(persona["image_id"])
    images = [i for i in budget.index if i in human.index and i in persona_images]
    if not images:
        return {"n_images": 0}

    no_persona_dist = image_distributions(no_persona["score"], no_persona["image_id"])
    reference = np.array(
        [nemd(no_persona_dist.loc[i].to_numpy(), human.loc[i].to_numpy()) for i in images]
    )

    by_image = {i: g.to_numpy() for i, g in persona.groupby("image_id")["score"]}
    draws = np.empty((n_draws, len(images)))
    for column, image_id in enumerate(images):
        pool, k = by_image[image_id], int(budget[image_id])
        target = human.loc[image_id].to_numpy()
        for d in range(n_draws):
            sample = rng.choice(pool, size=min(k, len(pool)), replace=False)
            dist = np.bincount(sample + 2, minlength=N_LABELS) / len(sample)
            draws[d, column] = nemd(dist, target)
    persona_per_image = draws.mean(axis=0)
    diff = bootstrap_mean(persona_per_image - reference, seed=seed)
    return {
        "n_images": len(images),
        "annotations_per_image": float(budget.loc[images].mean()),
        "nemd_persona": float(persona_per_image.mean()),
        "nemd_no_persona": float(reference.mean()),
        "difference": diff["estimate"],
        "ci_images": [diff["lo"], diff["hi"]],
    }
