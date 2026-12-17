from __future__ import annotations

import numpy as np
import pandas as pd

from perceptsent.corpus import PROFILE_FIELDS
from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED, bootstrap_mean, nemd, nemd_rows

TASKS = {
    "P2-": {"classes": (0, 0, 0, 1, 1), "weights": None},
    "P2+": {"classes": (1, 1, 0, 0, 0), "weights": None},
    "P3": {"classes": (0, 0, 1, 2, 2), "weights": "linear"},
    "P5": {"classes": (0, 1, 2, 3, 4), "weights": "quadratic"},
}
CONSENSUS_THRESHOLDS = (3, 4, 5)
PERSONAS = "personas"
POOLED = "pooled personas"
F1 = "f1"
KAPPA = "kappa"

CONTRASTS = (
    ("gender", "Female", "Male"),
    ("economic_status", "Low income", "High income"),
    ("political_spectrum", "Progressive", "Conservative"),
    ("personality", "Empathetic", "Analytical"),
    ("personality", "Pragmatic", "Analytical"),
    ("personality", "Empathetic", "Pragmatic"),
)

MEAN_RATING = "mean"
EXTREME_SHARE = "extreme"

_SAMPLED = [f"ps_{label}" for label in SENTIMENT_ORDER]
_MODEL = [f"p_{label}" for label in SENTIMENT_ORDER]
_SCALE = np.arange(N_LABELS) - 2


def cell_table(frame: pd.DataFrame, by: tuple[str, ...] = ("image_id", "profile")) -> pd.DataFrame:
    keys = list(by)
    if all(column in frame.columns for column in _SAMPLED) and frame[_SAMPLED[0]].notna().all():
        probs = frame[_SAMPLED].to_numpy(dtype=float)
        mean = probs @ _SCALE
        variance = probs @ (_SCALE**2) - mean**2
        cells = frame[keys].copy()
        cells["mean"], cells["var"], cells["n"] = mean, variance, 1
        cells["extreme"] = probs[:, 0] + probs[:, -1]
        grouped = cells.groupby(keys, as_index=False).agg(
            mean=("mean", "mean"), var=("var", "mean"), n=("n", "sum"),
            extreme=("extreme", "mean"),
        )
        grouped["source"] = "label_probs"
        return grouped
    work = frame[keys].copy()
    work["score"] = frame["score"].astype(float)
    work["square"] = work["score"] ** 2
    work["extreme"] = work["score"].abs().eq(2).astype(float)
    grouped = work.groupby(keys, as_index=False).agg(
        mean=("score", "mean"), square=("square", "mean"), n=("score", "size"),
        extreme=("extreme", "mean"),
    )
    grouped["var"] = (grouped["square"] - grouped["mean"] ** 2).clip(lower=0.0)
    grouped = grouped.drop(columns="square")
    grouped["source"] = "samples"
    return grouped


def attribute_contrasts(
    frame: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED,
    measure: str = MEAN_RATING,
) -> pd.DataFrame:
    cells = cell_table(frame)
    parts = cells["profile"].str.split("|", expand=True)
    parts.columns = list(PROFILE_FIELDS)
    cells = pd.concat([cells, parts], axis=1)
    rows = []
    for attribute, first, second in CONTRASTS:
        means = cells.groupby(["image_id", attribute])[measure].mean().unstack()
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


def within_persona_convergence(frame: pd.DataFrame) -> dict:
    if all(column in frame.columns for column in _SAMPLED) and frame[_SAMPLED[0]].notna().all():
        probs = frame[_SAMPLED].to_numpy(dtype=float)
        mean = probs @ _SCALE
        modal = probs.max(axis=1)
        variance = probs @ (_SCALE**2) - mean**2
        source = "label_probs"
    else:
        keys = ["image_id", "profile"]
        counts = frame.groupby(keys + ["sentiment"]).size().unstack(fill_value=0)
        modal = (counts.max(axis=1) / counts.sum(axis=1)).to_numpy(dtype=float)
        variance = frame.groupby(keys)["score"].var(ddof=1).dropna().to_numpy(dtype=float)
        source = "samples"
    return {
        "modal_ratio": float(modal.mean()),
        "modal_ratio_median": float(np.median(modal)),
        "sentiment_variance": float(variance.mean()) if variance.size else float("nan"),
        "n_groups": int(modal.size),
        "source": source,
    }


def kruskal_wallis_personas(frame: pd.DataFrame) -> dict:
    from scipy.stats import kruskal

    groups = [scores.to_numpy() for _, scores in frame.groupby("profile")["score"]]
    n, k = int(len(frame)), len(groups)
    if k < 2 or frame["score"].nunique() < 2:
        return {"h": float("nan"), "df": k - 1, "p": float("nan"), "n": n,
                "effect_size": float("nan")}
    statistic, p_value = kruskal(*groups)
    return {
        "h": float(statistic), "df": k - 1, "p": float(p_value), "n": n,
        "effect_size": float((statistic - k + 1) / (n - k)),
    }


def label_shares(frame: pd.DataFrame) -> dict:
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


def image_distributions(scores: pd.Series, image_ids: pd.Series) -> pd.DataFrame:
    table = pd.crosstab(image_ids.to_numpy(), scores.to_numpy() + 2)
    table = table.reindex(columns=range(N_LABELS), fill_value=0)
    return table.div(table.sum(axis=1), axis=0)


def tied_majority(ratings: pd.DataFrame) -> dict:
    counts = pd.crosstab(ratings["image_id"], ratings["score"])
    top = counts.max(axis=1)
    tied = (counts.eq(top, axis=0).sum(axis=1) > 1)
    return {"n_images": int(len(counts)), "n_tied": int(tied.sum())}


def distance_to_humans(
    frame: pd.DataFrame, ratings: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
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


def has_sampled(frame: pd.DataFrame) -> bool:
    return all(column in frame.columns for column in _SAMPLED) and bool(frame[_SAMPLED[0]].notna().all())


def image_shares(frame: pd.DataFrame, scored: bool) -> pd.DataFrame:
    if scored:
        shares = frame[_SAMPLED].to_numpy(dtype=float)
    else:
        shares = np.eye(N_LABELS)[frame["score"].to_numpy() + 2]
    table = pd.DataFrame(shares, columns=list(SENTIMENT_ORDER), index=frame["image_id"].to_numpy())
    return table.groupby(level=0).mean()


def persona_shift(
    persona: pd.DataFrame, no_persona: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    scored = has_sampled(persona) and has_sampled(no_persona)
    with_persona, without = image_shares(persona, scored), image_shares(no_persona, scored)
    images = with_persona.index.intersection(without.index)
    if images.empty:
        return {"n_images": 0}
    with_persona, without = with_persona.loc[images], without.loc[images]
    result = {"n_images": int(len(images)), "source": "label_probs" if scored else "samples"}
    measures = {"extreme": [SENTIMENT_ORDER[0], SENTIMENT_ORDER[-1]],
                "neutral": [SENTIMENT_ORDER[N_LABELS // 2]]}
    for measure, labels in measures.items():
        own = with_persona[labels].sum(axis=1).to_numpy()
        bare = without[labels].sum(axis=1).to_numpy()
        difference = bootstrap_mean(own - bare, n_boot, seed)
        result[measure] = {
            "persona": float(own.mean()), "no_persona": float(bare.mean()),
            "difference": difference["estimate"],
            "ci_images": [difference["lo"], difference["hi"]],
        }
    return result


def answers_once(frame: pd.DataFrame) -> bool:
    return not frame.duplicated(["image_id", "profile"]).any()


def profile_share(mean: np.ndarray, variance: np.ndarray) -> float:
    grand = mean.mean()
    total = ((mean - grand) ** 2).mean() + variance.mean()
    if total <= 0:
        return float("nan")
    return float(((mean.mean(axis=0) - grand) ** 2).mean() / total)


def between_models(
    first: pd.DataFrame, second: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    profiles = sorted(set(first["profile"]) & set(second["profile"]))
    sides, answered = [], None
    for frame in (first, second):
        frame = frame[frame["profile"].isin(profiles)]
        cells = cell_table(frame)
        side = {
            "mean": cells.pivot(index="image_id", columns="profile", values="mean"),
            "variance": cells.pivot(index="image_id", columns="profile", values="var"),
            "label": frame.pivot(index="image_id", columns="profile", values="score"),
        }
        complete = side["mean"].reindex(columns=profiles).notna().all(axis=1)
        images = set(complete.index[complete])
        answered = images if answered is None else answered & images
        sides.append(side)
    images = sorted(answered)
    if len(images) < 2 or not profiles:
        return {"n_images": len(images), "n_profiles": len(profiles)}
    sides = [{name: table.loc[images, profiles].to_numpy(dtype=float) for name, table in side.items()}
             for side in sides]
    same = (sides[0]["label"] == sides[1]["label"]).mean(axis=1)
    shares = [profile_share(side["mean"], side["variance"]) for side in sides]
    draws = np.random.default_rng(seed).integers(0, len(images), size=(n_boot, len(images)))
    gaps = np.array([
        profile_share(sides[0]["mean"][draw], sides[0]["variance"][draw])
        - profile_share(sides[1]["mean"][draw], sides[1]["variance"][draw])
        for draw in draws
    ])
    return {
        "n_images": len(images),
        "n_profiles": len(profiles),
        "same_label": {"estimate": float(same.mean()),
                       "ci_images": _interval(same[draws].mean(axis=1))},
        "profile_share": {"first": shares[0], "second": shares[1],
                          "difference": shares[0] - shares[1], "ci_images": _interval(gaps)},
    }


def _shares(distributions: np.ndarray) -> dict[str, float]:
    return {label: float(share) for label, share in zip(SENTIMENT_ORDER, distributions.mean(axis=0))}


def scored_against_generated(frame: pd.DataFrame) -> dict:
    scored = frame[_SAMPLED].to_numpy(dtype=float)
    drawn = np.eye(N_LABELS)[frame["score"].to_numpy() + 2]
    most_probable = scored.argmax(axis=1) == drawn.argmax(axis=1)
    expected = scored.max(axis=1)
    result = {
        "n_annotations": int(len(frame)),
        "shares": {"scored": _shares(scored), "generated": _shares(drawn)},
        "largest_share_difference": float(np.abs(scored.mean(axis=0) - drawn.mean(axis=0)).max()),
    }
    if "sampled_mass" in frame.columns and frame["sampled_mass"].notna().all():
        result["lowest_mass"] = float(frame["sampled_mass"].min())
    if "scored_opening" in frame.columns and frame["scored_opening"].notna().all():
        opening = frame["scored_opening"].to_numpy(dtype=bool)

        def side(rows: np.ndarray) -> dict:
            return {
                "n_annotations": int(rows.sum()),
                "share": float(rows.mean()),
                "generated_is_most_probable": float(most_probable[rows].mean()) if rows.any() else None,
                "expected": float(expected[rows].mean()) if rows.any() else None,
            }

        result["openings"] = {"scored": side(opening), "other": side(~opening)}
    return result


def probabilities_against_repeats(
    scored: pd.DataFrame, repeated: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    keys = ["image_id", "profile"]
    counts = repeated.groupby(keys + ["score"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(_SCALE), fill_value=0)
    counts = counts[counts.sum(axis=1) >= 2]
    probabilities = scored.drop_duplicates(keys).set_index(keys)[_SAMPLED]
    pairs = counts.index.intersection(probabilities.index)
    if pairs.empty:
        return {"n_pairs": 0}
    drawn = counts.loc[pairs].to_numpy(dtype=float)
    given = probabilities.loc[pairs].to_numpy(dtype=float)
    n = drawn.sum(axis=1)
    frequency = drawn / n[:, None]
    images = pairs.get_level_values("image_id").to_numpy()
    most_probable = given.argmax(axis=1)

    def variance(distribution: np.ndarray) -> np.ndarray:
        return distribution @ (_SCALE**2) - (distribution @ _SCALE) ** 2

    measures = {
        "modal_ratio": (given.max(axis=1), frequency.max(axis=1)),
        "sentiment_variance": (variance(given), variance(frequency) * n / (n - 1)),
        "repeat_agreement": ((given**2).sum(axis=1), (drawn * (drawn - 1)).sum(axis=1) / (n * (n - 1))),
        "most_probable_label": (given.max(axis=1), frequency[np.arange(len(pairs)), most_probable]),
    }
    result = {
        "n_pairs": int(len(pairs)),
        "n_images": int(len(set(images))),
        "n_repeats": int(n.sum()),
        "same_most_frequent_label": float((most_probable == frequency.argmax(axis=1)).mean()),
        "shares": {"scored": _shares(given), "repeats": _shares(frequency)},
        "largest_share_difference": float(np.abs(given.mean(axis=0) - frequency.mean(axis=0)).max()),
    }
    for measure, (single, many) in measures.items():
        by_image = pd.DataFrame({"single": single, "many": many}).groupby(images).mean()
        difference = bootstrap_mean((by_image["single"] - by_image["many"]).to_numpy(), n_boot, seed)
        result[measure] = {
            "probabilities": float(single.mean()), "repeats": float(many.mean()),
            "difference": difference["estimate"], "ci_images": [difference["lo"], difference["hi"]],
        }
    sources = {"probabilities": scored.drop_duplicates(keys), "repeats": repeated}
    held = {source: frame[pd.MultiIndex.from_frame(frame[keys]).isin(pairs)]
            for source, frame in sources.items()}
    result["variance"] = {source: variance_components(frame)["share"] for source, frame in held.items()}
    result["contrasts"] = {
        source: attribute_contrasts(frame, n_boot, seed).to_dict(orient="records")
        for source, frame in held.items()
    }
    result["hours"] = {source: timed_hours(frame) for source, frame in held.items()}
    repeats = held["repeats"]
    if "scored_opening" in repeats.columns and repeats["scored_opening"].notna().all():
        result["openings"] = repeats_by_opening(probabilities.loc[pairs], repeats, n_boot, seed)
    return result


def repeats_by_opening(
    given: pd.DataFrame, repeats: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    scored = given.to_numpy(dtype=float)
    most_probable = pd.DataFrame(
        {"label": scored.argmax(axis=1) - 2, "expected": scored.max(axis=1)}, index=given.index)
    held = repeats.join(most_probable, on=["image_id", "profile"], how="inner")
    opening = held["scored_opening"].to_numpy(dtype=bool)
    expected = held["expected"].to_numpy(dtype=float)
    observed = (held["score"] == held["label"]).to_numpy(dtype=float)
    images, image_of = np.unique(held["image_id"].to_numpy(), return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(images), size=(n_boot, len(images)))

    def by_image(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.bincount(image_of[rows], weights=values[rows], minlength=len(images))

    def side(rows: np.ndarray) -> dict:
        counted = {"n_repeats": int(rows.sum()), "share": float(rows.mean())}
        if not rows.any():
            return {**counted, "probabilities": None, "repeats": None, "difference": None,
                    "ci_images": [None, None]}
        n = by_image(np.ones(len(held)), rows)
        awaited, seen = by_image(expected, rows), by_image(observed, rows)
        with np.errstate(invalid="ignore", divide="ignore"):
            resampled = (awaited[draws] - seen[draws]).sum(axis=1) / n[draws].sum(axis=1)
        return {
            **counted,
            "probabilities": float(awaited.sum() / n.sum()),
            "repeats": float(seen.sum() / n.sum()),
            "difference": float((awaited.sum() - seen.sum()) / n.sum()),
            "ci_images": _interval(resampled),
        }

    return {"scored": side(opening), "other": side(~opening)}


def first_repeats(repeated: pd.DataFrame, kept: int) -> pd.DataFrame:
    return repeated[repeated.groupby(["image_id", "profile"]).cumcount() < kept]


def timed_hours(frame: pd.DataFrame) -> float | None:
    if "seconds" not in frame.columns or frame["seconds"].isna().any():
        return None
    return float(frame["seconds"].sum() / 3600)


def probabilities_on_images(
    scored: pd.DataFrame, images, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED,
) -> dict:
    held = scored[scored["image_id"].isin(set(images))].drop_duplicates(["image_id", "profile"])
    if held.empty:
        return {"n_pairs": 0}
    given = held[_SAMPLED].to_numpy(dtype=float)
    return {
        "n_pairs": int(len(held)),
        "n_images": int(held["image_id"].nunique()),
        "most_probable_label": float(given.max(axis=1).mean()),
        "shares": _shares(given),
        "variance": variance_components(held)["share"],
        "contrasts": attribute_contrasts(held, n_boot, seed).to_dict(orient="records"),
        "hours": timed_hours(held),
    }


def one_rater_reference(
    answers: dict[str, pd.DataFrame], ratings: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    labels = np.eye(N_LABELS)
    rater, by_label = {}, {}
    for image_id, scores in ratings.groupby("image_id")["score"]:
        if len(scores) < 2:
            continue
        given = labels[scores.to_numpy() + 2]
        others = (given.sum(axis=0) - given) / (len(scores) - 1)
        rater[image_id] = float(nemd_rows(given, others).mean())
        by_label[image_id] = [float(nemd_rows(np.tile(label, (len(scores), 1)), others).mean())
                              for label in labels]
    held_out = pd.Series(rater, dtype=float)
    costs = pd.DataFrame.from_dict(by_label, orient="index", columns=range(N_LABELS))
    reference = bootstrap_mean(held_out.to_numpy(), n_boot, seed)
    result = {
        "n_images": reference["n"],
        "rater": {"nemd": reference["estimate"], "lo": reference["lo"], "hi": reference["hi"]},
        "answers": {},
    }
    for name, frame in answers.items():
        given = image_distributions(frame["score"], frame["image_id"])
        images = given.index.intersection(held_out.index)
        if images.empty:
            continue
        distance = (given.loc[images].to_numpy() * costs.loc[images].to_numpy()).sum(axis=1)
        own = bootstrap_mean(distance, n_boot, seed)
        beside = bootstrap_mean(distance - held_out.loc[images].to_numpy(), n_boot, seed)
        result["answers"][name] = {
            "n_images": own["n"], "nemd": own["estimate"], "lo": own["lo"], "hi": own["hi"],
            "minus_rater": beside["estimate"], "ci_images": [beside["lo"], beside["hi"]],
        }
    return result


def consensus_classes(ratings: pd.DataFrame, classes: tuple[int, ...], threshold: int) -> pd.Series:
    codes = np.asarray(classes)[ratings["score"].to_numpy() + 2]
    votes = pd.crosstab(ratings["image_id"].to_numpy(), codes)
    top = votes.max(axis=1)
    kept = (top >= threshold) & (votes.eq(top, axis=0).sum(axis=1) == 1)
    return votes[kept].idxmax(axis=1)


def predicted_classes(frame: pd.DataFrame, classes: tuple[int, ...], by: tuple[str, ...]) -> pd.Series:
    codes = np.asarray(classes)[frame["score"].to_numpy() + 2]
    votes = pd.crosstab([frame[key].to_numpy() for key in by], codes)
    return votes.idxmax(axis=1)


def confusion_tables(truth: np.ndarray, predicted: np.ndarray, n_classes: int) -> np.ndarray:
    rows = np.arange(predicted.shape[0])[:, None]
    answered = predicted >= 0
    cells = (rows * n_classes + truth[None, :]) * n_classes + np.where(answered, predicted, 0)
    counts = np.bincount(cells[answered], minlength=predicted.shape[0] * n_classes**2)
    return counts.reshape(predicted.shape[0], n_classes, n_classes).astype(float)


def macro_f1(tables: np.ndarray) -> np.ndarray:
    hits = np.diagonal(tables, axis1=1, axis2=2)
    support, called = tables.sum(axis=2), tables.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(support + called > 0, 2 * hits / (support + called), 0.0)
    present = support > 0
    n_present = present.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_present >= 2, (scores * present).sum(axis=1) / n_present, np.nan)


def cohen_kappa(tables: np.ndarray, weights: str | None) -> np.ndarray:
    first, second = np.indices(tables.shape[1:])
    cost = {None: first != second, "linear": np.abs(first - second),
            "quadratic": (first - second) ** 2}[weights].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = tables / tables.sum(axis=(1, 2), keepdims=True)
        expected = observed.sum(axis=2)[:, :, None] * observed.sum(axis=1)[:, None, :]
        chance = (cost * expected).sum(axis=(1, 2))
        return np.where(chance > 0, 1 - (cost * observed).sum(axis=(1, 2)) / chance, np.nan)


def _interval(samples: np.ndarray) -> list[float | None]:
    kept = samples[~np.isnan(samples)]
    if kept.size == 0:
        return [None, None]
    lo, hi = np.quantile(kept, [0.025, 0.975])
    return [float(lo), float(hi)]


def _number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def task_agreement(
    persona: pd.DataFrame, no_persona: dict[str, pd.DataFrame], ratings: pd.DataFrame,
    n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED,
) -> list[dict]:
    records = []
    for task, spec in TASKS.items():
        classes, n_classes = spec["classes"], max(spec["classes"]) + 1
        by_profile = predicted_classes(persona, classes, ("profile", "image_id")).unstack()
        conditions = {POOLED: predicted_classes(persona, classes, ("image_id",))}
        for name, frame in no_persona.items():
            conditions[name] = predicted_classes(frame, classes, ("image_id",))
        for threshold in CONSENSUS_THRESHOLDS:
            truth = consensus_classes(ratings, classes, threshold)
            images = truth.index.intersection(by_profile.columns)
            reference = truth.loc[images].to_numpy()
            if len(images) < 2 or len(set(reference)) < 2:
                continue
            answers = [by_profile.reindex(columns=images)]
            answers += [predictions.reindex(images).to_frame().T for predictions in conditions.values()]
            predicted = pd.concat(answers).fillna(-1).to_numpy().astype(int)
            n_profiles = len(by_profile)

            def scores(sample: np.ndarray) -> dict[str, np.ndarray]:
                tables = confusion_tables(reference[sample], predicted[:, sample], n_classes)
                return {F1: macro_f1(tables), KAPPA: cohen_kappa(tables, spec["weights"])}

            def summary(values: np.ndarray) -> np.ndarray:
                with np.errstate(invalid="ignore"):
                    own = np.nanmean(values[:n_profiles]) if not np.isnan(values[:n_profiles]).all() \
                        else np.nan
                rest = values[n_profiles:]
                return np.concatenate([[own], rest, own - rest[1:]])

            point = scores(np.arange(len(images)))
            rng = np.random.default_rng(seed)
            draws = {measure: [] for measure in point}
            for _ in range(n_boot):
                resampled = scores(rng.integers(0, len(images), size=len(images)))
                for measure, values in resampled.items():
                    draws[measure].append(summary(values))
            for measure, values in point.items():
                estimates = summary(values)
                samples = np.asarray(draws[measure]) if n_boot else np.full((1, len(estimates)), np.nan)
                names = [PERSONAS, *conditions]
                profiles = values[:n_profiles]
                for position, name in enumerate(names):
                    record = {
                        "task": task, "threshold": threshold, "n_images": int(len(images)),
                        "measure": measure, "condition": name,
                        "estimate": _number(estimates[position]),
                        "ci_images": _interval(samples[:, position]),
                    }
                    if name == PERSONAS and not np.isnan(profiles).all():
                        lowest, highest = int(np.nanargmin(profiles)), int(np.nanargmax(profiles))
                        record["lowest"] = float(profiles[lowest])
                        record["highest"] = float(profiles[highest])
                        record["lowest_profile"] = str(by_profile.index[lowest])
                        record["highest_profile"] = str(by_profile.index[highest])
                    if name in no_persona:
                        shifted = len(names) + position - 2
                        record["personas_minus"] = _number(estimates[shifted])
                        record["minus_ci_images"] = _interval(samples[:, shifted])
                    records.append(record)
    return records
