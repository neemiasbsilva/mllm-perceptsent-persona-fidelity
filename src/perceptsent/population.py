from __future__ import annotations

import numpy as np
import pandas as pd

from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.fidelity import NO_PERSONA, leave_one_out
from perceptsent.groups import BR, GROUPS, NON_BR
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED, _quantiles, nemd_rows, spearman

MATCHED = "personas"
SWAPPED = "personas swapped"
OTHER_GROUP = "other group"
ANNOTATORS = "annotators"
BOTH = "both groups"
COMPONENTS = ("accuracy", "adaptability", "structure")
MEASURES = (*COMPONENTS, "pfs")
MIN_RATINGS = 2
MIN_CELLS_FOR_STRUCTURE = 3
TIE_DECIMALS = 12
OTHER = {BR: NON_BR, NON_BR: BR}
_SCALE = np.arange(N_LABELS) - 2


def pairwise(cells: np.ndarray) -> np.ndarray:
    first, second = np.triu_indices(len(cells), 1)
    return np.round(nemd_rows(cells[first], cells[second]), TIE_DECIMALS)


def geometric_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    if np.isnan(array).any():
        return float("nan")
    if (array <= 0).any():
        return 0.0
    return float(np.exp(np.log(array).mean()))


def symmetric_ratio(ratio: float) -> float:
    if np.isnan(ratio):
        return float("nan")
    return 0.0 if ratio <= 0 else float(min(ratio, 1.0 / ratio))


def orientation_credit(orientation: float, survey_ordered: bool) -> float:
    if not survey_ordered:
        return 1.0
    return float(np.clip(orientation, 0.0, 1.0)) if np.isfinite(orientation) else 0.0


def binding_component(components: dict[str, float]) -> str | None:
    best = None
    for name, value in components.items():
        if not np.isnan(value) and (best is None or value < components[best]):
            best = name
    return best


def fidelity_score(survey: np.ndarray, model: np.ndarray) -> dict:
    n_cells = len(survey)
    structured = n_cells >= MIN_CELLS_FOR_STRUCTURE
    accuracy = float(np.clip(1.0 - nemd_rows(survey, model).mean(), 0.0, 1.0))
    ratio = rho = orientation = float("nan")
    flat = False
    if n_cells >= 2:
        survey_pairs, model_pairs = pairwise(survey), pairwise(model)
        spread = float(np.median(survey_pairs))
        ratio = float(np.median(model_pairs)) / spread if spread > 0 else float("nan")
        flat = structured and bool(np.ptp(model_pairs) == 0)
        if structured:
            rho = spearman(survey_pairs, model_pairs)
    positions = np.arange(survey.shape[1])
    survey_means = np.round(survey @ positions, TIE_DECIMALS)
    model_means = np.round(model @ positions, TIE_DECIMALS)
    survey_ordered = bool(np.ptp(survey_means) > 0)
    if survey_ordered and structured:
        orientation = spearman(survey_means, model_means)
    if flat:
        structure = 0.0
    elif np.isnan(rho):
        structure = float("nan")
    else:
        structure = min(max(0.0, rho), orientation_credit(orientation, survey_ordered))
    components = {"accuracy": accuracy, "adaptability": symmetric_ratio(ratio),
                  "structure": structure}
    return {
        "n_cells": int(n_cells),
        **components,
        "pfs": geometric_mean(list(components.values())),
        "ratio": ratio,
        "rho": rho,
        "orientation": orientation,
        "centre": float(1.0 - nemd_rows(survey.mean(axis=0), model.mean(axis=0))),
        "binding": binding_component(components),
    }


def conditional_cells(
    strata: np.ndarray, values: np.ndarray, image_weights: np.ndarray | None = None
) -> np.ndarray:
    weights = strata if image_weights is None else strata * image_weights[:, None]
    mass = weights.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights.T @ values) / mass[:, None]


def held_out_cells(ratings: pd.DataFrame, group: str, images: pd.Index) -> np.ndarray:
    onehot = np.eye(N_LABELS)[ratings["score"].to_numpy() + 2]
    image_ids, labels, others = leave_one_out(ratings, group, onehot)
    position = pd.Index(images).get_indexer(image_ids)
    inside = position >= 0
    position, labels, others = position[inside], labels[inside], others[inside]
    counts = np.bincount(position, minlength=len(images))
    cells = np.zeros((len(images), N_LABELS, others.shape[1]))
    np.add.at(cells, (position, labels.argmax(axis=1)), others / counts[position][:, None])
    return cells


def held_out_reference(
    strata: np.ndarray, held_out: np.ndarray, image_weights: np.ndarray | None = None
) -> np.ndarray:
    weights = np.ones(len(strata)) if image_weights is None else image_weights
    mass = (strata * weights[:, None]).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.tensordot(weights, held_out, axes=(0, 0)) / mass[:, None]


def rated_by_both(ratings: pd.DataFrame, minimum: int = MIN_RATINGS) -> pd.Index:
    counts = ratings.groupby(["image_id", "group"]).size().unstack(fill_value=0)
    for group in GROUPS:
        if group not in counts.columns:
            counts[group] = 0
    keep = (counts[BR] >= minimum) & (counts[NON_BR] >= minimum)
    return pd.Index(sorted(counts.index[keep]))


def group_vectors(
    ratings: pd.DataFrame, vectors: np.ndarray, group: str, images: pd.Index
) -> np.ndarray:
    mask = (ratings["group"] == group).to_numpy()
    table = pd.DataFrame(np.asarray(vectors, dtype=float)[mask]).groupby(
        ratings["image_id"].to_numpy()[mask]).mean()
    return table.loc[images].to_numpy(dtype=float)


def populations(own: dict[str, str], conditions: list[str], scope: str) -> dict[str, dict]:
    if scope == BOTH:
        out = {MATCHED: dict(own), SWAPPED: {group: own[OTHER[group]] for group in GROUPS}}
        if NO_PERSONA in conditions:
            out[NO_PERSONA] = {group: NO_PERSONA for group in GROUPS}
    else:
        out = {condition: {scope: condition} for condition in conditions}
    out[OTHER_GROUP] = {group: OTHER_GROUP for group in (GROUPS if scope == BOTH else (scope,))}
    return out


def contrast_pairs(own: dict[str, str], conditions: list[str], scope: str) -> list[tuple]:
    if scope == BOTH:
        pairs = [(MATCHED, SWAPPED), (MATCHED, NO_PERSONA), (MATCHED, OTHER_GROUP)]
    else:
        pairs = [(own[scope], own[OTHER[scope]]), (own[scope], NO_PERSONA),
                 (own[scope], OTHER_GROUP)]
    return [(a, b) for a, b in pairs if b in conditions or b in (SWAPPED, OTHER_GROUP)]


def population_fidelity(
    ratings: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    own: dict[str, str],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    images = rated_by_both(ratings)
    for table in tables.values():
        images = images.intersection(table.index)
    empty = {"n_images": int(len(images)), "scores": pd.DataFrame(), "contrasts": pd.DataFrame(),
             "cells": pd.DataFrame()}
    if len(images) == 0:
        return empty
    kept = ratings[ratings["image_id"].isin(images)].reset_index(drop=True)
    onehot = np.eye(N_LABELS)[kept["score"].to_numpy() + 2]
    human = {group: group_vectors(kept, onehot, group, images) for group in GROUPS}
    held_out = {group: held_out_cells(kept, group, images) for group in GROUPS}
    model = {name: table.loc[images].to_numpy(dtype=float) for name, table in tables.items()}
    conditions = list(tables)
    scopes = (BOTH, *GROUPS)

    def cells(image_weights: np.ndarray | None) -> dict:
        out = {ANNOTATORS: {}, OTHER_GROUP: {}, **{name: {} for name in conditions}}
        for group in GROUPS:
            by = human[OTHER[group]]
            out[ANNOTATORS][group] = conditional_cells(by, human[group], image_weights)
            out[OTHER_GROUP][group] = held_out_reference(by, held_out[OTHER[group]], image_weights)
            for name in conditions:
                out[name][group] = conditional_cells(by, model[name], image_weights)
        return out

    def scores(image_weights: np.ndarray | None) -> dict:
        table = cells(image_weights)
        out = {}
        for scope in scopes:
            members = GROUPS if scope == BOTH else (scope,)
            survey = np.vstack([table[ANNOTATORS][group] for group in members])
            filled = np.isfinite(survey).all(axis=1)
            for population, sources in populations(own, conditions, scope).items():
                stand_in = np.vstack([table[sources[group]][group] for group in members])
                out[scope, population] = fidelity_score(survey[filled], stand_in[filled])
        return out

    point = scores(None)
    rng = np.random.default_rng(seed)
    samples = {key: {measure: [] for measure in MEASURES} for key in point}
    for _ in range(n_boot):
        drawn = np.bincount(rng.integers(0, len(images), size=len(images)),
                            minlength=len(images)).astype(float)
        for key, result in scores(drawn).items():
            for measure in MEASURES:
                samples[key][measure].append(result[measure])
    samples = {key: {measure: np.asarray(values, dtype=float)
                     for measure, values in by_measure.items()}
               for key, by_measure in samples.items()}

    rows = []
    for (scope, population), result in point.items():
        row = {"scope": scope, "population": population, "n_images": int(len(images)),
               **result}
        for measure in MEASURES:
            row[f"{measure}_lo"], row[f"{measure}_hi"] = _quantiles(
                samples[scope, population][measure], 0.95)
        rows.append(row)

    contrasts = []
    for scope in scopes:
        for first, second in contrast_pairs(own, conditions, scope):
            for measure in MEASURES:
                a, b = point[scope, first][measure], point[scope, second][measure]
                lo, hi = _quantiles(
                    samples[scope, first][measure] - samples[scope, second][measure], 0.95)
                contrasts.append({"scope": scope, "population": first, "against": second,
                                  "measure": measure, "difference": a - b, "lo": lo, "hi": hi})

    cell_rows = []
    for source, by_group in cells(None).items():
        for group, matrix in by_group.items():
            for stratum, row in zip(SENTIMENT_ORDER, matrix, strict=True):
                if not np.isfinite(row).all():
                    continue
                cell_rows.append({
                    "population": source, "group": group, "stratum": stratum,
                    **{label: float(share) for label, share in zip(SENTIMENT_ORDER, row)},
                    "mean_score": float(row @ _SCALE),
                })
    return {"n_images": int(len(images)), "scores": pd.DataFrame(rows),
            "contrasts": pd.DataFrame(contrasts), "cells": pd.DataFrame(cell_rows)}
