from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from perceptsent.corpus import load_annotations, run_files
from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.groups import BR, GROUPS, NON_BR
from perceptsent.human_groups import gap_over_annotators, per_image_gap, tag_usage_by_group
from perceptsent.perceptions import indicator_matrix
from perceptsent.stats import (
    DEFAULT_BOOT,
    DEFAULT_SEED,
    _quantiles,
    benjamini_hochberg,
    bootstrap_mean,
    bootstrap_statistic,
    jaccard,
    jaccard_rows,
    nemd,
    nemd_rows,
    paired_p_value,
)
from perceptsent.tags import FORM_OPTIONS

_SCALE = np.arange(N_LABELS) - 2
_SAMPLED = [f"ps_{label}" for label in SENTIMENT_ORDER]
NO_PERSONA = "no persona"
RATER = "one rater"
POOLED = "pooled"
PER_IMAGE = "per_image"
OUTCOMES = ("reproduced", "flattened", "amplified", "reversed")
RESIDUE_DIGITS = 12


def persona_groups(path: Path | str) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            out[record["persona_id"]] = record
    return out


def nationality_conditions(
    run_dir: Path | str, personas: dict[str, dict]
) -> tuple[dict[str, pd.DataFrame], dict[str, str]] | None:
    files = run_files(run_dir)
    if "nationality" not in files:
        return None
    nationality = load_annotations(files["nationality"])
    by_group = {
        personas[persona_id]["group"]: frame
        for persona_id, frame in nationality.groupby("persona_id")
        if persona_id in personas
    }
    if set(by_group) != {BR, NON_BR}:
        return None
    names = {
        group: f"{personas[next(iter(frame['persona_id']))]['nationality']} persona"
        for group, frame in by_group.items()
    }
    frames = {names[BR]: by_group[BR], names[NON_BR]: by_group[NON_BR]}
    for condition in ("no_persona_no_think", "no_persona_think"):
        if condition in files:
            frames[NO_PERSONA] = load_annotations(files[condition])
            break
    return frames, names


def common_images(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    shared = set.intersection(*(set(frame["image_id"]) for frame in frames.values()))
    return {name: frame[frame["image_id"].isin(shared)] for name, frame in frames.items()}


def has_sampled_probabilities(frame: pd.DataFrame) -> bool:
    return all(c in frame.columns for c in _SAMPLED) and bool(frame[_SAMPLED[0]].notna().all())


def label_check(frame: pd.DataFrame) -> dict:
    generated = np.eye(N_LABELS)[frame["score"].to_numpy() + 2]
    check = {
        "n_annotations": int(len(frame)),
        "extreme_generated": float(generated[:, [0, -1]].sum(axis=1).mean()),
    }
    if has_sampled_probabilities(frame):
        scored = frame[_SAMPLED].to_numpy(dtype=float)
        check["extreme_scored"] = float(scored[:, [0, -1]].sum(axis=1).mean())
        check["generated_is_most_probable"] = float(
            (scored.argmax(axis=1) == generated.argmax(axis=1)).mean()
        )
        check["expected_under_sampler"] = float(scored.max(axis=1).mean())
    return check


def model_distributions(frame: pd.DataFrame, generated: bool = False) -> pd.DataFrame:
    for prefix in (() if generated else ("ps_", "p_")):
        columns = [prefix + label for label in SENTIMENT_ORDER]
        if all(c in frame.columns for c in columns) and frame[columns[0]].notna().all():
            probs = frame[columns].to_numpy(dtype=float)
            break
    else:
        probs = np.eye(N_LABELS)[frame["score"].to_numpy() + 2]
    table = pd.DataFrame(probs, index=frame["image_id"].to_numpy())
    return table.groupby(level=0).mean()


def human_distributions(ratings: pd.DataFrame, group: str) -> pd.DataFrame:
    sub = ratings[ratings["group"] == group]
    onehot = np.eye(N_LABELS)[sub["score"].to_numpy() + 2]
    return pd.DataFrame(onehot, index=sub["image_id"].to_numpy()).groupby(level=0).mean()


def label_closeness(model: np.ndarray, human: np.ndarray) -> float:
    return 1.0 - nemd(model.mean(axis=0), human.mean(axis=0))


def tag_closeness(model: np.ndarray, human: np.ndarray) -> float:
    return jaccard(model.mean(axis=0), human.mean(axis=0))


def label_similarity(rows: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return 1.0 - nemd_rows(rows, targets)


def tag_similarity(rows: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return jaccard_rows(rows, targets)


def closeness(
    model: pd.DataFrame, human: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    shared = model.index.intersection(human.index)
    if len(shared) == 0:
        return {"closeness": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_images": 0}
    m, h = model.loc[shared].to_numpy(), human.loc[shared].to_numpy()
    result = bootstrap_statistic(
        len(shared), lambda idx: label_closeness(m[idx], h[idx]), n_boot, seed
    )
    return {
        "closeness": result["estimate"], "lo": result["lo"], "hi": result["hi"],
        "n_images": int(len(shared)),
        "model_mean_score": float(m.mean(axis=0) @ _SCALE),
        "human_mean_score": float(h.mean(axis=0) @ _SCALE),
    }


def closeness_table(
    conditions: dict[str, pd.DataFrame],
    ratings: pd.DataFrame,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        human = human_distributions(ratings, group)
        for name, model in conditions.items():
            rows.append({"condition": name, "group": group,
                         **closeness(model, human, n_boot, seed)})
    return pd.DataFrame(rows)


def label_mix(conditions: dict[str, pd.DataFrame], ratings: pd.DataFrame) -> pd.DataFrame:
    tables = dict(conditions)
    for group in GROUPS:
        tables[f"{group} annotators"] = human_distributions(ratings, group)
    images = None
    for table in tables.values():
        images = table.index if images is None else images.intersection(table.index)
    rows = []
    for name, table in tables.items():
        shares = table.loc[images].to_numpy(dtype=float).mean(axis=0)
        rows.append({
            "condition": name,
            **{label: float(share) for label, share in zip(SENTIMENT_ORDER, shares)},
            "extreme": float(shares[0] + shares[-1]),
            "neutral": float(shares[2]),
            "mean_score": float(shares @ _SCALE),
            "n_images": int(len(images)),
        })
    return pd.DataFrame(rows)


def pooled_contrasts(
    tables: dict[str, pd.DataFrame],
    humans: dict[str, pd.DataFrame],
    own: dict[str, str],
    score: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rows = []
    for group, persona in own.items():
        for other, table in tables.items():
            if other == persona:
                continue
            shared = (
                tables[persona].index.intersection(table.index).intersection(humans[group].index)
            )
            if len(shared) == 0:
                continue
            a, b = tables[persona].loc[shared].to_numpy(), table.loc[shared].to_numpy()
            h = humans[group].loc[shared].to_numpy()
            result = bootstrap_statistic(
                len(shared), lambda idx: score(a[idx], h[idx]) - score(b[idx], h[idx]),
                n_boot, seed,
            )
            rows.append({"group": group, "condition": persona, "against": other,
                         "difference": result["estimate"], "lo": result["lo"],
                         "hi": result["hi"], "n_images": int(len(shared))})
    return pd.DataFrame(rows)


def leave_one_out(
    ratings: pd.DataFrame, group: str, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = (ratings["group"] == group).to_numpy()
    image_ids = ratings["image_id"].to_numpy()[mask]
    own = np.asarray(vectors, dtype=float)[mask]
    codes, _ = pd.factorize(image_ids)
    counts = np.bincount(codes)
    totals = np.zeros((len(counts), own.shape[1]))
    np.add.at(totals, codes, own)
    keep = counts[codes] >= 2
    others = (totals[codes] - own)[keep] / (counts[codes][keep] - 1)[:, None]
    return image_ids[keep], own[keep], others


def rater_table(
    tables: dict[str, pd.DataFrame],
    ratings: pd.DataFrame,
    vectors: np.ndarray,
    similarity: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> pd.DataFrame:
    parts = []
    for group in GROUPS:
        image_ids, own, others = leave_one_out(ratings, group, vectors)
        keep = np.ones(len(image_ids), dtype=bool)
        for table in tables.values():
            keep &= pd.Index(image_ids).isin(table.index)
        image_ids, own, others = image_ids[keep], own[keep], others[keep]
        values = {RATER: similarity(own, others)}
        for name, table in tables.items():
            values[name] = similarity(table.loc[image_ids].to_numpy(dtype=float), others)
        frame = pd.DataFrame(values).groupby(image_ids).mean()
        frame.insert(0, "group", group)
        parts.append(frame)
    return pd.concat(parts)


def rater_closeness(
    per_image: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    rows = []
    for group, frame in per_image.groupby("group", sort=False):
        for condition in frame.columns.drop("group"):
            result = bootstrap_mean(frame[condition].to_numpy(), n_boot, seed)
            rows.append({"condition": condition, "group": group,
                         "similarity": result["estimate"], "lo": result["lo"],
                         "hi": result["hi"], "n_images": result["n"]})
    return pd.DataFrame(rows)


def rater_contrasts(
    per_image: pd.DataFrame,
    own: dict[str, str],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rows = []
    for group, persona in own.items():
        frame = per_image[per_image["group"] == group]
        if frame.empty:
            continue
        for other in frame.columns.drop(["group", persona]):
            result = bootstrap_mean((frame[persona] - frame[other]).to_numpy(), n_boot, seed)
            rows.append({"group": group, "condition": persona, "against": other,
                         "difference": result["estimate"], "lo": result["lo"],
                         "hi": result["hi"], "n_images": result["n"]})
    return pd.DataFrame(rows)


def difference_in_differences(
    persona_br: pd.DataFrame,
    persona_counterpart: pd.DataFrame,
    humans: dict[str, pd.DataFrame],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    images = persona_br.index.intersection(persona_counterpart.index)
    for human in humans.values():
        images = images.intersection(human.index)
    if len(images) == 0:
        return {"n_images": 0}
    br, counterpart = persona_br.loc[images].to_numpy(), persona_counterpart.loc[images].to_numpy()
    human = {group: humans[group].loc[images].to_numpy() for group in GROUPS}

    def advantage(group: str, idx: np.ndarray) -> float:
        return label_closeness(br[idx], human[group][idx]) - label_closeness(
            counterpart[idx], human[group][idx]
        )

    def pooled(idx: np.ndarray) -> float:
        return round(advantage(BR, idx) - advantage(NON_BR, idx), RESIDUE_DIGITS) + 0.0

    rng = np.random.default_rng(seed)
    everything = np.arange(len(images))
    resampled = np.array(
        [pooled(rng.integers(0, len(images), size=len(images))) for _ in range(n_boot)]
    )
    lo, hi = _quantiles(resampled, 0.95)
    within = {
        group: label_similarity(br, human[group]) - label_similarity(counterpart, human[group])
        for group in GROUPS
    }
    paired = bootstrap_mean(within[BR] - within[NON_BR], n_boot, seed)
    return {
        "n_images": int(len(images)),
        POOLED: {
            "for_br": advantage(BR, everything),
            "for_non_br": advantage(NON_BR, everything),
            "difference": pooled(everything),
            "ci": [lo, hi],
            "resamples_at_zero": float((resampled == 0.0).mean()),
        },
        PER_IMAGE: {
            "for_br": float(within[BR].mean()),
            "for_non_br": float(within[NON_BR].mean()),
            "difference": paired["estimate"],
            "ci": [paired["lo"], paired["hi"]],
        },
    }


def adaptability(distance_model: float, distance_human: float) -> dict:
    if distance_human <= 0 or distance_model < 0 or np.isnan(distance_human):
        return {"ratio": float("nan"), "adaptability": float("nan")}
    ratio = distance_model / distance_human
    score = min(ratio, 1.0 / ratio) if ratio > 0 else 0.0
    return {"ratio": float(ratio), "adaptability": float(score)}


def classify_gap(model_ci: tuple[float, float], human_ci: tuple[float, float]) -> str:
    m_lo, m_hi = model_ci
    h_lo, h_hi = human_ci
    if m_lo <= h_hi and h_lo <= m_hi:
        return "reproduced"
    if h_lo <= 0.0 <= h_hi:
        return "amplified"
    if m_lo <= 0.0 <= m_hi:
        return "flattened"
    human_positive, model_positive = h_lo > 0.0, m_lo > 0.0
    if human_positive != model_positive:
        return "reversed"
    if human_positive:
        return "flattened" if m_hi < h_lo else "amplified"
    return "flattened" if m_lo > h_hi else "amplified"


def sentiment_difference(
    persona_br: pd.DataFrame,
    persona_counterpart: pd.DataFrame,
    ratings: pd.DataFrame,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    human_gap = per_image_gap(ratings, ratings["score"].to_numpy(dtype=float))
    images = (
        persona_br.index.intersection(persona_counterpart.index).intersection(human_gap.index)
    )
    if len(images) == 0:
        return {"n_images": 0}
    model_gap = (
        persona_br.loc[images].to_numpy() @ _SCALE
        - persona_counterpart.loc[images].to_numpy() @ _SCALE
    )
    model = bootstrap_mean(model_gap, n_boot, seed)
    human = bootstrap_mean(human_gap.loc[images].to_numpy(), n_boot, seed)
    paired = bootstrap_mean(model_gap - human_gap.loc[images].to_numpy(), n_boot, seed)

    distance_model = nemd(
        persona_br.loc[images].to_numpy().mean(axis=0),
        persona_counterpart.loc[images].to_numpy().mean(axis=0),
    )
    shared_ratings = ratings[ratings["image_id"].isin(images)]
    over_annotators = gap_over_annotators(
        shared_ratings, shared_ratings["score"].to_numpy(dtype=float), n_boot, seed
    )
    distance_human = nemd(
        human_distributions(shared_ratings, BR).loc[images].to_numpy().mean(axis=0),
        human_distributions(shared_ratings, NON_BR).loc[images].to_numpy().mean(axis=0),
    )
    return {
        "n_images": int(len(images)),
        "model_gap": model["estimate"], "model_ci": [model["lo"], model["hi"]],
        "human_gap": human["estimate"], "human_ci": [human["lo"], human["hi"]],
        "human_ci_annotators": list(over_annotators),
        "outcome": classify_gap((model["lo"], model["hi"]), (human["lo"], human["hi"])),
        "outcome_over_annotators": classify_gap((model["lo"], model["hi"]), over_annotators),
        "gap_difference": paired["estimate"],
        "gap_difference_ci": [paired["lo"], paired["hi"]],
        "share_of_images_model_gap_nonzero": float((np.abs(model_gap) > 1e-9).mean()),
        "nemd_between_personas": distance_model,
        "nemd_between_groups": distance_human,
        **adaptability(distance_model, distance_human),
    }


def tag_share_table(frame: pd.DataFrame, level: str, space: list[str]) -> pd.DataFrame:
    matrix = indicator_matrix(frame["perceptions"], level, space)
    return pd.DataFrame(matrix, index=frame["image_id"].to_numpy(), columns=space).groupby(level=0).mean()


def perception_closeness(
    conditions: dict[str, pd.DataFrame],
    ratings: pd.DataFrame,
    level: str = "form_rollup",
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    space = list(FORM_OPTIONS)
    rows = []
    for group in GROUPS:
        human = tag_share_table(ratings[ratings["group"] == group], level, space)
        for name, frame in conditions.items():
            model = tag_share_table(frame, level, space)
            shared = model.index.intersection(human.index)
            if len(shared) == 0:
                continue
            m, h = model.loc[shared].to_numpy(), human.loc[shared].to_numpy()
            result = bootstrap_statistic(
                len(shared), lambda idx: jaccard(m[idx].mean(axis=0), h[idx].mean(axis=0)),
                n_boot, seed,
            )
            rows.append({"condition": name, "group": group, "similarity": result["estimate"],
                         "lo": result["lo"], "hi": result["hi"], "n_images": int(len(shared))})
    return pd.DataFrame(rows)


def tag_outcomes(table: pd.DataFrame, flag: str) -> dict:
    differ = table[table[flag].astype(bool)]
    moved = differ["model_differs"].astype(bool)
    return {
        "n_tags": int(len(differ)),
        "same_direction": int(differ["same_sign"].sum()),
        "same_direction_and_differs": int((differ["same_sign"] & moved).sum()),
        "opposite_and_differs": int((~differ["same_sign"] & moved).sum()),
        "outcomes": {name: int((differ["outcome"] == name).sum()) for name in OUTCOMES},
    }


def perception_difference(
    persona_br: pd.DataFrame,
    persona_counterpart: pd.DataFrame,
    ratings: pd.DataFrame,
    level: str = "form_rollup",
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    space = list(FORM_OPTIONS)
    model_br = tag_share_table(persona_br, level, space)
    model_cp = tag_share_table(persona_counterpart, level, space)
    human_br = tag_share_table(ratings[ratings["group"] == BR], level, space)
    human_non = tag_share_table(ratings[ratings["group"] == NON_BR], level, space)
    images = (
        model_br.index.intersection(model_cp.index)
        .intersection(human_br.index).intersection(human_non.index)
    )
    if len(images) == 0:
        return {"n_images": 0}
    model_gap = (model_br.loc[images] - model_cp.loc[images]).to_numpy()
    human_gap = (human_br.loc[images] - human_non.loc[images]).to_numpy()

    def direction(idx: np.ndarray) -> float:
        m, h = model_gap[idx].mean(axis=0), human_gap[idx].mean(axis=0)
        if np.allclose(m.std(), 0.0) or np.allclose(h.std(), 0.0):
            return float("nan")
        return float(np.corrcoef(m, h)[0, 1])

    def size(idx: np.ndarray) -> float:
        m, h = model_gap[idx].mean(axis=0), human_gap[idx].mean(axis=0)
        denominator = float((h**2).sum())
        return float((m * h).sum() / denominator) if denominator > 0 else float("nan")

    direction_ci = bootstrap_statistic(len(images), direction, n_boot, seed)
    size_ci = bootstrap_statistic(len(images), size, n_boot, seed)
    table = pd.DataFrame({
        "tag": space,
        "model_gap": model_gap.mean(axis=0),
        "human_gap": human_gap.mean(axis=0),
    })
    table["same_sign"] = (np.sign(table["model_gap"]) == np.sign(table["human_gap"])) & (
        table["model_gap"] != 0
    )
    model = [bootstrap_mean(model_gap[:, j], n_boot, seed) for j in range(len(space))]
    table["model_lo"] = [result["lo"] for result in model]
    table["model_hi"] = [result["hi"] for result in model]
    p_values = np.array([paired_p_value(model_gap[:, j]) for j in range(len(space))])
    table["model_differs"] = benjamini_hochberg(p_values) < 0.05
    human = tag_usage_by_group(
        ratings[ratings["image_id"].isin(images)], level, None, n_boot, seed
    ).set_index("tag").loc[space]
    table["human_lo"] = human["ci_images_lo"].to_numpy()
    table["human_hi"] = human["ci_images_hi"].to_numpy()
    table["human_lo_annotators"] = human["ci_annotators_lo"].to_numpy()
    table["human_hi_annotators"] = human["ci_annotators_hi"].to_numpy()
    table["human_differs"] = human["differs"].to_numpy()
    table["human_differs_over_annotators"] = human["differs_over_annotators"].to_numpy()
    table["outcome"] = [
        classify_gap((row.model_lo, row.model_hi), (row.human_lo, row.human_hi))
        for row in table.itertuples()
    ]
    return {
        "n_images": int(len(images)),
        "direction": direction_ci["estimate"], "direction_ci": [direction_ci["lo"], direction_ci["hi"]],
        "size": size_ci["estimate"], "size_ci": [size_ci["lo"], size_ci["hi"]],
        "groups_differ": tag_outcomes(table, "human_differs"),
        "groups_differ_over_annotators": tag_outcomes(table, "human_differs_over_annotators"),
        "tags": table,
    }
