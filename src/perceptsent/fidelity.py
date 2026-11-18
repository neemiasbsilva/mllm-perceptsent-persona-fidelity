"""Fidelity of LLM personas against the real annotators they stand for.

Plan section 3.5.  A persona stands for a real group; fidelity is how well the
agent under that persona stands in for the people of that group, on the same
images.  It has two parts, which are two terms of Population Fidelity
(da Silva et al., arXiv:2609.36253):

**Closeness** (accuracy).  Is each persona's answer distribution close to its
own group's?  ``1 - nEMD`` between the two label distributions, each averaged
over the same images.  Reported as a table of conditions (BR persona,
counterpart persona, no persona) against groups (BR, non-BR): a faithful
persona is closer to its own group than the other persona is, and closer than
the same model with no persona.

**Difference** (adaptability).  When the persona changes, do the answers
change the way the real groups differ?  Closeness cannot show this: when two
groups answer alike, a model that ignores the persona is close to both.  The
difference compares the gap between the two personas with the gap between the
two groups, per image.  The personas can reproduce the real gap, flatten it,
amplify it or reverse it.

The third term of the score, structure, needs at least three groups and is not
defined for two.

Where the model's distribution comes from
-----------------------------------------
Per request, in this order of preference: the sampler's label probabilities
(``ps_*`` columns, what repeated agents would sample), the model's
probabilities (``p_*``), or the sampled label as a one-hot vector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.groups import BR, GROUPS, NON_BR
from perceptsent.human_groups import per_image_gap
from perceptsent.perceptions import indicator_matrix
from perceptsent.stats import (
    DEFAULT_BOOT,
    DEFAULT_SEED,
    bootstrap_mean,
    bootstrap_statistic,
    cosine,
    nemd,
)
from perceptsent.tags import FORM_OPTIONS

_SCALE = np.arange(N_LABELS) - 2
NO_PERSONA = "no persona"


# ── Distributions per image ───────────────────────────────────────────────────

def model_distributions(frame: pd.DataFrame) -> pd.DataFrame:
    """Label distribution per image for one condition (rows: images)."""
    for prefix in ("ps_", "p_"):
        columns = [prefix + label for label in SENTIMENT_ORDER]
        if all(c in frame.columns for c in columns) and frame[columns[0]].notna().all():
            probs = frame[columns].to_numpy(dtype=float)
            break
    else:
        probs = np.eye(N_LABELS)[frame["score"].to_numpy() + 2]
    table = pd.DataFrame(probs, index=frame["image_id"].to_numpy())
    return table.groupby(level=0).mean()


def human_distributions(ratings: pd.DataFrame, group: str) -> pd.DataFrame:
    """Label distribution per image for one annotator group."""
    sub = ratings[ratings["group"] == group]
    onehot = np.eye(N_LABELS)[sub["score"].to_numpy() + 2]
    return pd.DataFrame(onehot, index=sub["image_id"].to_numpy()).groupby(level=0).mean()


# ── Closeness ─────────────────────────────────────────────────────────────────

def closeness(
    model: pd.DataFrame, human: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """``1 - nEMD`` between the model's and the group's label distribution.

    Both distributions are averaged over the images they share, every image
    weighing the same, and the interval resamples those images.
    """
    shared = model.index.intersection(human.index)
    if len(shared) == 0:
        return {"closeness": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_images": 0}
    m, h = model.loc[shared].to_numpy(), human.loc[shared].to_numpy()

    def statistic(idx: np.ndarray) -> float:
        return 1.0 - nemd(m[idx].mean(axis=0), h[idx].mean(axis=0))

    result = bootstrap_statistic(len(shared), statistic, n_boot, seed)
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
    """Closeness of every condition to every annotator group.

    Args:
        conditions: condition name → per-image model distributions.
        ratings:    human ratings with a ``group`` column.
    """
    rows = []
    for group in GROUPS:
        human = human_distributions(ratings, group)
        for name, model in conditions.items():
            rows.append({"condition": name, "group": group,
                         **closeness(model, human, n_boot, seed)})
    return pd.DataFrame(rows)


# ── Difference ────────────────────────────────────────────────────────────────

def adaptability(distance_model: float, distance_human: float) -> dict:
    """``min(A, 1/A)`` with ``A = distance_model / distance_human``.

    Below one the model compresses the difference between the groups; above
    one it exaggerates it.  When people barely differ the ratio is unstable,
    which is why the gap is also reported in scale points.
    """
    if distance_human <= 0 or distance_model < 0 or np.isnan(distance_human):
        return {"ratio": float("nan"), "adaptability": float("nan")}
    ratio = distance_model / distance_human
    score = min(ratio, 1.0 / ratio) if ratio > 0 else 0.0
    return {"ratio": float(ratio), "adaptability": float(score)}


def classify_gap(model_ci: tuple[float, float], human_ci: tuple[float, float]) -> str:
    """Name the outcome from the two intervals of the gap (both over images).

    ``reproduced``  the intervals overlap
    ``flattened``   the personas differ less than the groups do
    ``amplified``   the personas differ more than the groups do, including a
                    gap between personas where the groups show none
    ``reversed``    the personas differ in the opposite direction
    """
    m_lo, m_hi = model_ci
    h_lo, h_hi = human_ci
    if m_lo <= h_hi and h_lo <= m_hi:
        return "reproduced"
    if h_lo <= 0.0 <= h_hi:
        return "amplified"          # people show no gap; the personas show one
    if m_lo <= 0.0 <= m_hi:
        return "flattened"          # people show a gap; the personas show none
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
    """The gap between the two personas against the gap between the two groups.

    Both gaps are BR minus the other, in scale points, computed per image on the
    images that have both personas and both groups.
    """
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

    distance_model = nemd(
        persona_br.loc[images].to_numpy().mean(axis=0),
        persona_counterpart.loc[images].to_numpy().mean(axis=0),
    )
    shared_ratings = ratings[ratings["image_id"].isin(images)]
    distance_human = nemd(
        human_distributions(shared_ratings, BR).loc[images].to_numpy().mean(axis=0),
        human_distributions(shared_ratings, NON_BR).loc[images].to_numpy().mean(axis=0),
    )
    return {
        "n_images": int(len(images)),
        "model_gap": model["estimate"], "model_ci": [model["lo"], model["hi"]],
        "human_gap": human["estimate"], "human_ci": [human["lo"], human["hi"]],
        "outcome": classify_gap((model["lo"], model["hi"]), (human["lo"], human["hi"])),
        "share_of_images_model_gap_nonzero": float((np.abs(model_gap) > 1e-9).mean()),
        "nemd_between_personas": distance_model,
        "nemd_between_groups": distance_human,
        **adaptability(distance_model, distance_human),
    }


# ── Perceptions ───────────────────────────────────────────────────────────────

def tag_share_table(frame: pd.DataFrame, level: str, space: list[str]) -> pd.DataFrame:
    """Per image, the share of annotations that mention each tag of *space*."""
    matrix = indicator_matrix(frame["perceptions"], level, space)
    return pd.DataFrame(matrix, index=frame["image_id"].to_numpy(), columns=space).groupby(level=0).mean()


def perception_closeness(
    conditions: dict[str, pd.DataFrame],
    ratings: pd.DataFrame,
    level: str = "form_rollup",
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Similarity of tag usage between every condition and every group.

    Cosine between the two usage profiles over the form options, each averaged
    over the shared images.  ``conditions`` maps a name to that condition's
    annotations (a frame with ``image_id`` and ``perceptions``).
    """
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
                len(shared), lambda idx: cosine(m[idx].mean(axis=0), h[idx].mean(axis=0)),
                n_boot, seed,
            )
            rows.append({"condition": name, "group": group, "similarity": result["estimate"],
                         "lo": result["lo"], "hi": result["hi"], "n_images": int(len(shared))})
    return pd.DataFrame(rows)


def perception_difference(
    persona_br: pd.DataFrame,
    persona_counterpart: pd.DataFrame,
    ratings: pd.DataFrame,
    level: str = "form_rollup",
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Do the tags that one group uses more also go up under its persona?

    For every form option: the within-image gap in usage between the two
    personas and between the two groups (BR minus the other).  ``direction`` is
    the correlation of the two sets of gaps across options, ``size`` the slope
    of the personas' gaps on the groups' gaps (1 reproduces, 0 flattens, above
    1 amplifies).  Both carry an interval over images.
    """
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
    table["same_sign"] = np.sign(table["model_gap"]) == np.sign(table["human_gap"])
    return {
        "n_images": int(len(images)),
        "direction": direction_ci["estimate"], "direction_ci": [direction_ci["lo"], direction_ci["hi"]],
        "size": size_ci["estimate"], "size_ci": [size_ci["lo"], size_ci["hi"]],
        "tags": table,
    }
