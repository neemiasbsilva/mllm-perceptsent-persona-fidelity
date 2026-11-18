"""Small statistical helpers shared by the analyses.

Everything here treats **images as the unit of inference**.  Annotations of one
image are not independent draws, so intervals come from resampling images (or
annotators, where stated), never from pooling annotations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from perceptsent.data import N_LABELS

DEFAULT_BOOT = 2000
DEFAULT_SEED = 20261117


# ── Distributions and distances ───────────────────────────────────────────────

def score_distribution(
    scores: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Distribution over the five labels from scores on the -2..+2 scale."""
    values = np.asarray(scores, dtype=int) + 2
    if values.size == 0:
        return np.full(N_LABELS, np.nan)
    w = None if weights is None else np.asarray(weights, dtype=float)
    counts = np.bincount(values, weights=w, minlength=N_LABELS).astype(float)
    total = counts.sum()
    return counts / total if total > 0 else np.full(N_LABELS, np.nan)


def nemd(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray) -> float:
    """Normalised earth mover's distance between two ordinal distributions.

    ``sum_k |F_p(k) - F_q(k)| / (K - 1)``: 0 for identical distributions, 1 when
    all mass sits at opposite ends of the scale.  This is the distance behind
    the accuracy term of Population Fidelity (arXiv:2609.36253).
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"shapes differ: {p_arr.shape} and {q_arr.shape}")
    k = p_arr.shape[-1]
    gap = np.abs(np.cumsum(p_arr, axis=-1) - np.cumsum(q_arr, axis=-1))
    return float(gap[..., :-1].sum(axis=-1) / (k - 1))


def expected_score(distribution: Sequence[float] | np.ndarray) -> float:
    """Mean score on the -2..+2 scale of a distribution over the five labels."""
    dist = np.asarray(distribution, dtype=float)
    return float((dist * (np.arange(dist.shape[-1]) - 2)).sum(axis=-1))


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """Cosine similarity; ``nan`` when either vector is all zeros."""
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 identical, 1 disjoint)."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    mid = 0.5 * (p_arr + q_arr)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())

    return 0.5 * _kl(p_arr, mid) + 0.5 * _kl(q_arr, mid)


# ── Bootstraps ────────────────────────────────────────────────────────────────

def _quantiles(samples: np.ndarray, level: float) -> tuple[float, float]:
    samples = samples[~np.isnan(samples)]
    if samples.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> dict[str, float]:
    """Mean of per-image values with a percentile interval over images."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    lo, hi = _quantiles(arr[idx].mean(axis=1), level)
    return {"estimate": float(arr.mean()), "lo": lo, "hi": hi, "n": int(arr.size)}


def bootstrap_statistic(
    n_items: int,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> dict[str, float]:
    """Interval for any statistic of a set of items (images or annotators).

    *statistic* receives an array of item indices, with repeats, and returns a
    number.  It is called once with every index for the point estimate and
    *n_boot* times with resampled indices.
    """
    rng = np.random.default_rng(seed)
    estimate = float(statistic(np.arange(n_items)))
    samples = np.array(
        [statistic(rng.integers(0, n_items, size=n_items)) for _ in range(n_boot)],
        dtype=float,
    )
    lo, hi = _quantiles(samples, level)
    return {"estimate": estimate, "lo": lo, "hi": hi, "n": int(n_items)}


# ── Tests across many items ───────────────────────────────────────────────────

def paired_p_value(differences: Sequence[float] | np.ndarray) -> float:
    """Two-sided p-value that the mean per-image difference is zero.

    A t statistic on per-image differences.  With thousands of images the
    normal approximation is safe, and it needs no assumption about the shape
    of each image's difference.
    """
    from scipy import stats as sps

    arr = np.asarray(differences, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 2 or np.allclose(arr.std(ddof=1), 0.0):
        return float("nan")
    t_stat = arr.mean() / (arr.std(ddof=1) / np.sqrt(arr.size))
    return float(2 * sps.t.sf(abs(t_stat), df=arr.size - 1))


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (``nan`` entries stay ``nan``)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    valid = ~np.isnan(p)
    m = int(valid.sum())
    if m == 0:
        return adjusted
    order = np.argsort(p[valid])
    ranked = p[valid][order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0.0, 1.0)
    adjusted[valid] = out
    return adjusted
