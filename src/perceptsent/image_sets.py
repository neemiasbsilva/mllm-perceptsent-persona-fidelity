"""Image sets for the extension runs (plan section 3.1).

Two kinds of run cost different amounts per image, so they use different sets:

``fidelity``
    Every image rated by both annotator groups (3,270), plus the workshop
    images outside that pool (26), so the workshop images keep every condition.
    Three conditions per image: BR persona, counterpart persona, no persona.

``profiles_0050`` ⊂ ``profiles_0300`` ⊂ ``profiles_1000``
    The 24 workshop profiles.  The first set is the 50 workshop images.  The
    larger ones add images from the pool with at least two ratings from each
    group, stratified by scene and by the image's mean human rating.

Nesting comes from one fixed ordering of the pool.  Inside each stratum the
images get a random rank ``r`` and the key ``(r + 0.5) / stratum_size``; sorting
the whole pool by that key interleaves the strata, so the first ``n`` images
are a proportionally stratified sample for every ``n``.  Any other size can be
cut from the same ordering later without disturbing the sets already run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perceptsent.data import ROOT, image_table
from perceptsent.groups import image_group_counts, shared_image_ids

IMAGE_SETS_DIR = ROOT / "data" / "image_sets"
WORKSHOP_CORPUS = ROOT / "outputs" / "qwen-vl" / "annotations_baseline.jsonl"
PROFILE_SIZES = (50, 300, 1000)
DEFAULT_SEED = 42


def workshop_image_ids(corpus: Path | str | None = None) -> list[str]:
    """The 50 image IDs of the workshop corpus, sorted."""
    path = Path(corpus or WORKSHOP_CORPUS)
    ids: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["image_id"])
    return sorted(ids)


def stratified_order(
    image_ids: list[str],
    strata: pd.Series,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """Order *image_ids* so that every prefix is proportionally stratified.

    Args:
        image_ids: The pool.
        strata:    Stratum label of each image, indexed by image ID.
        seed:      Seed of the within-stratum shuffle and of the tie-break.
    """
    rng = np.random.default_rng(seed)
    keyed: list[tuple[float, float, str]] = []
    pool = pd.Series(strata.loc[sorted(image_ids)])
    for _, members in pool.groupby(pool, sort=True):
        ids = sorted(members.index)
        ranks = rng.permutation(len(ids))
        ties = rng.random(len(ids))
        for image_id, rank, tie in zip(ids, ranks, ties):
            keyed.append(((rank + 0.5) / len(ids), float(tie), image_id))
    keyed.sort()
    return [image_id for _, _, image_id in keyed]


def build_image_sets(
    ratings: pd.DataFrame,
    workshop_ids: list[str],
    sizes: tuple[int, ...] = PROFILE_SIZES,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Return the image-ID lists, in run order.

    Args:
        ratings:      Ratings with a ``group`` column.
        workshop_ids: The workshop's image IDs; they open every list.
        sizes:        Sizes of the nested profile sets, including the workshop
                      set itself as the smallest.
        seed:         Seed of the stratified ordering.

    Returns:
        ``fidelity``, ``profiles_pool_order`` and one ``profiles_NNNN`` per size.
    """
    counts = image_group_counts(ratings)
    table = image_table(ratings)
    workshop = sorted(workshop_ids)
    shared = shared_image_ids(counts, 1)
    shared_two = shared_image_ids(counts, 2)

    strata = table["scene"].astype(str) + "|" + table["band"].astype(str)
    pool = sorted(set(shared_two) - set(workshop))
    ordered_pool = stratified_order(pool, strata, seed)

    workshop_set = set(workshop)
    sets: dict[str, list[str]] = {
        "fidelity": workshop + [i for i in shared if i not in workshop_set],
        "profiles_pool_order": ordered_pool,
    }
    for size in sorted(sizes):
        extra = size - len(workshop)
        if extra < 0:
            raise ValueError(f"profile set of {size} is smaller than the workshop set")
        if extra > len(ordered_pool):
            raise ValueError(
                f"profile set of {size} needs {extra} new images; the pool has "
                f"{len(ordered_pool)}"
            )
        sets[f"profiles_{size:04d}"] = workshop + ordered_pool[:extra]
    return sets


def describe_set(image_ids: list[str], ratings: pd.DataFrame) -> dict:
    """Counts that describe one set: strata and how many images have both groups."""
    counts = image_group_counts(ratings)
    table = image_table(ratings)
    ids = list(image_ids)
    sub = table.loc[ids]
    strata = (sub["scene"].astype(str) + "|" + sub["band"].astype(str)).value_counts()
    both = set(shared_image_ids(counts, 1))
    both_two = set(shared_image_ids(counts, 2))
    return {
        "n": len(ids),
        "rated_by_both_groups": sum(1 for i in ids if i in both),
        "two_ratings_from_each_group": sum(1 for i in ids if i in both_two),
        "strata": {key: int(value) for key, value in sorted(strata.items())},
        "sha256": sha256_of_ids(ids),
    }


def sha256_of_ids(image_ids: list[str]) -> str:
    """Hash of a list in order, for run manifests."""
    return hashlib.sha256("\n".join(image_ids).encode("utf-8")).hexdigest()


def write_image_sets(sets: dict[str, list[str]], out_dir: Path | str | None = None) -> Path:
    """Write one ``<name>.txt`` per set, one image ID per line, in run order."""
    target = Path(out_dir or IMAGE_SETS_DIR)
    target.mkdir(parents=True, exist_ok=True)
    for name, ids in sets.items():
        (target / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return target


def read_image_ids(path: Path | str) -> list[str]:
    """Read an image-ID list: one ID per line, blanks and ``#`` comments skipped.

    Order is kept and duplicates are dropped, because the order of a profile
    set is its stratified run order.
    """
    seen: set[str] = set()
    ids: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            image_id = line.strip()
            if not image_id or image_id.startswith("#") or image_id in seen:
                continue
            seen.add(image_id)
            ids.append(image_id)
    return ids
