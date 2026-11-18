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
    return hashlib.sha256("\n".join(image_ids).encode("utf-8")).hexdigest()


def write_image_sets(sets: dict[str, list[str]], out_dir: Path | str | None = None) -> Path:
    target = Path(out_dir or IMAGE_SETS_DIR)
    target.mkdir(parents=True, exist_ok=True)
    for name, ids in sets.items():
        (target / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return target


def read_image_ids(path: Path | str) -> list[str]:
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
