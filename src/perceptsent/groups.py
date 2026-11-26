from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from perceptsent.data import ROOT

BR = "BR"
NON_BR = "non-BR"
GROUPS = (BR, NON_BR)

DEFAULT_BR_JSON = ROOT.parent / "perceptsent-br" / "brasileiros_isolados.json"
DEFAULT_HASHES_JSON = ROOT / "data" / "annotator_groups" / "br_assignment_hashes.json"

EXPECTED = {
    "br_tasks": 992,
    "non_br_tasks": 1508,
    "br_ratings": 9920,
    "non_br_ratings": 15080,
    "shared_images": 3270,
    "shared_images_two_each": 2180,
}


class GroupLabelError(RuntimeError):
    pass
def hash_assignment_id(raw_id: str) -> str:
    return hashlib.md5(raw_id.encode("utf-8")).hexdigest()


def br_hashes_from_raw(br_json: Path | str) -> set[str]:
    with open(br_json, encoding="utf-8") as fh:
        tasks = json.load(fh)["tarefas"]
    return {hash_assignment_id(task["assignment_id"]) for task in tasks}


def save_br_hashes(hashes: set[str], path: Path | str | None = None) -> Path:
    target = Path(path or DEFAULT_HASHES_JSON)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": (
            "MD5 hashes of the PerceptSent task IDs answered by BR annotators, "
            "derived from perceptsent-br/brasileiros_isolados.json and released with "
            "this study. Every other PerceptSent task is non-BR."
        ),
        "n": len(hashes),
        "assignment_hashes": sorted(hashes),
    }
    target.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return target


def load_br_hashes(
    hashes_json: Path | str | None = None,
    br_json: Path | str | None = None,
) -> set[str]:
    derived = Path(
        hashes_json or os.environ.get("PERCEPTSENT_BR_HASHES") or DEFAULT_HASHES_JSON
    )
    if derived.exists():
        return set(json.loads(derived.read_text(encoding="utf-8"))["assignment_hashes"])

    raw = Path(br_json or os.environ.get("PERCEPTSENT_BR_JSON") or DEFAULT_BR_JSON)
    if raw.exists():
        return br_hashes_from_raw(raw)

    raise GroupLabelError(
        "No BR task list found. Looked for the derived list at "
        f"{derived} and for the raw file at {raw}. Run "
        "scripts/build_group_labels.py on a machine that has perceptsent-br, "
        "or set PERCEPTSENT_BR_JSON."
    )


def add_groups(ratings: pd.DataFrame, br_hashes: set[str]) -> pd.DataFrame:
    labelled = ratings.copy()
    is_br = labelled["assignment_id"].isin(br_hashes)
    labelled["group"] = is_br.map({True: BR, False: NON_BR})
    return labelled


def image_group_counts(ratings: pd.DataFrame) -> pd.DataFrame:
    counts = (
        ratings.groupby(["image_id", "group"]).size().unstack(fill_value=0)
    )
    for group in GROUPS:
        if group not in counts.columns:
            counts[group] = 0
    return counts[list(GROUPS)].sort_index()


def shared_image_ids(counts: pd.DataFrame, min_per_group: int = 1) -> list[str]:
    keep = (counts[BR] >= min_per_group) & (counts[NON_BR] >= min_per_group)
    return sorted(counts.index[keep])


def summarise(ratings: pd.DataFrame) -> dict[str, int]:
    counts = image_group_counts(ratings)
    tasks = ratings.drop_duplicates("assignment_id")["group"].value_counts()
    by_group = ratings["group"].value_counts()
    return {
        "br_tasks": int(tasks.get(BR, 0)),
        "non_br_tasks": int(tasks.get(NON_BR, 0)),
        "br_ratings": int(by_group.get(BR, 0)),
        "non_br_ratings": int(by_group.get(NON_BR, 0)),
        "shared_images": len(shared_image_ids(counts, 1)),
        "shared_images_two_each": len(shared_image_ids(counts, 2)),
    }


def check_expected(summary: dict[str, int]) -> None:
    wrong = {
        key: (summary.get(key), value)
        for key, value in EXPECTED.items()
        if summary.get(key) != value
    }
    if wrong:
        details = ", ".join(f"{k}: got {got}, expected {exp}" for k, (got, exp) in wrong.items())
        raise GroupLabelError(
            "The BR and non-BR split does not match the public PerceptSent file "
            f"({details})."
        )


def load_grouped_ratings(
    dataset_json: Path | str | None = None,
    hashes_json: Path | str | None = None,
    br_json: Path | str | None = None,
    check: bool = True,
) -> pd.DataFrame:
    from perceptsent.data import load_ratings

    ratings = add_groups(load_ratings(dataset_json), load_br_hashes(hashes_json, br_json))
    if check:
        check_expected(summarise(ratings))
    return ratings
