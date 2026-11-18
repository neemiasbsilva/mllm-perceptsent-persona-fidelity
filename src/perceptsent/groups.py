"""BR and non-BR annotator groups.

The public PerceptSent file hashes every task and worker ID with MD5.  The raw
IDs of the Brazilian tasks are in ``../perceptsent-br/brasileiros_isolados.json``,
so hashing those gives the set of public task IDs that belong to BR annotators.
Every other task is non-BR: the paper does not call them US because their
countries are not confirmed.

Two sources, tried in this order:

1. ``data/private/br_assignment_hashes.json`` — the derived list of hashed task
   IDs, written by ``scripts/build_group_labels.py``.  It lets the analysis run
   on a machine that does not have the raw Brazilian file.  The folder is
   git-ignored: whether the per-task BR flag may be released is an open point
   with the PerceptSent authors.
2. The raw Brazilian file itself.
"""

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
DEFAULT_HASHES_JSON = ROOT / "data" / "private" / "br_assignment_hashes.json"

# Counts the mapping must reproduce on the public PerceptSent file.  A mismatch
# means the wrong Brazilian file or a changed dataset, and every downstream
# number would be wrong without any error.
EXPECTED = {
    "br_tasks": 992,
    "non_br_tasks": 1508,
    "br_ratings": 9920,
    "non_br_ratings": 15080,
    "shared_images": 3270,
    "shared_images_two_each": 2180,
}


class GroupLabelError(RuntimeError):
    """The BR task list is missing or does not match the dataset."""


def hash_assignment_id(raw_id: str) -> str:
    """MD5 of a raw task ID, as used by the public PerceptSent file."""
    return hashlib.md5(raw_id.encode("utf-8")).hexdigest()


def br_hashes_from_raw(br_json: Path | str) -> set[str]:
    """Hash every task ID in the raw Brazilian file."""
    with open(br_json, encoding="utf-8") as fh:
        tasks = json.load(fh)["tarefas"]
    return {hash_assignment_id(task["assignment_id"]) for task in tasks}


def save_br_hashes(hashes: set[str], path: Path | str | None = None) -> Path:
    """Write the derived list of BR task hashes (git-ignored location)."""
    target = Path(path or DEFAULT_HASHES_JSON)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": (
            "MD5 hashes of the PerceptSent task IDs answered by BR annotators. "
            "Derived from perceptsent-br/brasileiros_isolados.json. Not for release "
            "until the PerceptSent authors agree."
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
    """Return the hashed IDs of the BR tasks.

    Looks for the derived list first and the raw Brazilian file second.  Both
    locations can be overridden by argument or by the ``PERCEPTSENT_BR_HASHES``
    and ``PERCEPTSENT_BR_JSON`` environment variables.
    """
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
    """Return *ratings* with a ``group`` column (``BR`` or ``non-BR``)."""
    labelled = ratings.copy()
    is_br = labelled["assignment_id"].isin(br_hashes)
    labelled["group"] = is_br.map({True: BR, False: NON_BR})
    return labelled


def image_group_counts(ratings: pd.DataFrame) -> pd.DataFrame:
    """Return ratings per image and group: columns ``BR`` and ``non-BR``."""
    counts = (
        ratings.groupby(["image_id", "group"]).size().unstack(fill_value=0)
    )
    for group in GROUPS:
        if group not in counts.columns:
            counts[group] = 0
    return counts[list(GROUPS)].sort_index()


def shared_image_ids(counts: pd.DataFrame, min_per_group: int = 1) -> list[str]:
    """Images with at least *min_per_group* ratings from each group."""
    keep = (counts[BR] >= min_per_group) & (counts[NON_BR] >= min_per_group)
    return sorted(counts.index[keep])


def summarise(ratings: pd.DataFrame) -> dict[str, int]:
    """Counts that describe the split, in the keys of :data:`EXPECTED`."""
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
    """Raise if the split does not reproduce the known counts."""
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
    """Load the ratings with their ``group`` column, verified by default."""
    from perceptsent.data import load_ratings

    ratings = add_groups(load_ratings(dataset_json), load_br_hashes(hashes_json, br_json))
    if check:
        check_expected(summarise(ratings))
    return ratings
