"""Reconstruct the persona source files consumed by the annotation pipeline.

``outputs/personas_baseline.jsonl`` is not distributed with this repository, but
every persona it described is recoverable from the published annotations: each
record in ``outputs/qwen-vl/annotations_baseline.jsonl`` carries a ``persona_id`` and the
four flat demographic attributes under ``raw_demographics``.  Rebuilding from
that file guarantees the re-runs use the *same persona identities* as the paper,
which a fresh ``generate_demographics.py`` run would not (it mints new UUIDs).

Two outputs:

``--rebuild-full``
    All 1,200 agents (24 profiles x 50 agents) -> ``personas_baseline.jsonl``.

``--dimension DIM``
    The economic-status style subset: the two profiles that differ *only* in
    ``DIM``, with the remaining three attributes pinned to fixed levels.  50
    agents per profile, so 100 agents in total.  Holding the other dimensions
    constant isolates the ``DIM`` contrast; see ``--fix`` to choose the levels.

Usage
-----
# Full 1,200-agent file
uv run python scripts/build_persona_subset.py --rebuild-full

# The 100-agent economic-status subset (defaults shown explicitly)
uv run python scripts/build_persona_subset.py \\
    --dimension economic_status \\
    --fix gender=Female,political_spectrum=Conservative,personality=Analytical

# Fewer agents per profile — useful for the temperature-0 arm, where greedy
# decoding makes replicate agents produce byte-identical annotations
uv run python scripts/build_persona_subset.py \\
    --dimension economic_status --agents-per-profile 5 \\
    --output outputs/personas_economic_status_t0.jsonl
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

DEMOGRAPHIC_FIELDS = ("gender", "economic_status", "political_spectrum", "personality")

# Lexicographically-first level of each dimension, so the held-constant levels
# are chosen deterministically rather than hand-picked to favour a result.
DEFAULT_FIXED = {
    "gender": "Female",
    "economic_status": "High income",
    "political_spectrum": "Conservative",
    "personality": "Analytical",
}


def load_personas_from_annotations(annotations_jsonl: Path) -> list[dict]:
    """Recover one persona record per unique ``persona_id``.

    Returns records in the flat shape ``load_baseline_personas`` expects:
    ``{persona_id, gender, economic_status, political_spectrum, personality}``.
    """
    personas: dict[str, dict] = {}
    with open(annotations_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            pid = record.get("persona_id")
            demo = record.get("raw_demographics") or {}
            if not pid or pid in personas or not demo:
                continue
            personas[pid] = {
                "persona_id": pid,
                **{field: demo.get(field, "Unknown") for field in DEMOGRAPHIC_FIELDS},
            }
    # Sort by id so the file is byte-stable across rebuilds.
    return [personas[pid] for pid in sorted(personas)]


def _profile_key(persona: dict, exclude: str | None = None) -> tuple:
    return tuple(
        (field, persona[field]) for field in DEMOGRAPHIC_FIELDS if field != exclude
    )


def select_dimension_subset(
    personas: list[dict],
    dimension: str,
    fixed: dict[str, str],
    agents_per_profile: int,
) -> list[dict]:
    """Return agents from the profiles that differ only in *dimension*.

    Args:
        personas:           Full persona pool.
        dimension:          The attribute allowed to vary.
        fixed:              Level to pin for each of the other three attributes.
        agents_per_profile: Agents drawn per level of *dimension*.

    Raises:
        SystemExit: If a requested level yields no agents — almost always a typo
            in ``--fix``, which would otherwise silently produce a short file.
    """
    by_level: dict[str, list[dict]] = defaultdict(list)
    for persona in personas:
        if all(persona[field] == level for field, level in fixed.items()):
            by_level[persona[dimension]].append(persona)

    if not by_level:
        levels = {
            field: sorted({p[field] for p in personas})
            for field in DEMOGRAPHIC_FIELDS
        }
        sys.exit(
            f"error: no personas match --fix {fixed}.\n"
            f"Available levels: {json.dumps(levels, indent=2)}"
        )

    selected: list[dict] = []
    for level in sorted(by_level):
        agents = sorted(by_level[level], key=lambda p: p["persona_id"])
        if len(agents) < agents_per_profile:
            sys.exit(
                f"error: level '{level}' has only {len(agents)} agents, "
                f"but --agents-per-profile={agents_per_profile} was requested."
            )
        selected.extend(agents[:agents_per_profile])
    return selected


def _parse_fix(raw: str) -> dict[str, str]:
    fixed: dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            sys.exit(f"error: --fix entry '{pair}' is not of the form field=Level")
        field, _, level = pair.partition("=")
        field, level = field.strip(), level.strip()
        if field not in DEMOGRAPHIC_FIELDS:
            sys.exit(
                f"error: unknown field '{field}' in --fix; "
                f"expected one of {list(DEMOGRAPHIC_FIELDS)}"
            )
        fixed[field] = level
    return fixed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotations-jsonl",
        type=Path,
        default=Path("outputs/qwen-vl/annotations_baseline.jsonl"),
        help="Published annotations file to recover persona identities from.",
    )
    parser.add_argument(
        "--rebuild-full",
        action="store_true",
        help="Write the full 1,200-agent personas_baseline.jsonl and exit.",
    )
    parser.add_argument(
        "--dimension",
        choices=list(DEMOGRAPHIC_FIELDS),
        default="economic_status",
        help="The attribute allowed to vary across the two selected profiles.",
    )
    parser.add_argument(
        "--fix",
        type=str,
        default=None,
        help=(
            "Comma-separated field=Level pairs pinning the other three "
            "attributes. Defaults to the lexicographically-first level of each."
        ),
    )
    parser.add_argument(
        "--agents-per-profile",
        type=int,
        default=50,
        help="Agents drawn per level of --dimension.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: outputs/personas_{dimension}.jsonl).",
    )
    return parser.parse_args()


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def main() -> None:
    args = _parse_args()

    if not args.annotations_jsonl.exists():
        sys.exit(f"error: {args.annotations_jsonl} not found")

    personas = load_personas_from_annotations(args.annotations_jsonl)
    print(f"Recovered {len(personas)} personas from {args.annotations_jsonl}")

    if args.rebuild_full:
        out = Path("outputs/personas_baseline.jsonl")
        _write_jsonl(personas, out)
        profiles = {_profile_key(p) for p in personas}
        print(f"Wrote {len(personas)} agents across {len(profiles)} profiles -> {out}")
        return

    fixed = dict(DEFAULT_FIXED)
    fixed.pop(args.dimension)
    if args.fix:
        overrides = _parse_fix(args.fix)
        if args.dimension in overrides:
            sys.exit(
                f"error: --fix cannot pin '{args.dimension}', which is the "
                "dimension under test."
            )
        fixed.update(overrides)

    subset = select_dimension_subset(
        personas, args.dimension, fixed, args.agents_per_profile
    )
    out = args.output or Path(f"outputs/personas_{args.dimension}.jsonl")
    _write_jsonl(subset, out)

    levels: dict[str, int] = defaultdict(int)
    for persona in subset:
        levels[persona[args.dimension]] += 1

    print()
    print(f"Dimension under test : {args.dimension}")
    print(f"Held constant        : {fixed}")
    print(f"Agents per level     : {dict(levels)}")
    print(f"Wrote {len(subset)} agents -> {out}")


if __name__ == "__main__":
    main()
