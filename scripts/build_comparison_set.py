"""Assemble matched, directly comparable annotation corpora across models.

The gemma runs cover 100 personas x 50 images = 5,000 annotations, while the
published Qwen corpus covers 1,200 personas x 50 images = 59,708.  Those two
numbers must never be compared against each other: they describe different
persona populations, so any difference between them confounds the model with
the sampling frame.

The comparison is valid instead because the gemma persona subset was *drawn
from* the published corpus — the same ``persona_id`` values, the same 50
``image_id`` values.  Filtering the published corpus down to those identifiers
yields a matched control in which the model is the only thing that varies.

Two operations:

``--filter``
    Restrict a corpus to the personas listed in a subset file, producing the
    matched control.

``--report``
    Intersect several corpora on ``(persona_id, image_id)`` and report how many
    observations can actually be paired, so a silently short arm is caught
    before it reaches the analysis notebooks.

Usage
-----
uv run python scripts/build_comparison_set.py --filter \\
    --from outputs/qwen-vl/annotations_baseline.jsonl \\
    --personas outputs/personas_economic_status.jsonl \\
    --out outputs/qwen3vl_8b_t01_matched/annotations_baseline.jsonl

uv run python scripts/build_comparison_set.py --report \\
    outputs/gemma-4-E4B-it_t01/annotations_baseline.jsonl \\
    outputs/qwen3vl_8b_t01_matched/annotations_baseline.jsonl
"""

import argparse
import json
import sys
from pathlib import Path


def _load_persona_ids(personas_jsonl: Path) -> set[str]:
    ids: set[str] = set()
    with open(personas_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["persona_id"])
    return ids


def _load_keys(annotations_jsonl: Path) -> set[tuple[str, str]]:
    """Return the set of (persona_id, image_id) pairs present in a corpus."""
    keys: set[tuple[str, str]] = set()
    with open(annotations_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                keys.add((r["persona_id"], r["image_id"]))
    return keys


def filter_corpus(source: Path, personas: Path, out: Path) -> None:
    wanted = _load_persona_ids(personas)
    out.parent.mkdir(parents=True, exist_ok=True)

    kept = total = 0
    images: set[str] = set()
    with open(source, encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            total += 1
            record = json.loads(line)
            if record["persona_id"] in wanted:
                dst.write(line + "\n")
                kept += 1
                images.add(record["image_id"])

    expected = len(wanted) * len(images)
    print(f"  source   : {source}  ({total} records)")
    print(f"  personas : {len(wanted)} from {personas}")
    print(f"  kept     : {kept} records over {len(images)} images")
    if kept < expected:
        # The published corpus has 292 annotations that exhausted their retries;
        # a handful of them fall inside any given subset.
        print(f"  note     : {expected - kept} of {expected} pairs absent "
              f"(annotation failures in the source corpus)")
    print(f"  -> {out}")


def report_alignment(paths: list[Path]) -> int:
    present = [(p, _load_keys(p)) for p in paths if p.exists()]
    missing = [p for p in paths if not p.exists()]

    for p in missing:
        print(f"  MISSING  {p}")
    if not present:
        print("  nothing to compare")
        return 1

    common = set.intersection(*(keys for _, keys in present))
    print(f"  {'corpus':<62} {'pairs':>7} {'paired':>7}")
    for p, keys in present:
        print(f"  {str(p):<62} {len(keys):>7} {len(keys & common):>7}")
    print(f"  {'-> comparable on':<62} {len(common):>7} paired (persona, image) observations")

    if len(common) == 0:
        print("  ERROR: no overlap — these corpora cannot be compared pairwise.")
        return 1
    for p, keys in present:
        if len(common) < 0.5 * len(keys):
            print(f"  WARNING: {p} loses >50% of its records to the intersection; "
                  f"check that the arms used the same persona subset.")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--filter", action="store_true",
                      help="Restrict a corpus to a persona subset.")
    mode.add_argument("--report", nargs="+", type=Path, metavar="JSONL",
                      help="Intersect corpora and report paired coverage.")

    parser.add_argument("--from", dest="source", type=Path,
                        help="Source corpus for --filter.")
    parser.add_argument("--personas", type=Path,
                        help="Persona subset JSONL for --filter.")
    parser.add_argument("--out", type=Path, help="Output path for --filter.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.report:
        sys.exit(report_alignment(args.report))

    for name in ("source", "personas", "out"):
        if getattr(args, name) is None:
            sys.exit(f"error: --filter requires --{'from' if name == 'source' else name}")
    if not args.source.exists():
        sys.exit(f"error: {args.source} not found")
    if not args.personas.exists():
        sys.exit(f"error: {args.personas} not found")

    filter_corpus(args.source, args.personas, args.out)


if __name__ == "__main__":
    main()
