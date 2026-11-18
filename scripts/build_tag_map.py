"""Write the perception tag map to ``data/perception_tag_map.csv`` for review.

One row per distinct label found in the vocabulary, in the human ratings or in
any annotation corpus, with its lexical key, category, form option, the basis
of the assignment and how often each source uses it.  Rows are sorted by use, so
checking the first hundred or so covers almost all tag uses.

The map itself lives in ``src/perceptsent/tags.py``.  To correct a row, add the
label and the right category to ``data/perception_tag_overrides.csv`` (columns
``label,category``) and run this script again.

Usage
-----
uv run python scripts/build_tag_map.py
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent.corpus import discover_runs, run_files
from perceptsent.data import DATASET_JSON, ROOT
from perceptsent.tags import TAG_MAP_CSV, build_tag_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=TAG_MAP_CSV)
    args = parser.parse_args()

    usage: dict[str, Counter] = {"human": Counter(), "vocabulary": Counter()}
    with open(DATASET_JSON, encoding="utf-8") as fh:
        for task in json.load(fh)["tasks"]:
            for image in task["images"]:
                usage["human"].update(image.get("perceptions") or [])
    vocabulary = json.loads((ROOT / "data" / "unique_perceptions.json").read_text())["unique_perceptions"]
    usage["vocabulary"].update(vocabulary)

    for name, run_dir in discover_runs().items():
        counts = Counter()
        for path in run_files(run_dir).values():
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        counts.update(json.loads(line).get("predicted_perceptions") or [])
        usage[name] = counts

    # The vocabulary column marks membership; it must not affect the ordering.
    rows = build_tag_map({k: v for k, v in usage.items() if k != "vocabulary"})
    in_vocabulary = set(vocabulary)
    for row in rows:
        row["in_prompt_vocabulary"] = int(row["label"] in in_vocabulary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    sources = [k for k in usage if k != "vocabulary"]
    print(f"Wrote {len(rows)} labels -> {args.output}")
    print("Share of tag uses by basis of the category:")
    for source in sources:
        total = sum(usage[source].values()) or 1
        by_basis = Counter()
        on_form = 0
        for row in rows:
            by_basis[row["basis"]] += row[f"uses_{source}"]
            on_form += row[f"uses_{source}"] if row["form"] else 0
        shares = ", ".join(f"{basis} {100 * n / total:.1f}%" for basis, n in sorted(by_basis.items()))
        print(f"  {source:28s} {shares}  | on a form option: {100 * on_form / total:.1f}%")


if __name__ == "__main__":
    main()
