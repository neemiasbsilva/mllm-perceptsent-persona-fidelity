"""Derive the BR task list from the raw Brazilian PerceptSent file.

Writes ``data/private/br_assignment_hashes.json``: the MD5 hashes of the task
IDs answered by BR annotators.  With that file the group analyses run on any
machine, without the raw Brazilian data.  The folder is git-ignored.

The script fails if the split does not reproduce the known counts (992 BR and
1,508 non-BR tasks, 3,270 images rated by both groups, 2,180 with two ratings
from each).

Usage
-----
uv run python scripts/build_group_labels.py
uv run python scripts/build_group_labels.py --br-json /path/to/brasileiros_isolados.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent.data import load_ratings
from perceptsent.groups import (
    DEFAULT_BR_JSON,
    DEFAULT_HASHES_JSON,
    add_groups,
    br_hashes_from_raw,
    check_expected,
    image_group_counts,
    save_br_hashes,
    summarise,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--br-json", type=Path, default=DEFAULT_BR_JSON,
                        help="Raw Brazilian PerceptSent file.")
    parser.add_argument("--dataset-json", type=Path, default=None,
                        help="Public PerceptSent file (default: data/perceptsent-raw/dataset.json).")
    parser.add_argument("--output", type=Path, default=DEFAULT_HASHES_JSON,
                        help="Where to write the derived list.")
    args = parser.parse_args()

    if not args.br_json.exists():
        sys.exit(f"error: {args.br_json} not found")

    hashes = br_hashes_from_raw(args.br_json)
    ratings = add_groups(load_ratings(args.dataset_json), hashes)
    summary = summarise(ratings)
    check_expected(summary)

    counts = image_group_counts(ratings)
    pairs = (
        counts.value_counts().sort_index().rename("images").reset_index()
        .to_dict(orient="records")
    )
    target = save_br_hashes(hashes, args.output)

    print(json.dumps(summary, indent=2))
    print("Ratings per image (BR, non-BR) -> number of images:")
    for row in pairs:
        print(f"  ({row['BR']}, {row['non-BR']}): {row['images']}")
    print(f"Wrote {len(hashes)} hashed task IDs -> {target}")


if __name__ == "__main__":
    main()
