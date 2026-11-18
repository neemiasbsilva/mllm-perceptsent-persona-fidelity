import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent.corpus import PULL_HINT
from perceptsent.data import repo_path
from perceptsent.groups import load_grouped_ratings
from perceptsent.image_sets import (
    DEFAULT_SEED,
    IMAGE_SETS_DIR,
    PROFILE_SIZES,
    WORKSHOP_CORPUS,
    build_image_sets,
    describe_set,
    workshop_image_ids,
    write_image_sets,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the image-ID lists of the runs to data/image_sets/."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=list(PROFILE_SIZES),
                        help="Sizes of the nested profile sets.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workshop-corpus", type=Path, default=WORKSHOP_CORPUS,
                        help="Annotations file that defines the 50 workshop images.")
    parser.add_argument("--out-dir", type=Path, default=IMAGE_SETS_DIR)
    args = parser.parse_args()
    if not args.workshop_corpus.exists():
        raise SystemExit(f"{args.workshop_corpus} not found; it lives in the Hugging Face "
                         f"dataset: {PULL_HINT} outputs/qwen-vl")

    ratings = load_grouped_ratings()
    workshop = workshop_image_ids(args.workshop_corpus)
    sets = build_image_sets(ratings, workshop, tuple(args.sizes), args.seed)
    target = write_image_sets(sets, args.out_dir)

    manifest = {
        "seed": args.seed,
        "workshop_corpus": repo_path(args.workshop_corpus),
        "stratification": "scene (majority of raters) x band of the mean human rating "
                          "(negative <= -0.6, positive >= +0.6, middle otherwise)",
        "sets": {name: describe_set(ids, ratings) for name, ids in sets.items()},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(sets)} lists -> {target}")
    for name, info in manifest["sets"].items():
        print(f"  {name:22s} n={info['n']:5d}  both groups={info['rated_by_both_groups']:5d}"
              f"  two from each={info['two_ratings_from_each_group']:5d}")
    for name in sorted(k for k in manifest["sets"] if k.startswith("profiles_0") or k.startswith("profiles_1")):
        print(f"  strata of {name}: {manifest['sets'][name]['strata']}")


if __name__ == "__main__":
    main()
