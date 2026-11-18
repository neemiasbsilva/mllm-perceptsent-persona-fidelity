import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_CSV = ROOT / "data" / "baseline_distribution.csv"
OUT_DIR = ROOT / "data" / "personas"
FIELDS = ("gender", "economic_status", "political_spectrum", "personality")


def load_profiles(dist_csv: Path) -> list[dict]:
    profiles: dict[str, dict] = {}
    with open(dist_csv, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            profile_id = row["profile_id"]
            record = {field: row[field] for field in FIELDS}
            if profile_id in profiles and profiles[profile_id] != record:
                sys.exit(f"error: profile {profile_id} has inconsistent attributes")
            profiles[profile_id] = record
    ordered = sorted(profiles.items(), key=lambda item: tuple(item[1][f] for f in FIELDS))
    return [
        {"persona_id": profile_id, "profile_id": profile_id, **record}
        for profile_id, record in ordered
    ]


def nationality_personas(counterpart: str) -> list[dict]:
    return [
        {"persona_id": "nat-br", "nationality": "Brazilian", "group": "BR"},
        {"persona_id": "nat-cp", "nationality": counterpart, "group": "non-BR"},
    ]


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the persona files of the runs to data/personas/."
    )
    parser.add_argument("--dist-csv", type=Path, default=DIST_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--counterpart", type=str, default="American",
                        help="Nationality of the persona compared with non-BR annotators.")
    args = parser.parse_args()

    profiles = load_profiles(args.dist_csv)
    prefixes = {p["persona_id"][:8] for p in profiles}
    if len(prefixes) != len(profiles):
        sys.exit("error: two profile IDs share their first 8 characters")

    _write_jsonl(profiles, args.out_dir / "profiles_24.jsonl")
    nationalities = nationality_personas(args.counterpart)
    _write_jsonl(nationalities, args.out_dir / "nationality.jsonl")

    print(f"Wrote {len(profiles)} profiles -> {args.out_dir / 'profiles_24.jsonl'}")
    levels = {field: sorted({p[field] for p in profiles}) for field in FIELDS}
    print(f"  levels: {levels}")
    print(f"Wrote {len(nationalities)} nationality personas -> {args.out_dir / 'nationality.jsonl'}")
    for persona in nationalities:
        print(f"  {persona['persona_id']}: {persona['nationality']} (compared with {persona['group']} annotators)")


if __name__ == "__main__":
    main()
