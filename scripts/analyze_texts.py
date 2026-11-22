import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent import texts
from perceptsent.corpus import PULL_HINT, discover_runs, model_order, run_settings
from perceptsent.data import ROOT
from perceptsent.fidelity import common_images, nationality_conditions, persona_groups
from perceptsent.groups import BR, NON_BR
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED

OUT_DIR = ROOT / "outputs" / "analysis" / "texts"
PERSONA_FILE = ROOT / "data" / "personas" / "nationality.jsonl"
ENCODERS = (texts.ENCODER, texts.MULTILINGUAL_ENCODER)
SUMMARY_KEYS = ("model", "names", "n_images", "encoders")


def slug(name: str) -> str:
    return name.replace("/", "__").replace(" ", "_")


def analyse_run(
    run_dir: Path, personas: dict, encoders: dict, cache_dir: Path | None,
    n_boot: int, seed: int,
):
    conditions = nationality_conditions(run_dir, personas)
    if conditions is None:
        return None
    frames, names = conditions
    frames = common_images(frames)
    images = pd.Index(sorted(set(next(iter(frames.values()))["image_id"])))
    aligned = {name: texts.by_image(frame, images) for name, frame in frames.items()}
    similarity, contrasts = [], []
    for position, (encoder_name, encoder) in enumerate(encoders.items()):
        embeddings = {}
        for name, frame in aligned.items():
            for field in texts.FIELDS:
                cache = None if cache_dir is None else (
                    cache_dir / Path(run_dir).name / slug(encoder_name)
                    / f"{slug(name)}_{field}.npy")
                embeddings[name, field] = texts.embed(
                    frame[field].fillna("").astype(str).tolist(), encoder, encoder_name, cache)
        pairs = texts.pair_similarity(aligned, embeddings)
        table = texts.similarity_table(pairs, n_boot, seed)
        between = texts.pair_contrasts(pairs, (names[BR], names[NON_BR]), n_boot, seed)
        if position:
            table = table[table["modality"].isin(texts.FIELDS)]
            between = between[between["modality"].isin(texts.FIELDS)]
        similarity.append(table.assign(encoder=encoder_name))
        contrasts.append(pd.concat([
            texts.modality_contrasts(pairs, n_boot, seed).assign(modality="justification"),
            between.assign(first=names[BR], second=names[NON_BR]),
        ], ignore_index=True).assign(encoder=encoder_name))
    settings = run_settings(run_dir) or {}
    return {
        "model": settings.get("model") or Path(run_dir).name,
        "names": names,
        "n_images": int(len(images)),
        "encoders": list(encoders),
        "similarity": pd.concat(similarity, ignore_index=True),
        "contrasts": pd.concat(contrasts, ignore_index=True),
        "language": texts.language_table(frames),
    }


def _role(condition: str, names: dict) -> str:
    if condition == names[BR]:
        return "BR persona"
    if condition == names[NON_BR]:
        return "counterpart"
    return condition


def _pair(row, names: dict) -> str:
    return f"{_role(row['first'], names)} and {_role(row['second'], names)}"


def _interval(row, value: str, signed: bool = False) -> str:
    if pd.isna(row[value]):
        return "n/a"
    form = "{:+.3f}" if signed else "{:.3f}"
    return f"{form.format(row[value])} [{form.format(row['lo'])}, {form.format(row['hi'])}]"


def _similarity_cells(table: pd.DataFrame, first: str, second: str, subset: str,
                      encoder: str) -> list[str]:
    cells = []
    for modality in texts.MODALITIES:
        rows = table[(table["first"] == first) & (table["second"] == second)
                     & (table["subset"] == subset) & (table["modality"] == modality)]
        rows = rows[rows["encoder"] == encoder] if modality in texts.FIELDS else rows
        cells.append(_interval(rows.iloc[0], "similarity") if len(rows) else "n/a")
    return cells


def _language_lines(result: dict, model: str | None = None) -> list[str]:
    lines = []
    for _, row in result["language"].iterrows():
        prefix = f"| {model} " if model else ""
        lines.append(
            f"{prefix}| {_role(row['condition'], result['names'])} | {row['field']} | "
            f"{row['portuguese']:.1%} | {row['names_a_nation']:.1%} | {row['words']:.1f} | "
            f"{row['n_annotations']:,} |"
        )
    return lines


def _similarity_lines(result: dict, model: str | None = None) -> list[str]:
    table, names = result["similarity"], result["names"]
    lines = []
    pairs = table[["first", "second"]].drop_duplicates().itertuples(index=False)
    for first, second in pairs:
        for subset in (texts.EVERY_IMAGE, texts.BOTH_ENGLISH):
            for encoder in result["encoders"]:
                if encoder != result["encoders"][0] and subset != texts.EVERY_IMAGE:
                    continue
                cells = _similarity_cells(table, first, second, subset, encoder)
                if encoder != result["encoders"][0]:
                    cells[:len(texts.MODALITIES) - len(texts.FIELDS)] = [""] * (
                        len(texts.MODALITIES) - len(texts.FIELDS))
                rows = table[(table["first"] == first) & (table["second"] == second)
                             & (table["subset"] == subset)]
                prefix = f"| {model} " if model else ""
                lines.append(
                    f"{prefix}| {_role(first, names)} and {_role(second, names)} | {subset} | "
                    f"`{encoder.rsplit('/', 1)[-1]}` | " + " | ".join(cells)
                    + f" | {int(rows['n_images'].max()):,} |"
                )
    return lines


def _contrast_lines(result: dict, model: str | None = None) -> list[str]:
    lines = []
    for _, row in result["contrasts"].iterrows():
        prefix = f"| {model} " if model else ""
        lines.append(
            f"{prefix}| {row['contrast']} | {row['modality']} | {_pair(row, result['names'])} | "
            f"{row['subset']} | `{row['encoder'].rsplit('/', 1)[-1]}` | "
            f"{_interval(row, 'difference', signed=True)} |"
        )
    return lines


SIMILARITY_HEAD = (
    "Pair | Images | Encoder | Label | Tags | Form options | Caption | Justification | n |"
)
INTRODUCTION = (
    "Generated by `scripts/analyze_texts.py`. Two conditions are compared on the same image: "
    "whether they give the same label, the Jaccard overlap of the tags they pick and of the "
    "form options those tags map to, and the cosine between the sentence embeddings of their "
    "captions and of their justifications. Pairs in which a condition picked no tag are left "
    "out of the overlap. Brackets are 95% bootstrap intervals over images. `both in English` "
    "keeps the images on which both justifications are in English."
)


def _report(name: str, result: dict) -> str:
    lines = [
        f"# Captions and justifications: {name}",
        "",
        INTRODUCTION + f" Every condition is read on the same {result['n_images']:,} images.",
        "",
        "## Language",
        "",
        "| Condition | Text | In Portuguese | Names a nation | Words | Annotations |",
        "|---|---|---|---|---|---|",
        *_language_lines(result),
        "",
        "## Similarity between conditions",
        "",
        "| " + SIMILARITY_HEAD,
        "|---|---|---|---|---|---|---|---|---|",
        *_similarity_lines(result),
        "",
        "## Contrasts",
        "",
        "Paired within image.",
        "",
        "| Contrast | Of | Pair | Images | Encoder | Difference |",
        "|---|---|---|---|---|---|",
        *_contrast_lines(result),
        "",
    ]
    return "\n".join(lines)


def _combined_report(results: dict[str, dict]) -> str:
    lines = [
        "# Captions and justifications of the nationality personas, every model",
        "",
        INTRODUCTION,
        "",
        "## Language",
        "",
        "| Model | Condition | Text | In Portuguese | Names a nation | Words | Annotations |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        lines += _language_lines(result, result["model"])
    lines += [
        "",
        "## Similarity between conditions",
        "",
        "| Model | " + SIMILARITY_HEAD,
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        lines += _similarity_lines(result, result["model"])
    lines += [
        "",
        "## Contrasts",
        "",
        "Paired within image.",
        "",
        "| Model | Contrast | Of | Pair | Images | Encoder | Difference |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        lines += _contrast_lines(result, result["model"])
    lines.append("")
    return "\n".join(lines)


def write_run(target: Path, name: str, result: dict) -> str:
    target.mkdir(parents=True, exist_ok=True)
    result["similarity"].to_csv(target / "similarity.csv", index=False)
    result["contrasts"].to_csv(target / "contrasts.csv", index=False)
    result["language"].to_csv(target / "language.csv", index=False)
    report = _report(name, result)
    (target / "report.md").write_text(report, encoding="utf-8")
    summary = {key: result[key] for key in SUMMARY_KEYS}
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Similarity of the captions, justifications and tags of the nationality "
                    "personas, and the language they answer in."
    )
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--personas", type=Path, default=PERSONA_FILE)
    parser.add_argument("--encoder", action="append", default=[])
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    runs = discover_runs()
    for item in args.run:
        name, _, path = item.partition("=")
        runs[name] = Path(path)
    personas = persona_groups(args.personas)
    encoders = {name: texts.sentence_encoder(name) for name in (args.encoder or ENCODERS)}
    results = {}
    for name, run_dir in runs.items():
        result = analyse_run(run_dir, personas, encoders, args.out_dir / "cache",
                             args.n_boot, args.seed)
        if result is not None:
            results[name] = result
    results = dict(sorted(results.items(), key=lambda item: model_order(item[1]["model"])))

    for name, result in results.items():
        print(write_run(args.out_dir / name, name, result))
        print(f"Wrote {args.out_dir / name}\n")

    if not results:
        print("No run with nationality annotations found. Pull the runs from the Hub, or run "
              f"the fidelity stage first:\n  {PULL_HINT}\n"
              "  MODEL=<hf repo id> STAGES=fidelity bash run-extension.sh")
        return
    combined = _combined_report(results)
    (args.out_dir / "report.md").write_text(combined, encoding="utf-8")
    print(combined)
    print(f"Wrote {args.out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
