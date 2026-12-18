import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent.corpus import (
    PULL_HINT,
    discover_runs,
    model_order,
    run_settings,
    run_timing,
)
from perceptsent.data import N_LABELS, ROOT
from perceptsent.fidelity import (
    NO_PERSONA,
    PER_IMAGE,
    POOLED,
    RATER,
    closeness_table,
    common_images,
    difference_in_differences,
    human_distributions,
    label_check,
    label_closeness,
    label_mix,
    label_similarity,
    model_distributions,
    nationality_conditions,
    perception_closeness,
    perception_difference,
    persona_groups,
    pooled_contrasts,
    rater_closeness,
    rater_contrasts,
    rater_table,
    sentiment_difference,
    tag_closeness,
    tag_share_table,
    tag_similarity,
)
from perceptsent.groups import BR, GROUPS, NON_BR, load_grouped_ratings
from perceptsent.human_groups import shared_ratings
from perceptsent.perceptions import indicator_matrix
from perceptsent.population import BOTH, MATCHED, OTHER_GROUP, SWAPPED, population_fidelity
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED
from perceptsent.tags import FORM_OPTIONS

OUT_DIR = ROOT / "outputs" / "analysis" / "fidelity"
PERSONAS = ROOT / "data" / "personas" / "nationality.jsonl"
LEVEL = "form_rollup"
CHECK_MARGIN = 0.02
MEASURES = ("sentiment", "perceptions")
SCORED = "scored"
GENERATED = "generated"
POPULATION_NAMES = {
    MATCHED: "the two personas", SWAPPED: "the two personas, swapped",
    NO_PERSONA: "no persona", OTHER_GROUP: "the other group",
}
SUMMARY_KEYS = (
    "model", "precision", "revision", "names", "n_annotations", "n_images", "timing",
    "label_check", "sentiment_difference", "sentiment_difference_generated",
    "difference_in_differences", "perception_difference", "population_images",
)


def run_identity(run_dir: Path) -> dict:
    settings = run_settings(run_dir) or {}
    return {
        "model": settings.get("model") or Path(run_dir).name,
        "precision": settings.get("precision"),
        "revision": settings.get("revision"),
    }


def analyse_run(run_dir: Path, ratings: pd.DataFrame, personas: dict, n_boot: int, seed: int):
    conditions = nationality_conditions(run_dir, personas)
    if conditions is None:
        return None
    frames, names = conditions
    n_annotations = {name: int(len(frame)) for name, frame in frames.items()}
    timing = run_timing(pd.concat(list(frames.values())))
    frames = common_images(frames)

    distributions = {name: model_distributions(frame) for name, frame in frames.items()}
    generated = {
        name: model_distributions(frame, generated=True) for name, frame in frames.items()
    }
    sentiment_close = closeness_table(distributions, ratings, n_boot, seed)
    sentiment_close["closeness_generated"] = closeness_table(
        generated, ratings, n_boot, seed
    )["closeness"].to_numpy()
    sentiment_diff = sentiment_difference(
        distributions[names[BR]], distributions[names[NON_BR]], ratings, n_boot, seed
    )
    generated_diff = sentiment_difference(
        generated[names[BR]], generated[names[NON_BR]], ratings, n_boot, seed
    )
    perception_close = perception_closeness(frames, ratings, LEVEL, n_boot, seed)
    perception_diff = perception_difference(
        frames[names[BR]], frames[names[NON_BR]], ratings, LEVEL, n_boot, seed
    )
    gaps = perception_diff.pop("tags", pd.DataFrame())

    space = list(FORM_OPTIONS)
    tag_tables = {name: tag_share_table(frame, LEVEL, space) for name, frame in frames.items()}
    label_humans = {group: human_distributions(ratings, group) for group in GROUPS}
    tag_humans = {
        group: tag_share_table(ratings[ratings["group"] == group], LEVEL, space)
        for group in GROUPS
    }
    onehot = np.eye(N_LABELS)[ratings["score"].to_numpy() + 2]
    ticks = indicator_matrix(ratings["perceptions"], LEVEL, space)
    label_raters = rater_table(distributions, ratings, onehot, label_similarity)
    generated_raters = rater_table(generated, ratings, onehot, label_similarity)
    tag_raters = rater_table(tag_tables, ratings, ticks, tag_similarity)
    population = {
        SCORED: population_fidelity(ratings, distributions, names, n_boot, seed),
        GENERATED: population_fidelity(ratings, generated, names, n_boot, seed),
    }
    sentiment_per_image = rater_closeness(label_raters, n_boot, seed).assign(measure="sentiment")
    sentiment_per_image["similarity_generated"] = rater_closeness(
        generated_raters, n_boot, seed
    )["similarity"].to_numpy()
    per_image = pd.concat([
        sentiment_per_image,
        rater_closeness(tag_raters, n_boot, seed).assign(measure="perceptions"),
    ], ignore_index=True)
    contrasts = pd.concat([
        pooled_contrasts(distributions, label_humans, names, label_closeness, n_boot, seed)
        .assign(measure="sentiment", level=POOLED),
        pooled_contrasts(tag_tables, tag_humans, names, tag_closeness, n_boot, seed)
        .assign(measure="perceptions", level=POOLED),
        rater_contrasts(label_raters, names, n_boot, seed)
        .assign(measure="sentiment", level=PER_IMAGE),
        rater_contrasts(tag_raters, names, n_boot, seed)
        .assign(measure="perceptions", level=PER_IMAGE),
    ], ignore_index=True)

    return {
        **run_identity(run_dir),
        "names": names,
        "n_annotations": n_annotations,
        "n_images": int(next(iter(frames.values()))["image_id"].nunique()),
        "timing": timing,
        "label_check": {name: label_check(frame) for name, frame in frames.items()},
        "label_mix": pd.concat([
            label_mix(distributions, ratings).assign(source="scored"),
            label_mix(generated, ratings).assign(source="generated"),
        ], ignore_index=True),
        "sentiment_closeness": sentiment_close,
        "sentiment_difference": sentiment_diff,
        "sentiment_difference_generated": {
            key: generated_diff[key] for key in ("model_gap", "model_ci", "outcome")
            if key in generated_diff
        },
        "difference_in_differences": {
            SCORED: difference_in_differences(
                distributions[names[BR]], distributions[names[NON_BR]], label_humans, n_boot, seed
            ),
            GENERATED: difference_in_differences(
                generated[names[BR]], generated[names[NON_BR]], label_humans, n_boot, seed
            ),
        },
        "perception_closeness": perception_close,
        "perception_difference": perception_diff,
        "perception_gaps": gaps,
        "closeness_per_image": per_image,
        "closeness_contrasts": contrasts,
        "population_images": next(iter(population.values()))["n_images"],
        **{
            f"population_{part}": pd.concat(
                [result[part].assign(source=source) for source, result in population.items()
                 if len(result[part])],
                ignore_index=True,
            )
            for part in ("scores", "contrasts", "cells")
        },
    }


def _interval(row, value: str, signed: bool = False) -> str:
    form = "{:+.3f}" if signed else "{:.3f}"
    return f"{form.format(row[value])} [{form.format(row['lo'])}, {form.format(row['hi'])}]"


def _measure(row, measure: str) -> str:
    if pd.isna(row[measure]):
        return "n/a"
    return f"{row[measure]:.3f} [{row[f'{measure}_lo']:.3f}, {row[f'{measure}_hi']:.3f}]"


def _number(value, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def _population_rows(scores: pd.DataFrame, source: str, scope: str) -> pd.DataFrame:
    return scores[(scores["source"] == source) & (scores["scope"] == scope)]


def _sources(scores: pd.DataFrame) -> list[str]:
    return [source for source in (SCORED, GENERATED) if source in set(scores["source"])]


SOURCE_NAMES = {SCORED: "label probabilities", GENERATED: "generated labels"}
DIFFERENCE_NOTE = (
    "`pooled` takes the closeness of the label distributions over all images; `per_image` "
    "compares, within each image, the labels of the model with the ratings of each group, "
    "and averages over images. A positive difference means that the first persona gains more "
    "for BR annotators than for non-BR annotators. The last column is the share of resamples in "
    "which the pooled difference is exactly zero, as it is whenever both personas lie on the "
    "same side of both groups at every point of the scale."
)


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def _difference_rows(result: dict) -> list[list[str]]:
    rows = []
    for source, by_level in result["difference_in_differences"].items():
        if not by_level.get("n_images"):
            continue
        for level in (POOLED, PER_IMAGE):
            entry = by_level[level]
            at_zero = entry.get("resamples_at_zero")
            rows.append([
                SOURCE_NAMES[source], level, _signed(entry["for_br"]),
                _signed(entry["for_non_br"]),
                f"{_signed(entry['difference'])} [{_signed(entry['ci'][0])}, "
                f"{_signed(entry['ci'][1])}]",
                "" if at_zero is None else f"{at_zero:.1%}",
            ])
    return rows


def _eligible_images(per_image: pd.DataFrame, group: str) -> int:
    rows = per_image[(per_image["measure"] == "sentiment") & (per_image["group"] == group)]
    return int(rows["n_images"].iloc[0]) if len(rows) else 0


def _generated_cells(per_image: pd.DataFrame, condition: str) -> list[str]:
    cells = []
    for group in (BR, NON_BR):
        rows = per_image[
            (per_image["measure"] == "sentiment") & (per_image["condition"] == condition)
            & (per_image["group"] == group)
        ]
        cells.append(_number(rows.iloc[0]["similarity_generated"]) if len(rows) else "n/a")
    return cells


def _population_section(result: dict) -> list[str]:
    scores, contrasts = result["population_scores"], result["population_contrasts"]
    if scores.empty:
        return []
    lines = [
        "",
        "## Population fidelity",
        "",
        "Cells: each annotator group on the images to which one annotator of the other group "
        f"gave each of the five labels, ten cells on the {result['population_images']:,} images "
        "with at least two ratings from each group. The survey distribution of a cell is the "
        "labels the group gave those images, and a population stands in for it with its own "
        "labels on the same images: the persona named after the group, the other persona, no "
        "persona, or the other annotators of the group whose label defines the cell (`the "
        "other group`). Accuracy is one minus the mean nEMD between a cell and its stand-in, "
        "adaptability min(A, 1/A) with A the ratio of the median nEMD between cells, "
        "structure the smaller of the rank correlation of those distances and of the cell "
        "means, and PFS their geometric mean.",
        "",
        "| Labels from | Population | Accuracy | A | Adaptability | Structure | PFS | Centre | "
        "Binds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for source in _sources(scores):
        for _, row in _population_rows(scores, source, BOTH).iterrows():
            lines.append(
                f"| {SOURCE_NAMES[source]} | "
                f"{POPULATION_NAMES.get(row['population'], row['population'])} | "
                f"{_measure(row, 'accuracy')} | {_number(row['ratio'], 2)} | "
                f"{_measure(row, 'adaptability')} | {_measure(row, 'structure')} | "
                f"{_measure(row, 'pfs')} | {_number(row['centre'])} | {row['binding'] or 'n/a'} |"
            )
    lines += [
        "",
        "Each group on its own, five cells:",
        "",
        "| Labels from | Annotators | Stand-in | Accuracy | A | Adaptability | Structure | PFS |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for source in _sources(scores):
        for group in (BR, NON_BR):
            for _, row in _population_rows(scores, source, group).iterrows():
                stand_in = POPULATION_NAMES.get(row["population"], row["population"])
                lines.append(
                    f"| {SOURCE_NAMES[source]} | {group} | {stand_in} | "
                    f"{_measure(row, 'accuracy')} | {_number(row['ratio'], 2)} | "
                    f"{_measure(row, 'adaptability')} | {_measure(row, 'structure')} | "
                    f"{_measure(row, 'pfs')} |"
                )
    pfs = contrasts[contrasts["measure"] == "pfs"] if len(contrasts) else contrasts
    if len(pfs):
        lines += [
            "",
            "Difference in PFS, resampling the same images for both sides:",
            "",
            "| Labels from | Cells | Population | Minus | Difference |",
            "|---|---|---|---|---|",
        ]
        for source in _sources(scores):
            for _, row in pfs[pfs["source"] == source].iterrows():
                lines.append(
                    f"| {SOURCE_NAMES[source]} | {row['scope']} | "
                    f"{POPULATION_NAMES.get(row['population'], row['population'])} | "
                    f"{POPULATION_NAMES.get(row['against'], row['against'])} | "
                    f"{_interval(row, 'difference', signed=True)} |"
                )
    return lines


def _closeness_cells(table: pd.DataFrame, condition: str, value: str) -> list[str]:
    cells = []
    for group in (BR, NON_BR):
        rows = table[(table["condition"] == condition) & (table["group"] == group)]
        cells.append(_interval(rows.iloc[0], value) if len(rows) else "n/a")
    return cells


def _tag_sentence(counts: dict, basis: str) -> str:
    outcomes = ", ".join(f"{n} {name}" for name, n in counts["outcomes"].items())
    return (
        f"- **Tags the groups use at different rates {basis}:** {counts['n_tags']}. The personas "
        f"move {counts['same_direction']} of them in the direction the groups differ, "
        f"{counts['same_direction_and_differs']} with a gap of their own that holds after a "
        f"Benjamini-Hochberg correction, and {counts['opposite_and_differs']} the other way. "
        f"By interval: {outcomes}."
    )


def _report(name: str, result: dict) -> str:
    names = result["names"]
    diff = result["sentiment_difference"]
    pdiff = result["perception_difference"]
    lines = [
        f"# Persona fidelity: {name}",
        "",
        "Generated by `scripts/analyze_fidelity.py`. Intervals are 95% bootstrap intervals "
        f"over images. Every condition is read on the same {result['n_images']:,} images.",
        "",
        "## Closeness on sentiment",
        "",
        "One minus the normalised earth mover's distance between label distributions "
        "(1 is identical). A faithful persona is closer to its own group than the other "
        "persona is, and closer than the model with no persona.",
        "",
        "| Condition | BR annotators | Non-BR annotators |",
        "|---|---|---|",
    ]
    table = result["sentiment_closeness"]
    for condition in table["condition"].unique():
        cells = _closeness_cells(table, condition, "closeness")
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    if diff.get("n_images"):
        generated = result["sentiment_difference_generated"]
        lines += [
            "",
            "## Difference on sentiment",
            "",
            f"- **Gap between the personas** ({names[BR]} minus {names[NON_BR]}): "
            f"{diff['model_gap']:+.3f} [{diff['model_ci'][0]:+.3f}, {diff['model_ci'][1]:+.3f}] "
            "scale points.",
            f"- **Gap between the groups** (BR minus non-BR): {diff['human_gap']:+.3f} "
            f"[{diff['human_ci'][0]:+.3f}, {diff['human_ci'][1]:+.3f}] resampling images, "
            f"[{diff['human_ci_annotators'][0]:+.3f}, {diff['human_ci_annotators'][1]:+.3f}] "
            "resampling annotators.",
            f"- **Outcome:** {diff['outcome']} against the interval over images, "
            f"{diff['outcome_over_annotators']} against the interval over annotators, on "
            f"{diff['n_images']:,} images.",
            f"- **Persona gap minus group gap, within image:** {diff['gap_difference']:+.3f} "
            f"[{diff['gap_difference_ci'][0]:+.3f}, {diff['gap_difference_ci'][1]:+.3f}].",
            f"- **From the generated labels** in place of the label probabilities: "
            f"{generated['model_gap']:+.3f} [{generated['model_ci'][0]:+.3f}, "
            f"{generated['model_ci'][1]:+.3f}], {generated['outcome']}.",
            f"- **As distributions:** nEMD {diff['nemd_between_personas']:.3f} between the personas "
            f"and {diff['nemd_between_groups']:.3f} between the groups; ratio {diff['ratio']:.2f}, "
            f"adaptability {diff['adaptability']:.2f}. The ratio is unstable when the groups "
            "barely differ, so read the gap in scale points first.",
        ]
    lines += [
        "",
        "## Closeness on perceptions",
        "",
        "Jaccard overlap of the tick rates of the 37 form options, the sum of the smaller "
        "rates over the sum of the larger (tag map level "
        f"`{LEVEL}`, a draft).",
        "",
        "| Condition | BR annotators | Non-BR annotators |",
        "|---|---|---|",
    ]
    ptable = result["perception_closeness"]
    for condition in ptable["condition"].unique():
        cells = _closeness_cells(ptable, condition, "similarity")
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    if pdiff.get("n_images"):
        gaps = result["perception_gaps"]
        lines += [
            "",
            "## Difference on perceptions",
            "",
            f"- **Direction:** correlation {pdiff['direction']:+.2f} "
            f"[{pdiff['direction_ci'][0]:+.2f}, {pdiff['direction_ci'][1]:+.2f}] between the "
            "personas' gaps and the groups' gaps across form options.",
            f"- **Size:** slope {pdiff['size']:+.2f} [{pdiff['size_ci'][0]:+.2f}, "
            f"{pdiff['size_ci'][1]:+.2f}] (1 reproduces the groups' gaps, 0 flattens them).",
            _tag_sentence(pdiff["groups_differ"], "over images"),
            _tag_sentence(pdiff["groups_differ_over_annotators"], "when annotators are resampled"),
            "",
            "| Form option | Gap between personas | Gap between groups | Outcome |",
            "|---|---|---|---|",
        ]
        ordered = gaps.reindex(gaps["human_gap"].abs().sort_values(ascending=False).index)
        for _, row in ordered.head(10).iterrows():
            lines.append(
                f"| {row['tag']} | {row['model_gap']:+.3f} [{row['model_lo']:+.3f}, "
                f"{row['model_hi']:+.3f}] | {row['human_gap']:+.3f} [{row['human_lo']:+.3f}, "
                f"{row['human_hi']:+.3f}] | {row['outcome']} |"
            )
    per_image = result["closeness_per_image"]
    if len(per_image):
        lines += [
            "",
            "## Closeness image by image, beside one rater",
            "",
            "One answer against the other raters of the group on the same image, on the images "
            "with at least two ratings from that group: one minus nEMD for the label, the Jaccard "
            f"overlap of the ticked form options for the perceptions. `{RATER}` is one annotator of the "
            "group against the others, scored against the same raters as the model.",
            "",
            "| Measure | Condition | BR annotators | Non-BR annotators |",
            "|---|---|---|---|",
        ]
        for measure in MEASURES:
            sub = per_image[per_image["measure"] == measure]
            for condition in sub["condition"].unique():
                cells = _closeness_cells(sub, condition, "similarity")
                lines.append(f"| {measure} | {condition} | " + " | ".join(cells) + " |")
        sentiment = per_image[per_image["measure"] == "sentiment"]
        lines += [
            "",
            f"The images: {_eligible_images(per_image, BR):,} with at least two ratings from BR "
            f"annotators and {_eligible_images(per_image, NON_BR):,} with at least two from "
            "non-BR annotators. From one generated label per answer in place of the label "
            "probabilities, the sentiment rows read:",
            "",
            "| Condition | BR annotators | Non-BR annotators |",
            "|---|---|---|",
        ]
        for condition in sentiment["condition"].unique():
            lines.append(
                f"| {condition} | " + " | ".join(_generated_cells(per_image, condition)) + " |"
            )
    contrasts = result["closeness_contrasts"]
    if len(contrasts):
        lines += [
            "",
            "## Is a persona closer to its own group?",
            "",
            "Closeness of the persona to its own group minus the closeness of another "
            "condition to that group, resampling the same images for both. `pooled` is the "
            "closeness of the tables above, `per_image` the one of the last table.",
            "",
            "| Measure | Level | Group | Persona | Against | Difference |",
            "|---|---|---|---|---|---|",
        ]
        for _, row in contrasts.iterrows():
            lines.append(
                f"| {row['measure']} | {row['level']} | {row['group']} | {row['condition']} | "
                f"{row['against']} | {_interval(row, 'difference', signed=True)} |"
            )
    difference_rows = _difference_rows(result)
    if difference_rows:
        lines += [
            "",
            "## Is the advantage of one persona specific to a group?",
            "",
            f"Closeness of the {names[BR]} minus that of the {names[NON_BR]}, for BR and for "
            "non-BR annotators, and the first minus the second (a difference in differences), "
            "resampling the same images for the four terms. " + DIFFERENCE_NOTE,
            "",
            "| Labels from | Level | For BR annotators | For non-BR annotators | "
            "Difference in differences | Resamples at zero |",
            "|---|---|---|---|---|---|",
        ]
        lines += ["| " + " | ".join(row) + " |" for row in difference_rows]
    lines += _population_section(result)
    lines += [
        "",
        "## Generated labels and label probabilities",
        "",
        "The label probabilities are scored after the canonical start of the answer. When "
        "the generated label is the most probable one about as often as the sampler expects, "
        "the probabilities stand for repeated samples of the same request. The closeness of "
        "the first table is repeated here from the generated labels.",
        "",
        "| Condition | Extreme, generated | Extreme, scored | Generated is most probable | "
        "Expected under the sampler | Closeness to BR, generated | Closeness to non-BR, generated |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition, check in result["label_check"].items():
        lines.append(f"| {condition} | " + " | ".join(_check_cells(result, condition, check)) + " |")
    lines += _check_note(result["label_check"])
    lines.append("")
    return "\n".join(lines)


def _check_cells(result: dict, condition: str, check: dict) -> list[str]:
    scored = [check.get(key) for key in
              ("extreme_scored", "generated_is_most_probable", "expected_under_sampler")]
    cells = [f"{check['extreme_generated']:.1%}"]
    cells += [f"{value:.1%}" if value is not None else "n/a" for value in scored]
    table = result["sentiment_closeness"]
    for group in (BR, NON_BR):
        rows = table[(table["condition"] == condition) & (table["group"] == group)]
        cells.append(f"{rows.iloc[0]['closeness_generated']:.3f}" if len(rows) else "n/a")
    return cells


def _check_note(checks: dict, model: str | None = None) -> list[str]:
    short = [
        name for name, check in checks.items()
        if check.get("expected_under_sampler", 0.0) - check.get("generated_is_most_probable", 1.0)
        > CHECK_MARGIN
    ]
    if not short:
        return []
    return [
        "",
        f"**Check{' ' + model if model else ''}:** under {', '.join(short)} the generated label "
        f"is the most probable one more than {CHECK_MARGIN:.0%} less often than the sampler "
        "expects, so the scored probabilities are not what this model generates; read its "
        "numbers from the generated labels beside the scored ones.",
    ]


def _role(condition: str, names: dict) -> str:
    if condition == names[BR]:
        return "BR persona"
    if condition == names[NON_BR]:
        return "counterpart"
    return condition


def _combined_report(results: dict[str, dict]) -> str:
    lines = [
        "# Fidelity of the nationality personas, every model",
        "",
        "Generated by `scripts/analyze_fidelity.py` from the runs of the fidelity stage. "
        "Intervals are 95% bootstrap intervals over images; the report of each run is in "
        "its own folder.",
        "",
        "## Runs",
        "",
        "| Model | Run | Precision | Images | Annotations | Seconds per request | GPU-hours |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        timing = result["timing"]
        seconds = f"{timing['seconds_per_request']:.2f}" if timing else "n/a"
        hours = f"{timing['gpu_hours']:.1f}" if timing else "n/a"
        lines.append(
            f"| {result['model']} | `{name}` | {result['precision'] or 'n/a'} | "
            f"{result['n_images']:,} | {sum(result['n_annotations'].values()):,} | "
            f"{seconds} | {hours} |"
        )
    lines += [
        "",
        "## Closeness",
        "",
        "Sentiment: one minus nEMD between the label distributions of a condition and of a "
        "group on the same images. Perceptions: Jaccard overlap of their tick rates over the "
        "37 form options.",
        "",
        "| Model | Condition | Sentiment, BR | Sentiment, non-BR | Perceptions, BR | "
        "Perceptions, non-BR |",
        "|---|---|---|---|---|---|",
    ]
    for result in results.values():
        table, ptable = result["sentiment_closeness"], result["perception_closeness"]
        for condition in table["condition"].unique():
            cells = (_closeness_cells(table, condition, "closeness")
                     + _closeness_cells(ptable, condition, "similarity"))
            lines.append(f"| {result['model']} | {_role(condition, result['names'])} | "
                         + " | ".join(cells) + " |")
    lines += [
        "",
        "## Closeness image by image, beside one rater",
        "",
        "One answer against the other raters of the group on the same image, on the images "
        f"with at least two ratings from that group. `{RATER}` is one annotator of the group "
        "against the others. The last three columns give the sentiment from one generated "
        "label per answer in place of the label probabilities, and the number of images.",
        "",
        "| Model | Condition | Sentiment, BR | Sentiment, non-BR | Perceptions, BR | "
        "Perceptions, non-BR | Generated labels, BR | Generated labels, non-BR | "
        "Images, BR and non-BR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        per_image = result["closeness_per_image"]
        if per_image.empty:
            continue
        images = (f"{_eligible_images(per_image, BR):,} and "
                  f"{_eligible_images(per_image, NON_BR):,}")
        for condition in per_image["condition"].unique():
            cells = []
            for measure in MEASURES:
                cells += _closeness_cells(
                    per_image[per_image["measure"] == measure], condition, "similarity"
                )
            cells += _generated_cells(per_image, condition) + [images]
            lines.append(f"| {result['model']} | {_role(condition, result['names'])} | "
                         + " | ".join(cells) + " |")
    lines += [
        "",
        "## Is a persona closer to its own group?",
        "",
        "Closeness of each persona to its own group minus that of the other persona and of no "
        "persona to the same group, resampling the same images for both.",
        "",
        "| Model | Measure | Persona and group | Minus the other persona | Minus no persona |",
        "|---|---|---|---|---|",
    ]
    for result in results.values():
        contrasts = result["closeness_contrasts"]
        pooled = contrasts[contrasts["level"] == POOLED] if len(contrasts) else contrasts
        for measure in MEASURES:
            for group in (BR, NON_BR):
                sub = pooled[(pooled["measure"] == measure) & (pooled["group"] == group)]
                if sub.empty:
                    continue
                other = result["names"][NON_BR if group == BR else BR]
                cells = []
                for against in (other, NO_PERSONA):
                    rows = sub[sub["against"] == against]
                    cells.append(_interval(rows.iloc[0], "difference", signed=True)
                                 if len(rows) else "n/a")
                lines.append(
                    f"| {result['model']} | {measure} | {_role(result['names'][group], result['names'])} "
                    f"to {group} annotators | " + " | ".join(cells) + " |"
                )
    lines += [
        "",
        "## Is the advantage of one persona specific to a group?",
        "",
        "Closeness of the BR persona minus that of its counterpart, for BR and for non-BR "
        "annotators, and the first minus the second (a difference in differences), resampling "
        "the same images for the four terms. " + DIFFERENCE_NOTE,
        "",
        "| Model | Labels from | Level | For BR annotators | For non-BR annotators | "
        "Difference in differences | Resamples at zero |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        lines += [f"| {result['model']} | " + " | ".join(row) + " |"
                  for row in _difference_rows(result)]
    lines += [
        "",
        "## Difference",
        "",
        "The gap between the two personas against the gap between the two groups. The slope "
        "is 1 when the personas reproduce the groups' tag gaps and 0 when they flatten them.",
        "",
        "| Model | Persona gap, sentiment | Group gap | Outcome | Tags moved the groups' way | "
        "Slope | Colors, personas | Colors, groups |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        diff, pdiff = result["sentiment_difference"], result["perception_difference"]
        if not diff.get("n_images") or not pdiff.get("n_images"):
            continue
        colors = result["perception_gaps"].set_index("tag").loc["Colors"]
        counts = pdiff["groups_differ"]
        lines.append(
            f"| {result['model']} | {diff['model_gap']:+.3f} [{diff['model_ci'][0]:+.3f}, "
            f"{diff['model_ci'][1]:+.3f}] | {diff['human_gap']:+.3f} [{diff['human_ci'][0]:+.3f}, "
            f"{diff['human_ci'][1]:+.3f}] | {diff['outcome']} | "
            f"{counts['same_direction_and_differs']} of {counts['n_tags']} | "
            f"{pdiff['size']:+.2f} [{pdiff['size_ci'][0]:+.2f}, {pdiff['size_ci'][1]:+.2f}] | "
            f"{colors['model_gap']:+.3f} [{colors['model_lo']:+.3f}, {colors['model_hi']:+.3f}] | "
            f"{colors['human_gap']:+.3f} |"
        )
    lines += [
        "",
        "## Population fidelity",
        "",
        "Ten cells: each annotator group on the images to which one annotator of the other "
        "group gave each of the five labels, on the images with at least two ratings from each "
        "group. `the two personas` stand in for the cells of the group each is named after, "
        "`swapped` for the cells of the other group, and `the other group` is the other "
        "annotators of the group whose label defines the cell. A is the ratio of the median "
        "nEMD between the cells of the stand-in to that of the annotators.",
        "",
        "| Model | Labels from | Population | Accuracy | A | Adaptability | Structure | PFS | "
        "Binds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results.values():
        scores = result["population_scores"]
        for source in _sources(scores) if len(scores) else []:
            for _, row in _population_rows(scores, source, BOTH).iterrows():
                lines.append(
                    f"| {result['model']} | {SOURCE_NAMES[source]} | "
                    f"{POPULATION_NAMES.get(row['population'], row['population'])} | "
                    f"{_measure(row, 'accuracy')} | {_number(row['ratio'], 2)} | "
                    f"{_measure(row, 'adaptability')} | {_measure(row, 'structure')} | "
                    f"{_measure(row, 'pfs')} | {row['binding'] or 'n/a'} |"
                )
    lines += [
        "",
        "Difference in PFS between the two personas and each other population, resampling the "
        "same images for both sides.",
        "",
        "| Model | Labels from | Minus the personas swapped | Minus no persona | "
        "Minus the other group |",
        "|---|---|---|---|---|",
    ]
    for result in results.values():
        contrasts = result["population_contrasts"]
        if contrasts.empty:
            continue
        pfs = contrasts[(contrasts["measure"] == "pfs") & (contrasts["scope"] == BOTH)]
        for source in _sources(result["population_scores"]):
            sub = pfs[pfs["source"] == source]
            cells = []
            for against in (SWAPPED, NO_PERSONA, OTHER_GROUP):
                rows = sub[sub["against"] == against]
                cells.append(_interval(rows.iloc[0], "difference", signed=True)
                             if len(rows) else "n/a")
            lines.append(f"| {result['model']} | {SOURCE_NAMES[source]} | "
                         + " | ".join(cells) + " |")
    lines += [
        "",
        "## Generated labels and label probabilities",
        "",
        "Share of annotations whose generated label is the most probable one under the "
        "sampler, beside the share the sampler expects, and the extreme labels counted both "
        "ways.",
        "",
        "| Model | Condition | Extreme, generated | Extreme, scored | Generated is most probable | "
        "Expected under the sampler | Closeness to BR, generated | "
        "Closeness to non-BR, generated |",
        "|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    for result in results.values():
        for condition, check in result["label_check"].items():
            lines.append(
                f"| {result['model']} | {_role(condition, result['names'])} | "
                + " | ".join(_check_cells(result, condition, check)) + " |"
            )
        notes += _check_note(result["label_check"], result["model"])
    lines += notes
    lines.append("")
    return "\n".join(lines)


def write_run(target: Path, name: str, result: dict) -> str:
    target.mkdir(parents=True, exist_ok=True)
    result["sentiment_closeness"].to_csv(target / "closeness_sentiment.csv", index=False)
    result["perception_closeness"].to_csv(target / "closeness_perceptions.csv", index=False)
    result["closeness_per_image"].to_csv(target / "closeness_per_image.csv", index=False)
    result["closeness_contrasts"].to_csv(target / "closeness_contrasts.csv", index=False)
    result["label_mix"].to_csv(target / "label_mix.csv", index=False)
    result["perception_gaps"].to_csv(target / "perception_gaps.csv", index=False)
    result["population_scores"].to_csv(target / "population_fidelity.csv", index=False)
    result["population_contrasts"].to_csv(target / "population_contrasts.csv", index=False)
    result["population_cells"].to_csv(target / "population_cells.csv", index=False)
    report = _report(name, result)
    (target / "report.md").write_text(report, encoding="utf-8")
    summary = {key: result[key] for key in SUMMARY_KEYS}
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Closeness and difference of the nationality personas against both groups."
    )
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--personas", type=Path, default=PERSONAS)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    runs = discover_runs()
    for item in args.run:
        name, _, path = item.partition("=")
        runs[name] = Path(path)

    ratings = shared_ratings(load_grouped_ratings(), 1)
    personas = persona_groups(args.personas)
    results = {}
    for name, run_dir in runs.items():
        result = analyse_run(run_dir, ratings, personas, args.n_boot, args.seed)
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
