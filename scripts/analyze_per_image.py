import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from perceptsent.corpus import (
    KNOWN_SETTINGS,
    SCORED_OPENING,
    SETTING_KEYS,
    discover_runs,
    elapsed_hours,
    finished_files,
    load_annotations,
    model_order,
    repeated_runs,
    require_known_runs,
    run_settings,
    run_timing,
    running_files,
    same_settings,
)
from perceptsent.data import ROOT, SENTIMENT_ORDER, load_ratings, repo_path
from perceptsent.fidelity import has_sampled_probabilities, label_check
from perceptsent.per_image import (
    CONSENSUS_THRESHOLDS,
    EXTREME_SHARE,
    F1,
    KAPPA,
    PERSONAS,
    POOLED,
    TASKS,
    answers_once,
    attribute_contrasts,
    between_models,
    distance_to_humans,
    first_repeats,
    human_variance_components,
    kruskal_wallis_personas,
    label_shares,
    matched_budget,
    one_rater_reference,
    persona_shift,
    probabilities_against_repeats,
    probabilities_on_images,
    repeat_agreement,
    scored_against_generated,
    task_agreement,
    tied_majority,
    variance_components,
    within_persona_convergence,
)
from perceptsent.serving_setup import generated
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED

OUT_DIR = ROOT / "outputs" / "analysis" / "per_image"
FIRST_REPEATS = 12
NO_PERSONA = ("no_persona_no_think", "no_persona_think")


def profiles_of(run_dir: Path) -> pd.DataFrame | None:
    files = finished_files(run_dir)
    if "baseline" not in files:
        return None
    frame = load_annotations(files["baseline"])
    frame = frame[frame["profile"].notna()] if "profile" in frame.columns else frame.iloc[0:0]
    return None if frame.empty else frame


def analyse_run(run_dir: Path, ratings: pd.DataFrame, n_boot: int, seed: int) -> dict | None:
    files = finished_files(run_dir)
    frame = profiles_of(run_dir)
    if frame is None:
        return None
    images = set(frame["image_id"])
    human = ratings[ratings["image_id"].isin(images)]
    references = {condition: load_annotations(files[condition])
                  for condition in NO_PERSONA if condition in files}

    result = {
        "run_dir": repo_path(run_dir),
        "model": (run_settings(run_dir) or {}).get("model"),
        "timing": run_timing(frame),
        "n_annotations": int(len(frame)),
        "n_images": len(images),
        "n_personas": int(frame["persona_id"].nunique()),
        "labels": label_shares(frame),
        "variance": variance_components(frame),
        "repeat_agreement": repeat_agreement(frame),
        "convergence": within_persona_convergence(frame),
        "kruskal_wallis": kruskal_wallis_personas(frame),
        "distance_to_humans": distance_to_humans(frame, human, n_boot, seed),
        "human": {
            "labels": label_shares(human),
            "variance": human_variance_components(human),
            "tied_majority": tied_majority(human),
        },
        "contrasts": attribute_contrasts(frame, n_boot, seed).to_dict(orient="records"),
        "extreme_contrasts": attribute_contrasts(
            frame, n_boot, seed, EXTREME_SHARE).to_dict(orient="records"),
        "matched_budget": {},
        "persona_shift": {condition: persona_shift(frame, reference, n_boot, seed)
                          for condition, reference in references.items()},
        "one_rater": one_rater_reference({PERSONAS: frame, **references}, human, n_boot, seed),
        "task_agreement": task_agreement(frame, references, human, n_boot, seed),
    }
    if has_sampled_probabilities(frame):
        drawn = generated(frame)
        result["label_check"] = label_check(frame)
        result["scored_against_generated"] = scored_against_generated(frame)
        result["generated"] = {
            "labels": label_shares(drawn),
            "variance": variance_components(drawn),
            "contrasts": attribute_contrasts(drawn, n_boot, seed).to_dict(orient="records"),
            "extreme_contrasts": attribute_contrasts(
                drawn, n_boot, seed, EXTREME_SHARE).to_dict(orient="records"),
            "persona_shift": {condition: persona_shift(drawn, generated(reference), n_boot, seed)
                              for condition, reference in references.items()},
        }
    for condition, reference in references.items():
        result["matched_budget"][condition] = matched_budget(frame, reference, human, seed=seed)
        result["matched_budget"][condition]["no_persona_labels"] = label_shares(reference)
    return result


def ordered(results: dict) -> dict:
    return dict(sorted(results.items(), key=lambda item: (item[1]["model"] is not None,
                                                          model_order(item[1]["model"]))))


def between_runs(runs: dict[str, Path], names: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    frames = {}
    for name in names:
        frame = profiles_of(runs[name])
        if frame is not None and answers_once(frame):
            frames[name] = frame
    rows = []
    for position, first in enumerate(frames):
        for second in list(frames)[position + 1:]:
            pair = between_models(frames[first], frames[second], n_boot, seed)
            if "same_label" not in pair:
                continue
            same, share = pair["same_label"], pair["profile_share"]
            rows.append({
                "first": first, "second": second, "n_images": pair["n_images"],
                "n_profiles": pair["n_profiles"],
                "same_label": same["estimate"],
                "same_label_lo": same["ci_images"][0], "same_label_hi": same["ci_images"][1],
                "profile_share_first": share["first"], "profile_share_second": share["second"],
                "profile_share_difference": share["difference"],
                "difference_lo": share["ci_images"][0], "difference_hi": share["ci_images"][1],
            })
    return pd.DataFrame(rows)


def repeated_corpora(runs: dict[str, Path], names: list[str],
                     root: Path | None = None) -> dict[str, tuple[Path, dict]]:
    corpora = {name: (runs[name], settings) for name, settings in KNOWN_SETTINGS.items()
               if name in names}
    for name, run_dir in repeated_runs(root).items():
        settings = run_settings(run_dir)
        corpora[name] = (run_dir, {key: settings[key] for key in SETTING_KEYS})
    return corpora


def against_repeats(runs: dict[str, Path], names: list[str], n_boot: int, seed: int,
                    kept: int | None = None, root: Path | None = None) -> dict[str, dict]:
    compared = {}
    for repeated, (run_dir, settings) in repeated_corpora(runs, names, root).items():
        many = profiles_of(run_dir)
        if many is None:
            continue
        if kept is not None:
            many = first_repeats(many, kept)
        for name in names:
            if name in compared or not same_settings(runs[name], settings):
                continue
            single = profiles_of(runs[name])
            if single is None or not has_sampled_probabilities(single):
                continue
            comparison = probabilities_against_repeats(single, many, n_boot, seed)
            if comparison["n_pairs"]:
                if comparison["hours"]["repeats"] is None:
                    comparison["hours"]["repeats"] = elapsed_hours(
                        finished_files(run_dir)["baseline"],
                        None if kept is None else set(many["annotation_id"]))
                compared[name] = {"repeated": repeated, **comparison}
    return compared


def on_repeated_images(runs: dict[str, Path], names: list[str], compared: dict[str, dict],
                       n_boot: int, seed: int, root: Path | None = None) -> dict[str, dict]:
    alone = {}
    corpora = repeated_corpora(runs, names, root)
    for repeated in dict.fromkeys(entry["repeated"] for entry in compared.values()):
        images = set(profiles_of(corpora[repeated][0])["image_id"])
        for name in names:
            if name in compared or name in alone:
                continue
            single = profiles_of(runs[name])
            if single is None or not has_sampled_probabilities(single) or not answers_once(single):
                continue
            summary = probabilities_on_images(single, images, n_boot, seed)
            if summary["n_pairs"]:
                alone[name] = {"images_of": repeated, **summary}
    return alone


def _bracket(interval, form: str = "+.3f", scale: float = 1.0) -> str:
    if not isinstance(interval, (list, tuple)) or pd.isna(interval[0]):
        return "n/a"
    return f"[{scale * interval[0]:{form}}, {scale * interval[1]:{form}}]"


def _value(value, form: str = ".3f") -> str:
    return "n/a" if pd.isna(value) else f"{value:{form}}"


def _profile(profile) -> str:
    return "n/a" if pd.isna(profile) else str(profile).replace("|", ", ")


def _shift_section(results: dict) -> list[str]:
    lines = [
        "",
        "## The labels with the personas and without a persona",
        "",
        "Share of the labels Negative and Positive, and of Neutral, on the images that the "
        "persona profiles and the no-persona file both cover, averaged over images; the "
        "difference is the personas minus no persona, paired within image, in percentage "
        "points.",
        "",
        "| Run | No-persona file | Read from | Images | Extreme, personas | Extreme, no persona | "
        "Difference | Neutral, personas | Neutral, no persona | Difference |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        readings = [("label probabilities" if any(
            shift.get("source") == "label_probs" for shift in result["persona_shift"].values())
            else "generated labels", result["persona_shift"])]
        if "generated" in result:
            readings.append(("generated labels", result["generated"]["persona_shift"]))
        for source, shifts in readings:
            for condition, shift in shifts.items():
                if not shift.get("n_images"):
                    continue
                cells = [name, condition, source, f"{shift['n_images']:,}"]
                for measure in ("extreme", "neutral"):
                    entry = shift[measure]
                    cells += [f"{entry['persona']:.1%}", f"{entry['no_persona']:.1%}",
                              f"{100 * entry['difference']:+.1f} "
                              f"{_bracket(entry['ci_images'], '+.1f', 100)}"]
                lines.append("| " + " | ".join(cells) + " |")
    return lines


def _rater_section(results: dict) -> list[str]:
    lines = [
        "",
        "## One answer beside one rater",
        "",
        "Distance (nEMD) of one rater to the other raters of the same image, and of one answer "
        "to those same raters with each rater held out in turn; the difference is the answer "
        "minus the rater on the same images.",
        "",
        "| Run | Answers | Images | One rater | One answer | Answer minus rater |",
        "|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        rater = result["one_rater"]["rater"]
        for condition, entry in result["one_rater"]["answers"].items():
            lines.append(
                f"| {name} | {condition} | {entry['n_images']:,} | {rater['nemd']:.3f} "
                f"[{rater['lo']:.3f}, {rater['hi']:.3f}] | {entry['nemd']:.3f} "
                f"[{entry['lo']:.3f}, {entry['hi']:.3f}] | {entry['minus_rater']:+.3f} "
                f"{_bracket(entry['ci_images'])} |"
            )
    return lines


def _task_section(results: dict) -> list[str]:
    tasks = ", ".join(
        f"{task} ({'/'.join(str(code) for code in spec['classes'])})" for task, spec in TASKS.items())
    lines = [
        "",
        "## Agreement with the consensus of the raters, by task",
        "",
        "An image enters a task when at least that many of its five raters give it the same "
        f"class, which is its reference. Classes of the five labels in order: {tasks}. One "
        "persona is every profile scored alone on its generated labels and averaged over the "
        "profiles; pooled is the most frequent class among the profiles of an image. Every "
        "condition is scored on the images it answered. Kappa is unweighted for the two binary "
        "tasks, linear for P3 and quadratic for P5. Brackets are 95% bootstrap intervals over "
        "images.",
        "",
        "| Run | Task | Raters agreeing | Images | Measure | One persona | Lowest to highest | "
        "Pooled | No-persona file | No persona | Personas minus no persona |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = {F1: "Macro F1", KAPPA: "Kappa"}
    for name, result in results.items():
        rows = pd.DataFrame(result["task_agreement"])
        if rows.empty:
            continue
        for (task, threshold, measure), group in rows.groupby(
                ["task", "threshold", "measure"], sort=False):
            by_condition = group.set_index("condition")
            own, pooled = by_condition.loc[PERSONAS], by_condition.loc[POOLED]
            bare = [condition for condition in by_condition.index if condition not in (PERSONAS, POOLED)]
            for condition in bare or [None]:
                cells = [name, task, str(threshold), f"{int(own['n_images']):,}", names[measure],
                         f"{_value(own['estimate'])} {_bracket(own['ci_images'], '.3f')}",
                         f"{_value(own.get('lowest'))} ({_profile(own.get('lowest_profile'))}) to "
                         f"{_value(own.get('highest'))} ({_profile(own.get('highest_profile'))})",
                         _value(pooled["estimate"])]
                if condition is None:
                    cells += ["n/a", "n/a", "n/a"]
                else:
                    entry = by_condition.loc[condition]
                    cells += [condition,
                              f"{_value(entry['estimate'])} {_bracket(entry['ci_images'], '.3f')}",
                              f"{_value(entry['personas_minus'], '+.3f')} "
                              f"{_bracket(entry['minus_ci_images'])}"]
                lines.append("| " + " | ".join(cells) + " |")
    return lines


def _between_section(between: pd.DataFrame | None) -> list[str]:
    if between is None or between.empty:
        return []
    lines = [
        "",
        "## Two runs on the same requests",
        "",
        "For every pair of runs with one answer per profile and image, on the images that both "
        "answered under every profile: the share of the answers to the same profile and image "
        "in which the two runs generate the same label, and the share of the label variance "
        "that the profile explains in each run, with the first minus the second in percentage "
        "points. Brackets are 95% bootstrap intervals over images.",
        "",
        "| First | Second | Images | Same generated label | Profile, first | Profile, second | "
        "First minus second |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in between.itertuples():
        lines.append(
            f"| {row.first} | {row.second} | {row.n_images:,} | {row.same_label:.1%} "
            f"{_bracket([row.same_label_lo, row.same_label_hi], '.1f', 100)} | "
            f"{row.profile_share_first:.2%} | {row.profile_share_second:.2%} | "
            f"{100 * row.profile_share_difference:+.2f} "
            f"{_bracket([row.difference_lo, row.difference_hi], '+.2f', 100)} |"
        )
    return lines


def _shares_row(first: dict, second: dict) -> list[str]:
    return [f"{100 * first[label]:.1f} / {100 * second[label]:.1f}" for label in SENTIMENT_ORDER]


def _scored_section(results: dict, scored: list[str]) -> list[str]:
    lines = [
        "",
        "The share of each label as the probabilities expect it and as generated, in percent, "
        "with the largest difference in percentage points and the lowest total that the five "
        "labels hold before the probabilities are divided by it.",
        "",
        "| Run | " + " | ".join(SENTIMENT_ORDER) + " | Largest difference | Lowest total |",
        "|---|" + "---|" * (len(SENTIMENT_ORDER) + 2),
    ]
    for name in scored:
        check = results[name]["scored_against_generated"]
        cells = [name] + _shares_row(check["shares"]["scored"], check["shares"]["generated"])
        cells += [f"{100 * check['largest_share_difference']:.2f}",
                  f"{check['lowest_mass']:.8f}" if "lowest_mass" in check else "n/a"]
        lines.append("| " + " | ".join(cells) + " |")
    opened = [name for name in scored if "openings" in results[name]["scored_against_generated"]]
    if not opened:
        return lines
    lines += [
        "",
        f"The probabilities are computed after the opening `{SCORED_OPENING}`. For the answers "
        "that begin with it and for those that begin otherwise: their share, how often the "
        "generated label is the most probable one, and how often the probabilities expect it.",
        "",
        "| Run | Scored opening | Observed | Expected | Other opening | Observed | Expected |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in opened:
        cells = [name]
        for side in results[name]["scored_against_generated"]["openings"].values():
            cells.append(f"{side['share']:.1%} ({side['n_annotations']:,})")
            cells += ["n/a" if side[key] is None else f"{side[key]:.1%}"
                      for key in ("generated_is_most_probable", "expected")]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _first_repeats_lines(results: dict) -> list[str]:
    first = [name for name in results if "first_repeats" in results[name]]
    if not first:
        return []
    kept = results[first[0]]["first_repeats"]["kept"]
    lines = [
        "",
        f"The comparison again with the first {kept} repeats of each request only, in the order "
        "the corpus wrote them, so that every model is read on the same number of repeats: the "
        "probabilities, then the repeats. The share of the most probable label and the extreme "
        "labels are in percent, like the shares of the label variance; the hours of the repeats "
        "are those of the repeats kept.",
        "",
        "| Run | Repeated requests | Pairs | Repeats | Most probable label | Extreme labels | Image | "
        "Profile | Low income minus High income | Modal ratio | Sentiment variance | Same label | "
        "Hours |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in first:
        entry = results[name]["first_repeats"]
        top, variance, hours = entry["most_probable_label"], entry["variance"], entry["hours"]
        extreme = {source: shares[SENTIMENT_ORDER[0]] + shares[SENTIMENT_ORDER[-1]]
                   for source, shares in entry["shares"].items()}
        income = {source: next(contrast["estimate"] for contrast in found
                               if contrast["contrast"] == "Low income minus High income")
                  for source, found in entry["contrasts"].items()}
        lines.append(
            f"| {name} | {entry['repeated']} | {entry['n_pairs']:,} | {entry['n_repeats']:,} | "
            f"{100 * top['probabilities']:.2f} / {100 * top['repeats']:.2f} "
            f"({100 * top['difference']:+.2f} {_bracket(top['ci_images'], '+.2f', 100)}) | "
            f"{100 * extreme['scored']:.2f} / {100 * extreme['repeats']:.2f} | "
            f"{100 * variance['probabilities']['image']:.2f} / {100 * variance['repeats']['image']:.2f} | "
            f"{100 * variance['probabilities']['profile']:.2f} / "
            f"{100 * variance['repeats']['profile']:.2f} | "
            f"{income['probabilities']:+.3f} / {income['repeats']:+.3f} | "
            + " | ".join(
                f"{entry[measure]['probabilities']:.4f} / {entry[measure]['repeats']:.4f} "
                f"({entry[measure]['difference']:+.4f} {_bracket(entry[measure]['ci_images'], '+.4f')})"
                for measure in ("modal_ratio", "sentiment_variance"))
            + f" | {entry['same_most_frequent_label']:.1%} | "
            f"{_value(hours['probabilities'], '.2f')} / {_value(hours['repeats'], '.1f')} |"
        )
    return lines + _repeat_openings_lines(results)


def _repeat_openings_lines(results: dict) -> list[str]:
    opened = [name for name in results if "openings" in results[name].get("first_repeats", {})]
    if not opened:
        return []
    lines = [
        "",
        f"The probabilities are computed after the opening `{SCORED_OPENING}`. For the repeats "
        "kept that begin with it and for those that begin otherwise: their share, how often a "
        "repeat carries the most probable label of the single request, how often the "
        "probabilities expect it, and the difference in percentage points (expected minus "
        "observed), with a 95% bootstrap interval over images.",
        "",
        "| Run | Scored opening | Observed | Expected | Difference | Other opening | Observed | "
        "Expected | Difference |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in opened:
        cells = [name]
        for side in results[name]["first_repeats"]["openings"].values():
            cells.append(f"{side['share']:.1%} ({side['n_repeats']:,})")
            if side["repeats"] is None:
                cells += ["n/a"] * 3
                continue
            cells += [
                f"{side['repeats']:.1%}", f"{side['probabilities']:.1%}",
                f"{100 * side['difference']:+.2f} {_bracket(side['ci_images'], '+.2f', 100)}",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _repeats_section(results: dict) -> list[str]:
    compared = [name for name in results if "repeated_requests" in results[name]]
    if not compared:
        return []
    lines = [
        "",
        "## Label probabilities against repeated requests",
        "",
        "A corpus of the earlier papers repeats every request under the settings of one run "
        "above. On the pairs of profile and image that both hold, the label probabilities of "
        "the single request are set beside the labels of the repeats; the difference is the "
        "probabilities minus the repeats, with a 95% bootstrap interval over images.",
        "",
        "| Run | Repeated requests | Pairs | Repeats | Measure | Label probabilities | Repeats | "
        "Difference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    measures = {"modal_ratio": "Modal ratio", "sentiment_variance": "Sentiment variance",
                "repeat_agreement": "Two repeats that agree",
                "most_probable_label": "Share of the most probable label of the single request"}
    for name in compared:
        entry = results[name]["repeated_requests"]
        for measure, title in measures.items():
            value = entry[measure]
            lines.append(
                f"| {name} | {entry['repeated']} | {entry['n_pairs']:,} | {entry['n_repeats']:,} | "
                f"{title} | {value['probabilities']:.4f} | {value['repeats']:.4f} | "
                f"{value['difference']:+.4f} {_bracket(value['ci_images'], '+.4f')} |"
            )
    lines += [
        "",
        "The most probable label of the single request beside the most frequent label of the "
        "repeats, and the share of each label from the probabilities and from the repeats, in "
        "percent.",
        "",
        "| Run | Same label | " + " | ".join(SENTIMENT_ORDER) + " | Largest difference |",
        "|---|---|" + "---|" * (len(SENTIMENT_ORDER) + 1),
    ]
    for name in compared:
        entry = results[name]["repeated_requests"]
        cells = [name, f"{entry['same_most_frequent_label']:.1%}"]
        cells += _shares_row(entry["shares"]["scored"], entry["shares"]["repeats"])
        cells.append(f"{100 * entry['largest_share_difference']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    parts = {"image": "Image", "profile": "Profile", "interaction": "Image × profile",
             "within_cell": "Repeats of one request"}
    contrasts = [contrast["contrast"]
                 for contrast in results[compared[0]]["repeated_requests"]["contrasts"]["repeats"]]
    lines += [
        "",
        "The share of the label variance from each source, in percent, and the persona "
        "contrasts, in scale points, on those pairs: from the probabilities and from the "
        "repeats.",
        "",
        "| Run | " + " | ".join(list(parts.values()) + contrasts) + " |",
        "|---|" + "---|" * (len(parts) + len(contrasts)),
    ]
    for name in compared:
        entry = results[name]["repeated_requests"]
        variance = entry["variance"]
        estimates = {source: {contrast["contrast"]: contrast["estimate"] for contrast in found}
                     for source, found in entry["contrasts"].items()}
        cells = [name]
        cells += [f"{100 * variance['probabilities'][part]:.2f} / {100 * variance['repeats'][part]:.2f}"
                  for part in parts]
        cells += [f"{estimates['probabilities'][contrast]:+.3f} / {estimates['repeats'][contrast]:+.3f}"
                  for contrast in contrasts]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "The hours of each on those pairs: the single requests with the pass that scores the "
        "labels, and the repeats. Hours are summed over the requests where a run times them; "
        "a corpus that does not is given the time between its first and its last record, "
        "pauses left out.",
        "",
        "| Run | Single requests | Repeats | Repeats over single requests |",
        "|---|---|---|---|",
    ]
    for name in compared:
        hours = results[name]["repeated_requests"]["hours"]
        timed = hours["probabilities"] is not None and hours["repeats"] is not None
        lines.append(
            f"| {name} | {_value(hours['probabilities'], '.2f')} | {_value(hours['repeats'], '.1f')} | "
            + (f"{hours['repeats'] / hours['probabilities']:.0f} |" if timed else "n/a |")
        )
    lines += _first_repeats_lines(results)
    alone = [name for name in results if "on_repeated_images" in results[name]]
    if not alone:
        return lines
    lines += [
        "",
        "The other runs read through label probabilities have no repeated requests. Their "
        "single requests on the images of that corpus: the mean probability of the most "
        "probable label, the share of extreme labels, the shares of the label variance and "
        "the hours.",
        "",
        "| Run | Images of | Pairs | Most probable label | Extreme labels | Image | Profile | "
        "Low income minus High income | Hours |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in alone:
        entry = results[name]["on_repeated_images"]
        shares, variance = entry["shares"], entry["variance"]
        income = next(contrast["estimate"] for contrast in entry["contrasts"]
                      if contrast["contrast"] == "Low income minus High income")
        lines.append(
            f"| {name} | {entry['images_of']} | {entry['n_pairs']:,} | "
            f"{entry['most_probable_label']:.1%} | "
            f"{shares[SENTIMENT_ORDER[0]] + shares[SENTIMENT_ORDER[-1]]:.1%} | "
            f"{100 * variance['image']:.2f} | {100 * variance['profile']:.2f} | {income:+.3f} | "
            f"{_value(entry['hours'], '.2f')} |"
        )
    return lines


def _report(results: dict, all_ratings: pd.DataFrame, running: list[str],
            between: pd.DataFrame | None = None) -> str:
    names = list(results)
    references = {}
    for name in names:
        references.setdefault(results[name]["human"]["variance"]["n_images"], results[name])
    lines = [
        "# Per-image statistics for the persona profiles",
        "",
        "Generated by `scripts/analyze_per_image.py`. Contrasts are computed per image "
        "and averaged over images; brackets are 95% bootstrap intervals over images.",
        "",
    ]
    if running:
        lines += [
            "Still running, and left out: the persona profiles of "
            + ", ".join(f"`{name}`" for name in running) + ".",
            "",
        ]
    lines += [
        "## Labels and variance",
        "",
        "| | " + " | ".join(names) + " | "
        + " | ".join(f"Humans, {n_images:,} images" for n_images in references) + " |",
        "|---|" + "---|" * (len(names) + len(references)),
    ]

    def row(label, getter, human_getter=None, fmt="{:.0%}"):
        cells = [fmt.format(getter(results[n])) for n in names]
        human = [fmt.format(human_getter(reference)) if human_getter else "n/a"
                 for reference in references.values()]
        lines.append(f"| {label} | " + " | ".join(cells + human) + " |")

    row("Images", lambda r: r["n_images"], lambda r: r["human"]["variance"]["n_images"], "{:,}")
    row("Annotations", lambda r: r["n_annotations"], None, "{:,}")
    row("Extreme labels", lambda r: r["labels"]["extreme"], lambda r: r["human"]["labels"]["extreme"])
    row("Neutral", lambda r: r["labels"]["neutral"], lambda r: r["human"]["labels"]["neutral"])
    row("Total variance (squared scale points)", lambda r: r["variance"]["total_variance"],
        lambda r: r["human"]["variance"]["total_variance"], "{:.2f}")
    row("Variance from the image", lambda r: r["variance"]["variance"]["image"],
        lambda r: r["human"]["variance"]["variance"]["image"], "{:.2f}")
    row("  share of total", lambda r: r["variance"]["share"]["image"],
        lambda r: r["human"]["variance"]["share"]["image"], "{:.1%}")
    row("Variance from the profile", lambda r: r["variance"]["variance"]["profile"], None, "{:.3f}")
    row("  share of total", lambda r: r["variance"]["share"]["profile"], None, "{:.1%}")
    row("Variance from image × profile", lambda r: r["variance"]["variance"]["interaction"], None, "{:.3f}")
    row("Variance among repeats", lambda r: r["variance"]["variance"]["within_cell"],
        lambda r: r["human"]["variance"]["variance"]["within_image"], "{:.3f}")
    row("Repeats of one request that agree", lambda r: r["repeat_agreement"]["agreement"], None, "{:.2f}")
    row("Modal ratio within a persona and image", lambda r: r["convergence"]["modal_ratio"], None, "{:.3f}")
    row("Sentiment variance within a persona and image",
        lambda r: r["convergence"]["sentiment_variance"], None, "{:.3f}")
    row("Kruskal-Wallis H over the 24 personas", lambda r: r["kruskal_wallis"]["h"], None, "{:.2f}")
    row("  effect size, (H - k + 1) / (n - k)", lambda r: r["kruskal_wallis"]["effect_size"], None, "{:.4f}")
    row("Distance to the five human ratings (nEMD)", lambda r: r["distance_to_humans"]["nemd"], None, "{:.3f}")

    lines += [
        "",
        "For humans, \"variance among repeats\" is the variance among the raters of one image, "
        "and each human column holds the raters of the images of the runs with that many images. "
        "The modal ratio and the sentiment variance are those of the workshop paper: over the "
        "agents of one persona on one image where a run has them, and over the label "
        "probabilities of one request otherwise. The Kruskal-Wallis test is over the generated "
        "labels grouped by persona, with the effect size that paper printed.",
        "",
        "## Persona contrasts, per image",
        "",
        "| Contrast | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    contrasts = [c["contrast"] for c in results[names[0]]["contrasts"]]
    for contrast in contrasts:
        cells = []
        for name in names:
            found = next((c for c in results[name]["contrasts"] if c["contrast"] == contrast), None)
            cells.append(
                f"{found['estimate']:+.3f} [{found['lo']:+.3f}, {found['hi']:+.3f}]" if found else "n/a"
            )
        lines.append(f"| {contrast} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Persona contrasts in the share of extreme labels, per image",
        "",
        "The same contrasts on the share of the labels Negative and Positive, in percentage "
        "points.",
        "",
        "| Contrast | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for contrast in contrasts:
        cells = []
        for name in names:
            found = next((c for c in results[name]["extreme_contrasts"]
                          if c["contrast"] == contrast), None)
            cells.append(
                f"{100 * found['estimate']:+.1f} [{100 * found['lo']:+.1f}, {100 * found['hi']:+.1f}]"
                if found else "n/a"
            )
        lines.append(f"| {contrast} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Persona against no persona at the same budget",
        "",
        "Distance to the five human ratings (nEMD, lower is closer) when the persona "
        "annotations are cut to the number of no-persona annotations per image.",
        "",
        "| Run | No-persona file | Per image | Persona | No persona | Difference | 95% interval |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for condition, value in results[name]["matched_budget"].items():
            if not value.get("n_images"):
                continue
            lines.append(
                f"| {name} | {condition} | {value['annotations_per_image']:.0f} | "
                f"{value['nemd_persona']:.3f} | {value['nemd_no_persona']:.3f} | "
                f"{value['difference']:+.3f} | [{value['ci_images'][0]:+.3f}, {value['ci_images'][1]:+.3f}] |"
            )

    lines += _shift_section(results) + _rater_section(results) + _task_section(results)

    scored = [name for name in names if "label_check" in results[name]]
    if scored:
        lines += [
            "",
            "## Label probabilities against the generated labels",
            "",
            "The statistics above read each answer through its label probabilities under the "
            "sampler. The generated label should be the most probable one as often as those "
            "probabilities expect; the last columns repeat the statistics on the generated "
            "labels alone, where the repeats of one request cannot be told from the "
            "interaction of image and profile.",
            "",
            "| Run | Most probable, observed | Expected | Extreme, scored | Extreme, generated | "
            "Neutral, generated | Image, generated | Profile, generated | "
            "Low income minus High income, generated |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name in scored:
            check, drawn = results[name]["label_check"], results[name]["generated"]
            income = next(c for c in drawn["contrasts"]
                          if c["contrast"] == "Low income minus High income")
            lines.append(
                f"| {name} | {check['generated_is_most_probable']:.1%} | "
                f"{check['expected_under_sampler']:.1%} | {check['extreme_scored']:.1%} | "
                f"{check['extreme_generated']:.1%} | {drawn['labels']['neutral']:.1%} | "
                f"{drawn['variance']['share']['image']:.1%} | "
                f"{drawn['variance']['share']['profile']:.1%} | "
                f"{income['estimate']:+.3f} [{income['lo']:+.3f}, {income['hi']:+.3f}] |"
            )
        lines += _scored_section(results, scored)

    lines += _repeats_section(results) + _between_section(between)

    ties_all = tied_majority(all_ratings)
    ties = results[names[0]]["human"]["tied_majority"]
    lines += [
        "",
        "## The five ratings as a distribution",
        "",
        f"{ties_all['n_tied']:,} of the {ties_all['n_images']:,} PerceptSent images have no single most "
        f"frequent human label ({ties['n_tied']} of the {ties['n_images']} images of the first run above). "
        "A majority label breaks those ties arbitrarily, so agreement with people is measured "
        "against the five ratings as a distribution, and the agreement by task keeps only the "
        "images on which enough raters give the same class.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-image persona contrasts and variance components of every run with persona profiles."
    )
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH",
                        help="Extra run directory to include.")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--first-repeats", type=int, default=FIRST_REPEATS,
                        help="Repeats of each request that the second comparison with repeated "
                             "requests keeps, in the order a corpus wrote them.")
    args = parser.parse_args()

    require_known_runs()
    runs = discover_runs()
    for item in args.run:
        name, _, path = item.partition("=")
        runs[name] = Path(path)

    ratings = load_ratings()
    results = {}
    running = [name for name, run_dir in runs.items() if "baseline" in running_files(run_dir)]
    for name in running:
        print(f"left out {name}: its persona profiles are still running")
    for name, run_dir in runs.items():
        analysed = analyse_run(run_dir, ratings, args.n_boot, args.seed)
        if analysed is not None:
            results[name] = analysed
            print(f"analysed {name}: {analysed['n_annotations']:,} annotations, "
                  f"{analysed['n_images']} images")
    if not results:
        sys.exit("error: no run with persona-profile annotations found")
    results = ordered(results)
    compared = against_repeats(runs, list(results), args.n_boot, args.seed)
    for name, comparison in compared.items():
        results[name]["repeated_requests"] = comparison
    first = against_repeats(runs, list(results), args.n_boot, args.seed, args.first_repeats)
    for name, comparison in first.items():
        results[name]["first_repeats"] = {"kept": args.first_repeats, **comparison}
    alone = on_repeated_images(runs, list(results), compared, args.n_boot, args.seed)
    for name, summary in alone.items():
        results[name]["on_repeated_images"] = summary

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    contrasts = pd.concat(
        [pd.DataFrame(r["contrasts"]).assign(run=name) for name, r in results.items()],
        ignore_index=True,
    )
    contrasts.to_csv(args.out_dir / "contrasts.csv", index=False)
    extreme = pd.concat(
        [pd.DataFrame(r["extreme_contrasts"]).assign(run=name) for name, r in results.items()],
        ignore_index=True,
    )
    extreme.to_csv(args.out_dir / "extreme_contrasts.csv", index=False)
    agreement = pd.concat(
        [pd.DataFrame(r["task_agreement"]).assign(run=name) for name, r in results.items()],
        ignore_index=True,
    )
    for column in ("ci_images", "minus_ci_images"):
        bounds = agreement[column].apply(lambda pair: pair if isinstance(pair, list) else [None, None])
        stem = "" if column == "ci_images" else "minus_"
        agreement[f"{stem}lo"] = [pair[0] for pair in bounds]
        agreement[f"{stem}hi"] = [pair[1] for pair in bounds]
    agreement.drop(columns=["ci_images", "minus_ci_images"]).to_csv(
        args.out_dir / "task_agreement.csv", index=False)
    between = between_runs(runs, list(results), args.n_boot, args.seed)
    if not between.empty:
        between.to_csv(args.out_dir / "between_runs.csv", index=False)
    report = _report(results, ratings, running, between)
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
