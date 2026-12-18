import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt

from perceptsent import plates, serving_setup
from perceptsent.fidelity import PER_IMAGE
from test_analysis import (
    BR,
    NON_BR,
    load_script,
    make_annotations,
    make_ratings,
    scores_of,
    serving_runs,
    word_encoder,
    write_jsonl,
    write_text_run,
)

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "outputs" / "analysis"


def drawn(path: Path) -> bool:
    return path.with_suffix(".pdf").stat().st_size > 1000 and path.with_suffix(".png").stat().st_size > 1000


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def analyses():
    if not (ANALYSIS / "human_groups" / "summary.json").exists():
        pytest.skip("the analyses have not been run")
    return {
        "human_groups": plates.read_json(ANALYSIS / "human_groups" / "summary.json"),
        "tags_form": pd.read_csv(ANALYSIS / "human_groups" / "tags_form.csv"),
        "per_image": plates.read_json(ANALYSIS / "per_image" / "summary.json"),
        "contrasts": pd.read_csv(ANALYSIS / "per_image" / "contrasts.csv"),
        "perceptions": plates.read_json(ANALYSIS / "perceptions" / "summary.json"),
        "tag_shares": pd.read_csv(ANALYSIS / "perceptions" / "tag_shares.csv"),
    }


def test_every_plate_of_the_committed_analyses_is_drawn(tmp_path, analyses):
    calls = {
        "group_labels": lambda p: plates.group_labels(analyses["human_groups"], p),
        "sentiment_gap": lambda p: plates.sentiment_gap(analyses["human_groups"], p),
        "tag_gaps": lambda p: plates.tag_gaps(analyses["tags_form"], p),
        "label_mix": lambda p: plates.label_mix(analyses["per_image"], p),
        "variance_shares": lambda p: plates.variance_shares(analyses["per_image"], p),
        "persona_contrasts": lambda p: plates.persona_contrasts(analyses["contrasts"], p),
        "tag_levels": lambda p: plates.tag_levels(analyses["perceptions"], p),
        "tag_shares": lambda p: plates.tag_shares(analyses["tag_shares"], p),
    }
    for name, call in calls.items():
        call(tmp_path / name)
        assert drawn(tmp_path / name), name


def test_the_sentiment_gap_plate_draws_both_intervals_on_every_row(tmp_path, analyses):
    fig = plates.sentiment_gap(analyses["human_groups"], tmp_path / "gap")
    axis = fig.axes[0]
    labels = [text.get_text() for text in axis.texts]
    assert "At least two ratings per group" in labels and "One rating from one group" in labels
    rows = [label for label in labels if label.split("   ")[0].startswith(("+", "−"))]
    bands = [line for line in axis.lines if line.get_color() == plates.GREEN]
    assert len(rows) == len(bands) == 8
    assert drawn(tmp_path / "gap")


def test_a_redrawn_plate_has_the_same_bytes(tmp_path, analyses):
    plates.group_labels(analyses["human_groups"], tmp_path / "first")
    plates.group_labels(analyses["human_groups"], tmp_path / "second")
    assert (tmp_path / "first.pdf").read_bytes() == (tmp_path / "second.pdf").read_bytes()
    assert (tmp_path / "first.png").read_bytes() == (tmp_path / "second.png").read_bytes()


def fidelity_run(tmp_path: Path) -> Path:
    spec = importlib.util.spec_from_file_location("analyze_fidelity", ROOT / "scripts" / "analyze_fidelity.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    ratings = make_ratings(br_shift=1, br_tag="Colors")
    run_dir = tmp_path / "arm"
    run_dir.mkdir()
    br = make_annotations(scores_of(ratings, BR), "nat-br", ("Nature", "Colors"), probs=True)
    cp = make_annotations(scores_of(ratings, NON_BR), "nat-cp", ("Nature",), probs=True)
    write_jsonl(run_dir / "br.jsonl", br, {"nationality": "Brazilian"})
    write_jsonl(run_dir / "cp.jsonl", cp, {"nationality": "American"})
    (run_dir / "annotations_nationality.jsonl").write_text(
        (run_dir / "br.jsonl").read_text() + (run_dir / "cp.jsonl").read_text())
    none = make_annotations(scores_of(ratings, NON_BR), "np_r01", ("Nature",), probs=True)
    write_jsonl(run_dir / "annotations_no_persona_no_think.jsonl", none, {})
    personas = script.persona_groups(ROOT / "data" / "personas" / "nationality.jsonl")
    result = script.analyse_run(run_dir, ratings, personas, 50, 1)
    target = tmp_path / "fidelity" / "arm"
    script.write_run(target, "arm", result)
    return target


def test_the_fidelity_plates_draw_a_nationality_run(tmp_path):
    run = fidelity_run(tmp_path)
    plates.fidelity_closeness(run, tmp_path / "closeness")
    plates.fidelity_difference(run, tmp_path / "difference")
    assert drawn(tmp_path / "closeness") and drawn(tmp_path / "difference")


def test_the_fidelity_plates_set_the_runs_side_by_side(tmp_path):
    first = fidelity_run(tmp_path)
    second = first.with_name("second")
    shutil.copytree(first, second)
    summary = json.loads((second / "summary.json").read_text())
    (second / "summary.json").write_text(json.dumps({**summary, "model": "google/gemma-4-E4B-it"}))
    runs = plates.fidelity_runs(first.parent)
    assert [run.name for run in runs] == ["second", "arm"]
    assert [plates.run_model(run) for run in runs] == ["Gemma-4-E4B", "arm"]
    calls = {
        "closeness": lambda p: plates.fidelity_models_closeness(runs, p),
        "raters": lambda p: plates.fidelity_models_closeness(runs, p, level=PER_IMAGE),
        "difference": lambda p: plates.fidelity_models_difference(runs, p),
        "sentiment": lambda p: plates.fidelity_models_sentiment(runs, p),
        "labels": lambda p: plates.fidelity_models_labels(runs, p),
        "generated": lambda p: plates.fidelity_models_labels(runs, p, source="generated"),
        "pfs": lambda p: plates.fidelity_models_pfs(runs, p),
        "cells": lambda p: plates.fidelity_models_cells(runs, p),
    }
    for name, call in calls.items():
        call(tmp_path / name)
        assert drawn(tmp_path / name), name


def test_the_text_plates_set_the_runs_side_by_side(tmp_path):
    script = load_script("analyze_texts")
    personas = script.persona_groups(ROOT / "data" / "personas" / "nationality.jsonl")
    for name in ("first", "second"):
        write_text_run(tmp_path / "runs" / name)
        result = script.analyse_run(
            tmp_path / "runs" / name, personas, {"words": word_encoder}, None, 20, 1)
        script.write_run(tmp_path / "texts" / name, name, result)
    runs = plates.text_runs(tmp_path / "texts")
    assert [run.name for run in runs] == ["first", "second"]
    fig = plates.text_similarity(runs, tmp_path / "similarity")
    assert [ax.get_title() for ax in fig.axes] == ["Label", "Tags", "Caption", "Justification"]
    plates.text_language(runs, tmp_path / "language")
    assert drawn(tmp_path / "similarity") and drawn(tmp_path / "language")


def test_the_serving_setup_plate_leaves_out_the_arms_still_running(tmp_path):
    arms, images = serving_runs(tmp_path)
    table = serving_setup.arm_table(arms, images, n_boot=50)
    table.to_csv(tmp_path / "arms.csv", index=False)
    summary = {"n_images": len(images),
               "human": serving_setup.label_measures(make_ratings(n_images=10), n_boot=50)}
    fig = plates.serving_setup(pd.read_csv(tmp_path / "arms.csv"), summary, tmp_path / "serving")
    labels = [text.get_text() for text in fig.axes[0].texts]
    assert "Reasoning" in labels and "da Silva et al. (2026a)" in labels
    assert "Temperature 0" not in labels and "Qwen3-VL-8B" in labels
    assert any(text.startswith("80% extreme, 80% with no persona") for text in labels)
    assert drawn(tmp_path / "serving")


def test_the_label_plates_share_one_likert_palette_with_readable_labels(analyses):
    from matplotlib.colors import to_hex
    from matplotlib.patches import Rectangle

    order = ("Negative", "SlightlyNegative", "Neutral", "SlightlyPositive", "Positive")
    assert [plates.label_colors()[name] for name in order] == [
        "#c0362c", "#ee9a8a", "#e8e8e8", "#8db6de", "#1f4e8c"]
    fig = plates.label_mix(analyses["per_image"])
    ax = fig.axes[0]
    bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
    assert {to_hex(bar.get_facecolor()) for bar in bars} == set(plates.LIKERT_COLORS.values())
    assert all(to_hex(bar.get_edgecolor()) == plates.PAPER and bar.get_linewidth() > 0
               for bar in bars)
    legend = [to_hex(handle.get_facecolor()) for handle in ax.get_legend().get_patches()]
    assert legend == [plates.LIKERT_COLORS[name] for name in order]
    inside = {text.get_text(): to_hex(text.get_color()) for text in ax.texts
              if text.get_text().endswith("%")}
    assert set(inside.values()) == {"#ffffff", "#222222"}


def test_the_contrasts_plate_rules_its_rows_and_greys_the_earlier_corpora(analyses):
    fig = plates.persona_contrasts(analyses["contrasts"])
    ax = fig.axes[0]
    rows = analyses["contrasts"]["contrast"].nunique()
    rules = [line for line in ax.lines if line.get_color() == plates.RULE]
    assert sorted(line.get_ydata()[0] for line in rules) == [row + 0.5 for row in range(rows - 1)]
    legends = [child for child in ax.get_children() if child.__class__.__name__ == "Legend"]
    assert [legend.get_title().get_text() for legend in legends] == ["", ""]
    models, earlier = sorted(legends, key=lambda legend: len(legend.get_texts()), reverse=True)
    assert [text.get_text() for text in earlier.get_texts()] == [
        "Qwen3-VL-8B (da Silva et al., 2026a)", "Gemma-4-E4B (da Silva et al., 2026b)"]
    assert all(handle.get_markerfacecolor() == plates.PAPER for handle in earlier.legend_handles)
    names = [text.get_text() for text in models.get_texts()]
    assert names == ["Qwen3-VL-8B, 1,000 urban scenes", "Gemma-4-E4B, 1,000 urban scenes",
                     "Gemma-4-31B, 1,000 urban scenes", "Qwen3.8-27B, 1,000 urban scenes"]
    assert [handle.get_markerfacecolor() for handle in models.legend_handles] == list(
        plates.MODEL_COLORS)
    shapes = [handle.get_marker() for handle in models.legend_handles]
    assert shapes == list(plates.MARKERS[:4])
    assert [handle.get_marker() for handle in earlier.legend_handles] == shapes[:2]


def test_the_fidelity_plate_rules_every_row_of_its_three_panels(tmp_path):
    first = fidelity_run(tmp_path)
    fig = plates.fidelity_models_sentiment(plates.fidelity_runs(first.parent))
    for ax in fig.axes:
        rules = [line for line in ax.lines if line.get_color() == plates.RULE]
        assert [line.get_ydata()[0] for line in rules] == [0.5]
    assert [len(legend.get_texts()) for legend in fig.legends] == [3, 2, 2]
    sizes = {text.get_fontsize() for legend in fig.legends for text in legend.get_texts()}
    assert sizes == {plates.LEGEND_SIZE} and plates.LEGEND_SIZE >= 7


def test_every_group_of_a_stacked_plate_sits_in_a_frame_with_its_title_on_the_edge():
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update(plates.STYLE)
    even = dict.fromkeys(("Negative", "SlightlyNegative", "Neutral", "SlightlyPositive", "Positive"), 0.2)
    rows = [("People", even, True), ("First model", None, False), ("Persona", even, False),
            ("No persona", even, False), ("Second model", None, False), ("Persona", even, False)]
    fig, ax = plt.subplots(figsize=(plates.WIDTH, 2))
    plates.stacked_labels(ax, rows, right=0.87)
    renderer = fig.canvas.get_renderer()
    frames = [patch.get_window_extent(renderer) for patch in ax.patches
              if isinstance(patch, FancyBboxPatch)]
    assert len(frames) == 3
    assert not any(first.overlaps(second) for index, first in enumerate(frames)
                   for second in frames[index + 1:])
    titles = {text.get_text(): text.get_window_extent(renderer) for text in ax.texts
              if text.get_bbox_patch() is not None}
    assert list(titles) == ["First model", "Second model"]
    for title, frame in zip(titles.values(), frames[1:], strict=True):
        assert title.y0 < frame.y1 < title.y1 and frame.x0 < title.x0
    edges = [text.get_window_extent(renderer) for text in ax.texts
             if text.get_text() in ("People", "Persona", "No persona")
             or text.get_text().endswith("extreme")]
    assert len(edges) == 8
    assert all(frames[0].x0 < box.x0 and box.x1 < frames[0].x1 for box in edges)


def test_the_label_plate_frames_the_earlier_and_the_new_annotations_under_their_raters(analyses):
    from matplotlib.patches import FancyBboxPatch

    fig = plates.label_mix(analyses["per_image"])
    ax = fig.axes[0]
    assert len([patch for patch in ax.patches if isinstance(patch, FancyBboxPatch)]) == 2
    titles = [text.get_text() for text in ax.texts if text.get_bbox_patch() is not None]
    assert titles == ["Earlier annotations, 50 urban scenes", "New annotations, 1,000 urban scenes"]
    names = [text for text in ax.texts if text.get_ha() == "right"]
    labels = [text.get_text() for text in sorted(names, key=lambda text: text.get_position()[1])]
    assert labels == ["Human raters", "Qwen3-VL-8B", "(da Silva et al., 2026a)", "Gemma-4-E4B",
                      "(da Silva et al., 2026b)", "Human raters", "Qwen3-VL-8B", "Gemma-4-E4B",
                      "Gemma-4-31B", "Qwen3.8-27B"]
    notes = [text.get_text() for text in ax.texts if text.get_text().endswith("extreme")]
    assert len(notes) == 8 and notes[1] == "77% extreme"
    inside = [text for text in ax.texts if text.get_text().endswith("%")]
    assert all(float(text.get_text().rstrip("%")) >= 7 for text in inside)
    renderer = fig.canvas.get_renderer()
    bars = [patch.get_window_extent(renderer) for patch in ax.patches
            if not isinstance(patch, FancyBboxPatch)]
    for text in inside:
        box = text.get_window_extent(renderer)
        assert any(bar.x0 <= box.x0 and box.x1 <= bar.x1 and bar.y0 < box.y0 and box.y1 < bar.y1
                   for bar in bars), text.get_text()


def test_the_one_column_plates_print_their_text_at_the_same_sizes(analyses):
    variance = plates.variance_shares(analyses["per_image"]).axes[0]
    labels = plates.label_mix(analyses["per_image"]).axes[0]
    contrasts = plates.persona_contrasts(analyses["contrasts"])
    assert contrasts.get_figwidth() == plates.COLUMN
    assert labels.figure.get_figwidth() == variance.figure.get_figwidth() == plates.COLUMN

    def size(ax, word):
        return next(text.get_fontsize() for text in ax.texts if text.get_text() == word)

    assert size(variance, "Gemma-4-31B") == size(labels, "Gemma-4-31B") == 5.6
    assert {tick.get_fontsize() for tick in contrasts.axes[0].get_yticklabels()} == {5.6}
    assert size(variance, "(da Silva et al., 2026a)") == size(labels, "(da Silva et al., 2026a)")
    assert size(variance, "89%") == size(labels, "43%") == 5.0
    legends = [variance.get_legend(), labels.get_legend(),
               *[child for child in contrasts.axes[0].get_children()
                 if child.__class__.__name__ == "Legend"]]
    assert {text.get_fontsize() for legend in legends for text in legend.get_texts()} == {5.0}


def test_the_variance_plate_prints_the_measures_of_every_run_beside_its_bar(analyses):
    from matplotlib.colors import to_hex
    from matplotlib.patches import FancyBboxPatch, Rectangle

    summary = analyses["per_image"]
    fig = plates.variance_shares(summary)
    ax = fig.axes[0]
    assert fig.get_figwidth() == plates.COLUMN
    assert len([patch for patch in ax.patches if isinstance(patch, FancyBboxPatch)]) == 2
    titles = [text.get_text() for text in ax.texts if text.get_bbox_patch() is not None]
    assert titles == ["Earlier annotations, 50 urban scenes", "New annotations, 1,000 urban scenes"]
    names = sorted((text for text in ax.texts if text.get_ha() == "right"),
                   key=lambda text: text.get_position()[1])
    assert [text.get_text() for text in names] == [
        "Human raters", "Qwen3-VL-8B", "(da Silva et al., 2026a)", "Gemma-4-E4B",
        "(da Silva et al., 2026b)", "Human raters", "Qwen3-VL-8B", "Gemma-4-E4B", "Gemma-4-31B",
        "Qwen3.8-27B"]
    shown = [text.get_text() for text in ax.texts]
    heads = ("Share of the label variance", "Persona", "ε²", "Modal\nratio",
             "Sentiment\nvariance", "Across personas", "Within a persona")
    assert all(shown.count(head) == 1 for head in heads)
    for run, result in summary.items():
        values = (f"{100 * result['variance']['share']['profile']:.1f}%",
                  f"{result['kruskal_wallis']['effect_size']:.4f}",
                  f"{result['convergence']['modal_ratio']:.3f}",
                  f"{result['convergence']['sentiment_variance']:.3f}")
        assert all(value in shown for value in values), run
    assert shown.count("–") == 8
    rows = {}
    for bar in (patch for patch in ax.patches if isinstance(patch, Rectangle)):
        rows.setdefault(round(bar.get_y() + bar.get_height() / 2, 6), []).append(bar)
    assert len(rows) == len(summary) + 2
    assert len({round(max(bar.get_x() + bar.get_width() for bar in row), 6)
                for row in rows.values()}) == 1
    last = [to_hex(max(row, key=lambda bar: bar.get_x()).get_facecolor()) for row in rows.values()]
    assert last.count(plates.VARIANCE_COLORS["profile"]) == len(summary)
    assert last.count(plates.VARIANCE_COLORS["within_image"]) == 2
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "Image", "Repeats of one request", "Image × persona", "Persona", "Between raters"]


def test_new_runs_get_their_own_colours():
    colors = plates.run_colors(["qwen3-vl-8b_ollama", "a__bf16__t01__nothink", "b__4bit__t01__nothink"])
    assert colors["qwen3-vl-8b_ollama"] == plates.ORANGE
    assert len(set(colors.values())) == 3
    assert plates.run_name("a__bf16__t01__nothink") == "a, bf16, t01, nothink"
    assert plates.run_name("Qwen3_8-27B__4bit__t01__nothink") == "Qwen3.8-27B"
    assert plates.run_name("gemma-4-E4B-it__bf16__t01__nothink", 1000) == "Gemma-4-E4B, 1,000 urban scenes"
    assert plates.run_name("qwen3-vl-8b_ollama", 50) == "Qwen3-VL-8B (da Silva et al., 2026a)"
    assert plates.study_name("gemma-4-E4B_transformers") == "da Silva et al. (2026b)"
    assert plates.model_name("Qwen/Qwen3.8-27B") == "Qwen3.8-27B"
    assert plates.model_name("someone/New-Model") == "New-Model"


def test_numbers_carry_a_true_minus_sign():
    assert plates.signed(-0.025, 3) == "−0.025"
    assert plates.signed(0.35) == "+0.35"
    assert plates.axis_number(0.0) == "0"
    assert plates.percent(0.226) == "23%"
