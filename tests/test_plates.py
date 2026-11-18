import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt

from perceptsent import plates
from test_analysis import BR, NON_BR, make_annotations, make_ratings, scores_of, write_jsonl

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
    target.mkdir(parents=True)
    result["sentiment_closeness"].to_csv(target / "closeness_sentiment.csv", index=False)
    result["perception_closeness"].to_csv(target / "closeness_perceptions.csv", index=False)
    result["perception_gaps"].to_csv(target / "perception_gaps.csv", index=False)
    keys = ("names", "n_annotations", "sentiment_difference", "perception_difference")
    (target / "summary.json").write_text(json.dumps({key: result[key] for key in keys}))
    return target


def test_the_fidelity_plates_draw_a_nationality_run(tmp_path):
    run = fidelity_run(tmp_path)
    plates.fidelity_closeness(run, tmp_path / "closeness")
    plates.fidelity_difference(run, tmp_path / "difference")
    assert drawn(tmp_path / "closeness") and drawn(tmp_path / "difference")


def test_new_runs_get_their_own_colours():
    colors = plates.run_colors(["qwen3-vl-8b_ollama", "a__bf16__t01__nothink", "b__4bit__t01__nothink"])
    assert colors["qwen3-vl-8b_ollama"] == plates.ORANGE
    assert len(set(colors.values())) == 3
    assert plates.run_name("a__bf16__t01__nothink") == "a, bf16, t01, nothink"


def test_numbers_carry_a_true_minus_sign():
    assert plates.signed(-0.025, 3) == "−0.025"
    assert plates.signed(0.35) == "+0.35"
    assert plates.axis_number(0.0) == "0"
    assert plates.percent(0.226) == "23%"
