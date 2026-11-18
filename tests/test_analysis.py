"""The analysis side on synthetic data with known answers, plus the real split."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from perceptsent import fidelity, groups, human_groups, image_sets, per_image, perceptions, stats, tags
from perceptsent.data import SENTIMENT_ORDER, SENTIMENT_SCORE, rating_band
from perceptsent.groups import BR, NON_BR

ROOT = Path(__file__).resolve().parent.parent
LABEL_OF = {score: label for label, score in SENTIMENT_SCORE.items()}


# ── Synthetic data ────────────────────────────────────────────────────────────

def make_ratings(n_images=60, br_shift=0, br_tag=None, seed=0) -> pd.DataFrame:
    """Five ratings per image, alternating 3 BR + 2 non-BR and 2 BR + 3 non-BR.

    Non-BR raters give the image's base score; BR raters give it plus *br_shift*.
    Every rater tags "Nature"; BR raters also tag *br_tag* when given.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        base = int(rng.integers(-1, 2))
        n_br = 3 if i % 2 == 0 else 2
        for j in range(5):
            is_br = j < n_br
            score = int(np.clip(base + (br_shift if is_br else 0), -2, 2))
            tags_ = ["Nature"] + ([br_tag] if is_br and br_tag else [])
            rows.append({
                "assignment_id": f"a{i}_{j}",
                "worker_id": f"{'br' if is_br else 'non'}_{(i + j) % 7}",
                "image_id": f"img{i:03d}", "sentiment": LABEL_OF[score], "score": score,
                "scene": "Outdoor" if i % 3 else "Indoor",
                "perceptions": tuple(tags_), "group": BR if is_br else NON_BR,
            })
    return pd.DataFrame(rows)


def make_annotations(image_scores: dict[str, int], persona_id="p", tags_=("Nature",),
                     probs=False) -> pd.DataFrame:
    rows = []
    for image_id, score in image_scores.items():
        row = {"annotation_id": f"{persona_id}_{image_id}", "persona_id": persona_id,
               "image_id": image_id, "condition": "nationality",
               "sentiment": LABEL_OF[score], "score": score, "perceptions": tuple(tags_)}
        if probs:
            for label in SENTIMENT_ORDER:
                row[f"ps_{label}"] = 1.0 if label == LABEL_OF[score] else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# ── stats ─────────────────────────────────────────────────────────────────────

def test_nemd_known_values():
    one_hot = np.eye(5)
    assert stats.nemd(one_hot[0], one_hot[0]) == 0.0
    assert stats.nemd(one_hot[0], one_hot[4]) == pytest.approx(1.0)
    assert stats.nemd(one_hot[2], one_hot[3]) == pytest.approx(0.25)
    assert stats.nemd([0.5, 0, 0, 0, 0.5], one_hot[2]) == pytest.approx(0.5)


def test_score_distribution_and_expected_score():
    dist = stats.score_distribution([-2, -2, 0, 2])
    assert dist.tolist() == [0.5, 0, 0.25, 0, 0.25]
    assert stats.expected_score(dist) == pytest.approx(-0.5)


def test_benjamini_hochberg_matches_a_worked_example():
    adjusted = stats.benjamini_hochberg([0.01, 0.04, 0.03, np.nan, 0.20])
    assert adjusted[0] == pytest.approx(0.04)
    assert adjusted[1] == pytest.approx(0.04 * 4 / 3)
    assert adjusted[2] == pytest.approx(0.04 * 4 / 3)
    assert np.isnan(adjusted[3])
    assert adjusted[4] == pytest.approx(0.20)


def test_bootstrap_mean_brackets_the_mean():
    values = np.random.default_rng(1).normal(0.3, 1.0, 400)
    result = stats.bootstrap_mean(values, n_boot=500)
    assert result["lo"] < result["estimate"] < result["hi"]
    assert result["estimate"] == pytest.approx(values.mean())


# ── groups and image sets ─────────────────────────────────────────────────────

def test_hash_matches_md5_and_groups_are_assigned():
    assert groups.hash_assignment_id("group9_form8") == "41b88499c8b7c88ab09667b09c73b487"
    frame = pd.DataFrame({"assignment_id": ["x", "y"], "image_id": ["i", "i"]})
    labelled = groups.add_groups(frame, {"x"})
    assert labelled["group"].tolist() == [BR, NON_BR]


def test_wrong_split_is_detected():
    with pytest.raises(groups.GroupLabelError):
        groups.check_expected({**groups.EXPECTED, "br_tasks": 991})


def test_real_split_reproduces_the_known_counts():
    try:
        ratings = groups.load_grouped_ratings(check=False)
    except groups.GroupLabelError:
        pytest.skip("the BR task list is not available on this machine")
    assert groups.summarise(ratings) == groups.EXPECTED


def test_every_prefix_of_the_stratified_order_is_proportional():
    ids = [f"i{n:03d}" for n in range(300)]
    strata = pd.Series(["a"] * 200 + ["b"] * 80 + ["c"] * 20, index=ids)
    order = image_sets.stratified_order(ids, strata, seed=7)
    assert sorted(order) == ids
    assert order == image_sets.stratified_order(ids, strata, seed=7)
    for n in (30, 90, 150):
        counts = strata.loc[order[:n]].value_counts()
        assert abs(counts["a"] - n * 200 / 300) <= 1
        assert abs(counts["b"] - n * 80 / 300) <= 1
        assert abs(counts.get("c", 0) - n * 20 / 300) <= 1


def test_image_sets_are_nested_and_open_with_the_workshop_images():
    ratings = make_ratings(n_images=80)
    workshop = ["img000", "img001", "img002", "img003"]
    sets = image_sets.build_image_sets(ratings, workshop, sizes=(4, 20, 50), seed=3)
    assert sets["profiles_0004"] == workshop
    assert sets["profiles_0020"][:4] == workshop
    assert sets["profiles_0050"][:20] == sets["profiles_0020"]
    assert set(sets["profiles_0050"]) <= set(sets["fidelity"])
    assert len(sets["fidelity"]) == 80
    with pytest.raises(ValueError):
        image_sets.build_image_sets(ratings, workshop, sizes=(4, 500))


def test_committed_image_sets_are_consistent():
    folder = image_sets.IMAGE_SETS_DIR
    if not (folder / "manifest.json").exists():
        pytest.skip("image sets not built")
    lists = {p.stem: image_sets.read_image_ids(p) for p in folder.glob("*.txt")}
    assert len(lists["fidelity"]) == 3296
    assert lists["profiles_0300"][:50] == lists["profiles_0050"]
    assert lists["profiles_1000"][:300] == lists["profiles_0300"]
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, ids in lists.items():
        assert manifest["sets"][name]["sha256"] == image_sets.sha256_of_ids(ids)


def test_rating_band():
    assert [rating_band(x) for x in (-1.0, -0.6, 0.0, 0.59, 0.6, 2.0)] == [
        "negative", "negative", "middle", "middle", "positive", "positive"]


# ── tags ──────────────────────────────────────────────────────────────────────

def test_lexical_key_removes_spelling_only():
    assert tags.lexical_key("Lack of Maintenance (Negative)") == "lack of maintenance"
    assert tags.lexical_key("Animals(Positive)") == "animals"
    assert tags.lexical_key("Bad Weather") == tags.lexical_key("Bad weather")
    assert tags.lexical_key('"Closed"* environment') == "closed environment"
    assert tags.lexical_key("Corrosion / rust") == "corrosion/rust"
    # A parenthesis that is not a valence qualifier is part of the label.
    assert tags.lexical_key("Empty (lack of people/animals)") == "empty (lack of people/animals)"


def test_categories_by_basis():
    assert tags.categorise("Colors", {}) == ("Colors", "lexical")
    assert tags.categorise("Lack of maintenance", {}) == ("Lack of Maintenance", "lexical")
    assert tags.categorise("Animals(Positive)", {}) == ("Animals", "lexical")
    assert tags.categorise("Abandoned", {}) == ("Abandonment", "keyword")
    assert tags.categorise("Calm environment", {}) == ("Calm/Peaceful", "keyword")
    assert tags.categorise("Maintained", {}) == ("Cleanliness/Order", "semantic")
    assert tags.categorise("zzz qqq", {}) == (tags.OTHER, "unmapped")
    assert tags.categorise("Abandoned", {"abandoned": "Morbid"}) == ("Morbid", "override")
    long_option = 'It has positive and negative elements (please indicate which in "Comments")'
    assert tags.categorise(long_option, {}) == (tags.MIXED, "lexical")


def test_levels_and_rollup():
    assert tags.map_label("Calm environment", "form", {}) is None
    assert tags.map_label("Calm environment", "form_rollup", {}) == "Pleasant environment"
    assert tags.map_label("Urban environment", "form_rollup", {}) is None
    assert tags.map_label("Nature", "raw", {}) == "Nature"
    # Two labels of one annotation in the same category count once.
    assert tags.map_tags(["Calm", "Peaceful environment", "Nature"], "category", {}) == (
        "Calm/Peaceful", "Nature")
    with pytest.raises(ValueError):
        tags.map_label("Nature", "nonsense", {})


def test_every_rule_and_semantic_entry_names_a_known_category():
    assert {category for category, _ in tags.RULES} <= set(tags.CATEGORIES)
    assert set(tags.SEMANTIC.values()) <= set(tags.CATEGORIES)
    assert set(tags.ROLLUP) <= set(tags.EXTRA_CATEGORIES)
    assert set(tags.ROLLUP.values()) <= set(tags.FORM_OPTIONS)
    assert len(tags.FORM_OPTIONS) == 37


def test_overrides_file_is_validated(tmp_path):
    good = tmp_path / "good.csv"
    good.write_text("label,category\nAbandoned,Morbid\n")
    assert tags.load_overrides(good) == {"abandoned": "Morbid"}
    bad = tmp_path / "bad.csv"
    bad.write_text("label,category\nAbandoned,Not A Category\n")
    with pytest.raises(ValueError):
        tags.load_overrides(bad)


# ── human groups ──────────────────────────────────────────────────────────────

def test_a_constant_shift_between_groups_is_recovered():
    ratings = make_ratings(br_shift=1)
    result = human_groups.gap_summary(ratings, ratings["score"].to_numpy(float), n_boot=300)
    assert 0.6 < result["gap"] <= 1.0          # clipping at the scale end trims a few
    assert result["ci_images"][0] > 0.5 and result["ci_annotators"][0] > 0.4


def test_no_shift_gives_no_gap_and_no_heterogeneity():
    ratings = make_ratings(br_shift=0)
    analysis = human_groups.sentiment_analysis(ratings, n_boot=200)
    assert analysis["gap"] == pytest.approx(0.0)
    assert analysis["nemd_between_groups"] == pytest.approx(0.0)
    assert analysis["heterogeneity"]["p_value"] > 0.05


def test_a_tag_only_one_group_uses_stands_out():
    ratings = make_ratings(br_tag="Colors")
    table = human_groups.tag_usage_by_group(ratings, "form", None, n_boot=200)
    colors = table.set_index("tag").loc["Colors"]
    assert colors["share_br"] == pytest.approx(1.0) and colors["share_non_br"] == 0.0
    assert colors["gap"] == pytest.approx(1.0)
    nature = table.set_index("tag").loc["Nature"]
    assert nature["gap"] == pytest.approx(0.0)
    pairs = human_groups.pair_agreement(ratings, "form", n_boot=200)
    assert pairs["same_group"] > pairs["cross_group"]


# ── per-image statistics ──────────────────────────────────────────────────────

def profile_frame(effect=-0.5, repeats=6, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(30):
        base = float(rng.integers(-1, 2))
        for gender in ("Female", "Male"):
            for economy in ("Low income", "High income"):
                for politics in ("Progressive", "Conservative"):
                    for personality in ("Analytical", "Empathetic", "Pragmatic"):
                        target = base + (effect if economy == "Low income" else 0.0)
                        for r in range(repeats):
                            score = int(np.floor(target)) + int(rng.random() < target - np.floor(target))
                            score = int(np.clip(score, -2, 2))
                            rows.append({
                                "image_id": f"img{i:02d}", "persona_id": f"{gender}{economy}{r}",
                                "profile": "|".join((gender, economy, politics, personality)),
                                "score": score, "sentiment": LABEL_OF[score],
                            })
    return pd.DataFrame(rows)


def test_contrasts_recover_a_planted_effect_and_nothing_else():
    table = per_image.attribute_contrasts(profile_frame(effect=-0.5), n_boot=200).set_index("contrast")
    low = table.loc["Low income minus High income"]
    assert low["estimate"] == pytest.approx(-0.5, abs=0.08) and low["hi"] < 0
    female = table.loc["Female minus Male"]
    assert abs(female["estimate"]) < 0.08 and female["lo"] < 0 < female["hi"]


def test_variance_components_add_up():
    frame = profile_frame()
    parts = per_image.variance_components(frame)
    assert sum(parts["variance"].values()) == pytest.approx(parts["total_variance"])
    assert parts["total_variance"] == pytest.approx(frame["score"].var(ddof=0), rel=1e-6)
    assert parts["share"]["image"] > parts["share"]["profile"] > 0
    assert parts["source"] == "samples"


def test_label_probabilities_replace_repeats():
    frame = profile_frame(repeats=1)
    half = np.array([0.0, 0.0, 0.5, 0.5, 0.0])
    for label, p in zip(SENTIMENT_ORDER, half):
        frame[f"ps_{label}"] = p
    cells = per_image.cell_table(frame)
    assert cells["source"].iloc[0] == "label_probs"
    assert cells["mean"].iloc[0] == pytest.approx(0.5) and cells["var"].iloc[0] == pytest.approx(0.25)
    assert per_image.repeat_agreement(frame) == {"agreement": pytest.approx(0.5), "source": "label_probs"}
    assert per_image.label_shares(frame)["neutral"] == pytest.approx(0.5)


def test_repeat_agreement_from_samples():
    frame = pd.DataFrame({
        "image_id": ["a"] * 4, "profile": ["p"] * 4,
        "sentiment": ["Neutral", "Neutral", "Neutral", "Positive"], "score": [0, 0, 0, 2],
    })
    assert per_image.repeat_agreement(frame)["agreement"] == pytest.approx(0.5)   # 3 of 6 pairs


def test_human_variance_split_is_unbiased_for_pure_noise():
    rng = np.random.default_rng(3)
    ratings = pd.DataFrame({
        "image_id": np.repeat(np.arange(800), 5), "score": rng.integers(-2, 3, 4000),
    })
    assert per_image.human_variance_components(ratings)["share"]["image"] < 0.05
    assert per_image.tied_majority(ratings)["n_images"] == 800


def test_matched_budget_prefers_the_side_closer_to_people():
    ratings = make_ratings(n_images=20)
    truth = ratings.groupby("image_id")["score"].first().to_dict()
    persona = pd.concat([make_annotations(truth, f"p{k}") for k in range(8)])
    wrong = {image: int(np.clip(score + 2, -2, 2)) for image, score in truth.items()}
    no_persona = pd.concat([make_annotations(wrong, f"np{k}") for k in range(3)])
    result = per_image.matched_budget(persona, no_persona, ratings, n_draws=20)
    assert result["annotations_per_image"] == 3
    assert result["nemd_persona"] == pytest.approx(0.0)
    assert result["difference"] < 0


# ── perceptions ───────────────────────────────────────────────────────────────

def test_perception_measures_on_identical_and_disjoint_tags():
    ratings = make_ratings(n_images=20)
    space = perceptions.tag_space(ratings, "raw")
    same = make_annotations({i: 0 for i in ratings["image_id"].unique()}, tags_=("Nature",))
    other = make_annotations({i: 0 for i in ratings["image_id"].unique()}, tags_=("Abandoned",))
    assert perceptions.vocabulary_coverage(same["perceptions"], "raw", space)["share"] == 1.0
    assert perceptions.vocabulary_coverage(other["perceptions"], "raw", space)["share"] == 0.0
    assert perceptions.image_agreement(same, ratings, "raw", space, 100)["estimate"] == pytest.approx(1.0)
    assert perceptions.image_agreement(other, ratings, "raw", space, 100)["estimate"] == 0.0
    assert perceptions.human_agreement(ratings, "raw", space, 100)["estimate"] == pytest.approx(1.0)
    # A paraphrase counts only once it is mapped.
    calm = make_annotations({"img000": 0}, tags_=("Calm environment",))
    form = perceptions.tag_space(ratings, "form")
    assert perceptions.vocabulary_coverage(calm["perceptions"], "form", form)["share"] == 0.0
    assert perceptions.vocabulary_coverage(calm["perceptions"], "form_rollup", form)["share"] == 1.0


def test_position_share_counts_listed_labels_only():
    order = [f"label{i}" for i in range(20)]
    uses = pd.Series([("label0", "label1"), ("label15", "not listed")])
    result = perceptions.position_share(uses, order, fraction=0.1)
    assert result == {"share": pytest.approx(2 / 3), "n_listed_uses": 3, "first_n_labels": 2}


# ── fidelity ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model_ci, human_ci, outcome", [
    ((-0.02, 0.03), (-0.05, 0.01), "reproduced"),
    ((0.20, 0.30), (-0.05, 0.01), "amplified"),      # a gap people do not have
    ((-0.01, 0.02), (0.10, 0.14), "flattened"),      # a real gap erased
    ((0.03, 0.05), (0.10, 0.14), "flattened"),
    ((0.30, 0.40), (0.10, 0.14), "amplified"),
    ((-0.30, -0.20), (0.10, 0.14), "reversed"),
    ((-0.05, -0.03), (-0.14, -0.10), "flattened"),
    ((-0.40, -0.30), (-0.14, -0.10), "amplified"),
])
def test_gap_outcomes(model_ci, human_ci, outcome):
    assert fidelity.classify_gap(model_ci, human_ci) == outcome


def test_adaptability():
    assert fidelity.adaptability(0.02, 0.04) == {"ratio": pytest.approx(0.5), "adaptability": pytest.approx(0.5)}
    assert fidelity.adaptability(0.08, 0.04)["adaptability"] == pytest.approx(0.5)
    assert np.isnan(fidelity.adaptability(0.08, 0.0)["adaptability"])


def scores_of(ratings: pd.DataFrame, group: str) -> dict[str, int]:
    sub = ratings[ratings["group"] == group]
    return sub.groupby("image_id")["score"].first().to_dict()


def test_faithful_personas_are_close_and_reproduce_the_gap():
    ratings = make_ratings(br_shift=1)
    br = fidelity.model_distributions(make_annotations(scores_of(ratings, BR), "nat-br", probs=True))
    cp = fidelity.model_distributions(make_annotations(scores_of(ratings, NON_BR), "nat-cp", probs=True))
    table = fidelity.closeness_table({"BR persona": br, "counterpart": cp}, ratings, n_boot=200)
    table = table.set_index(["condition", "group"])["closeness"]
    assert table["BR persona", BR] == pytest.approx(1.0)
    assert table["counterpart", NON_BR] == pytest.approx(1.0)
    assert table["BR persona", NON_BR] < 0.9          # the wrong group is farther
    difference = fidelity.sentiment_difference(br, cp, ratings, n_boot=200)
    assert difference["outcome"] == "reproduced"
    assert difference["model_gap"] == pytest.approx(difference["human_gap"])
    assert difference["adaptability"] == pytest.approx(1.0)


def test_personas_that_ignore_nationality_flatten_a_real_gap():
    ratings = make_ratings(br_shift=1)
    same = fidelity.model_distributions(make_annotations(scores_of(ratings, NON_BR), "x"))
    difference = fidelity.sentiment_difference(same, same, ratings, n_boot=200)
    assert difference["model_gap"] == 0.0 and difference["outcome"] == "flattened"
    assert difference["share_of_images_model_gap_nonzero"] == 0.0


def test_personas_that_invent_a_gap_amplify():
    ratings = make_ratings(br_shift=0)
    base = scores_of(ratings, NON_BR)
    shifted = {image: int(np.clip(score + 1, -2, 2)) for image, score in base.items()}
    br = fidelity.model_distributions(make_annotations(shifted, "nat-br"))
    cp = fidelity.model_distributions(make_annotations(base, "nat-cp"))
    assert fidelity.sentiment_difference(br, cp, ratings, n_boot=200)["outcome"] == "amplified"


def test_perception_difference_reads_direction_and_size():
    ratings = make_ratings(br_tag="Colors")
    images = {image: 0 for image in ratings["image_id"].unique()}
    br = make_annotations(images, "nat-br", tags_=("Nature", "Colors"))
    cp = make_annotations(images, "nat-cp", tags_=("Nature",))
    faithful = fidelity.perception_difference(br, cp, ratings, n_boot=100)
    assert faithful["direction"] == pytest.approx(1.0) and faithful["size"] == pytest.approx(1.0)
    flat = fidelity.perception_difference(cp, cp, ratings, n_boot=100)
    assert flat["size"] == pytest.approx(0.0)
    close = fidelity.perception_closeness({"BR persona": br, "counterpart": cp}, ratings, n_boot=100)
    close = close.set_index(["condition", "group"])["similarity"]
    assert close["BR persona", BR] == pytest.approx(1.0)
    assert close["counterpart", BR] < close["BR persona", BR]


# ── the scripts, end to end on a synthetic run ───────────────────────────────

def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, frame: pd.DataFrame, demographics: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for _, row in frame.iterrows():
            fh.write(json.dumps({
                "annotation_id": row["annotation_id"], "persona_id": row["persona_id"],
                "image_id": row["image_id"], "condition": row["condition"],
                "raw_demographics": demographics, "predicted_sentiment": row["sentiment"],
                "predicted_perceptions": list(row["perceptions"]), "parse_retries": 0,
                "label_probs_sampled": {label: row[f"ps_{label}"] for label in SENTIMENT_ORDER},
            }) + "\n")


def test_fidelity_script_on_a_synthetic_run(tmp_path):
    script = load_script("analyze_fidelity")
    ratings = make_ratings(br_shift=1, br_tag="Colors")
    run_dir = tmp_path / "arm"
    run_dir.mkdir()
    br = make_annotations(scores_of(ratings, BR), "nat-br", ("Nature", "Colors"), probs=True)
    cp = make_annotations(scores_of(ratings, NON_BR), "nat-cp", ("Nature",), probs=True)
    with open(run_dir / "annotations_nationality.jsonl", "w") as fh:
        pass
    write_jsonl(run_dir / "nat_br.jsonl", br, {"nationality": "Brazilian"})
    write_jsonl(run_dir / "nat_cp.jsonl", cp, {"nationality": "American"})
    (run_dir / "annotations_nationality.jsonl").write_text(
        (run_dir / "nat_br.jsonl").read_text() + (run_dir / "nat_cp.jsonl").read_text())
    none = make_annotations(scores_of(ratings, NON_BR), "np_r01", ("Nature",), probs=True)
    write_jsonl(run_dir / "annotations_no_persona_no_think.jsonl", none, {})

    personas = script.persona_groups(ROOT / "data" / "personas" / "nationality.jsonl")
    result = script.analyse_run(run_dir, ratings, personas, 100, 1)
    assert result["names"] == {BR: "Brazilian persona", NON_BR: "American persona"}
    assert result["sentiment_difference"]["outcome"] == "reproduced"
    assert result["perception_difference"]["size"] == pytest.approx(1.0)
    report = script._report("arm", result)
    assert "Brazilian persona" in report and "no persona" in report and "reproduced" in report
    assert script.analyse_run(tmp_path, ratings, personas, 10, 1) is None      # no such files
