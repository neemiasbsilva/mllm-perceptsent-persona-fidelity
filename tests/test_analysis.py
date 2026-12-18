import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annotator.nodes.label_scoring import ANSWER_PREFIX
from perceptsent import (
    corpus,
    fidelity,
    groups,
    human_groups,
    image_sets,
    per_image,
    perceptions,
    population,
    serving_setup,
    stats,
    tags,
    texts,
)
from perceptsent.data import ROOT as DATA_ROOT
from perceptsent.data import SENTIMENT_ORDER, SENTIMENT_SCORE, rating_band, repo_path
from perceptsent.groups import BR, NON_BR

ROOT = Path(__file__).resolve().parent.parent
LABEL_OF = {score: label for label, score in SENTIMENT_SCORE.items()}


def make_ratings(n_images=60, br_shift=0, br_tag=None, seed=0) -> pd.DataFrame:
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


def test_nemd_known_values():
    one_hot = np.eye(5)
    assert stats.nemd(one_hot[0], one_hot[0]) == 0.0
    assert stats.nemd(one_hot[0], one_hot[4]) == pytest.approx(1.0)
    assert stats.nemd(one_hot[2], one_hot[3]) == pytest.approx(0.25)
    assert stats.nemd([0.5, 0, 0, 0, 0.5], one_hot[2]) == pytest.approx(0.5)


def test_nemd_by_row_matches_nemd():
    rng = np.random.default_rng(4)
    p, q = rng.dirichlet(np.ones(5), 6), rng.dirichlet(np.ones(5), 6)
    assert stats.nemd_rows(p, q) == pytest.approx([stats.nemd(a, b) for a, b in zip(p, q)])


def test_jaccard_overlap_of_tag_sets_and_of_tick_rates():
    assert stats.jaccard([1, 1, 0], [1, 0, 0]) == pytest.approx(0.5)
    assert stats.jaccard([1, 1, 0], [1, 1, 0]) == pytest.approx(1.0)
    assert stats.jaccard([1, 0, 0], [0, 1, 0]) == 0.0
    assert stats.jaccard([0, 0, 0], [0, 0, 0]) == 0.0
    assert stats.jaccard([0.5, 0.5], [1.0, 0.0]) == pytest.approx(1 / 3)
    rows = stats.jaccard_rows(np.array([[1.0, 1.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert rows.tolist() == [0.5, 0.0]


def test_rank_correlation_is_undefined_for_a_constant_series():
    assert stats.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert stats.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(stats.spearman([1, 1, 1], [1, 2, 3]))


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


def test_hash_matches_md5_and_groups_are_assigned():
    assert groups.hash_assignment_id("group9_form8") == "41b88499c8b7c88ab09667b09c73b487"
    frame = pd.DataFrame({"assignment_id": ["x", "y"], "image_id": ["i", "i"]})
    labelled = groups.add_groups(frame, {"x"})
    assert labelled["group"].tolist() == [BR, NON_BR]


def test_wrong_split_is_detected():
    with pytest.raises(groups.GroupLabelError):
        groups.check_expected({**groups.EXPECTED, "br_tasks": 991})


def test_real_split_reproduces_the_known_counts():
    assert groups.DEFAULT_HASHES_JSON.is_file()
    ratings = groups.load_grouped_ratings(hashes_json=groups.DEFAULT_HASHES_JSON, check=False)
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


def test_lexical_key_removes_spelling_only():
    assert tags.lexical_key("Lack of Maintenance (Negative)") == "lack of maintenance"
    assert tags.lexical_key("Animals(Positive)") == "animals"
    assert tags.lexical_key("Bad Weather") == tags.lexical_key("Bad weather")
    assert tags.lexical_key('"Closed"* environment') == "closed environment"
    assert tags.lexical_key("Corrosion / rust") == "corrosion/rust"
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


def test_a_constant_shift_between_groups_is_recovered():
    ratings = make_ratings(br_shift=1)
    result = human_groups.gap_summary(ratings, ratings["score"].to_numpy(float), n_boot=300)
    assert 0.6 < result["gap"] <= 1.0
    assert result["ci_images"][0] > 0.5 and result["ci_annotators"][0] > 0.4


def test_no_shift_gives_no_gap():
    ratings = make_ratings(br_shift=0)
    analysis = human_groups.sentiment_analysis(ratings, n_boot=200)
    assert analysis["gap"] == pytest.approx(0.0)
    assert analysis["nemd_between_groups"] == pytest.approx(0.0)
    assert 0.5 < analysis["images_kept_over_annotators"] <= 1.0


def test_an_image_whose_raters_of_a_group_are_not_drawn_leaves_the_resample():
    one_annotator_each = pd.DataFrame({
        "image_id": ["a", "a", "b", "b"], "group": [BR, NON_BR, BR, NON_BR],
        "worker_id": ["br", "non", "br", "non"], "score": [0, 1, 1, 0],
    })
    assert human_groups.images_kept_over_annotators(one_annotator_each, n_boot=50) == 1.0
    n = 40
    one_image_each = pd.DataFrame({
        "image_id": [f"img{i}" for i in range(n)] * 2,
        "group": [BR] * n + [NON_BR] * n,
        "worker_id": [f"br_{i}" for i in range(n)] + ["non"] * n,
        "score": [0] * (2 * n),
    })
    kept = human_groups.images_kept_over_annotators(one_image_each, n_boot=400)
    assert kept == pytest.approx(1 - (1 - 1 / n) ** n, abs=0.02)
    lo, hi = human_groups.gap_over_annotators(
        one_image_each, one_image_each["score"].to_numpy(float), n_boot=50)
    assert lo == hi == 0.0


def test_every_stratum_carries_the_interval_over_annotators():
    shifted = human_groups.sentiment_analysis(make_ratings(br_shift=1), n_boot=200)["by_stratum"]
    assert set(shifted) >= {"scene=Indoor", "scene=Outdoor"}
    for entry in shifted.values():
        low, high = entry["ci_annotators"]
        assert 0 < low <= entry["estimate"] <= high
    flat = human_groups.sentiment_analysis(make_ratings(br_shift=0), n_boot=200)["by_stratum"]
    assert all(entry["ci_annotators"] == pytest.approx([0.0, 0.0]) for entry in flat.values())


def test_shared_images_split_into_two_ratings_from_each_group_and_a_single_rating():
    ratings = make_ratings(n_images=20)
    lone = ratings["image_id"].isin([f"img{i:03d}" for i in (1, 3, 5)])
    second_br = lone & (ratings["group"] == BR) & ratings["assignment_id"].str.endswith("_1")
    ratings.loc[second_br, "group"] = NON_BR
    single = human_groups.single_rating_shared(ratings)
    two_each = human_groups.shared_ratings(ratings, 2)
    assert sorted(single["image_id"].unique()) == ["img001", "img003", "img005"]
    assert single.groupby("image_id")["group"].apply(lambda g: (g == BR).sum()).eq(1).all()
    assert set(single["image_id"]).isdisjoint(two_each["image_id"])
    assert len(single) + len(two_each) == len(human_groups.shared_ratings(ratings, 1))


def test_label_shares_carry_intervals_and_the_gap_between_the_groups():
    labels = human_groups.label_gaps(make_ratings(br_shift=1), n_boot=200)
    assert list(labels) == list(SENTIMENT_ORDER)
    for group in (BR, NON_BR):
        shares = [labels[label]["groups"][group]["share"] for label in SENTIMENT_ORDER]
        assert sum(shares) == pytest.approx(1.0)
    assert sum(entry["gap"] for entry in labels.values()) == pytest.approx(0.0)
    positive = labels["Positive"]
    assert positive["groups"][NON_BR]["share"] == 0.0
    assert positive["gap"] == pytest.approx(positive["groups"][BR]["share"])
    assert positive["ci_images"][0] > 0 and positive["ci_annotators"][0] > 0
    low, high = positive["groups"][BR]["ci_images"]
    assert low < positive["groups"][BR]["share"] < high
    flat = human_groups.sentiment_analysis(make_ratings(br_shift=0), n_boot=100)["by_label"]
    assert [entry["gap"] for entry in flat.values()] == pytest.approx([0.0] * 5)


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


def test_contrasts_are_also_read_on_the_share_of_extreme_labels():
    frame = profile_frame(effect=0.0, repeats=2)
    frame["score"] = np.where(frame["profile"].str.contains("Low income"), 2, 1)
    frame["sentiment"] = frame["score"].map(LABEL_OF)
    table = per_image.attribute_contrasts(
        frame, n_boot=100, measure=per_image.EXTREME_SHARE).set_index("contrast")
    assert table.loc["Low income minus High income", "estimate"] == pytest.approx(1.0)
    assert table.loc["Female minus Male", "estimate"] == pytest.approx(0.0)
    rating = per_image.attribute_contrasts(frame, n_boot=100).set_index("contrast")
    assert rating.loc["Low income minus High income", "estimate"] == pytest.approx(1.0)
    for label, share in zip(SENTIMENT_ORDER, (0.25, 0.0, 0.0, 0.5, 0.25)):
        frame[f"ps_{label}"] = share
    assert per_image.cell_table(frame)["extreme"].to_numpy() == pytest.approx(0.5)
    scored = per_image.attribute_contrasts(frame, n_boot=100, measure=per_image.EXTREME_SHARE)
    assert scored["estimate"].to_numpy() == pytest.approx(0.0)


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
    assert per_image.repeat_agreement(frame)["agreement"] == pytest.approx(0.5)


def test_convergence_within_a_persona_reads_the_modal_label_and_the_variance():
    frame = pd.DataFrame({
        "image_id": ["a"] * 4 + ["b"] * 2, "profile": ["p"] * 6,
        "sentiment": ["Neutral", "Neutral", "Neutral", "Positive", "Negative", "Negative"],
        "score": [0, 0, 0, 2, -2, -2],
    })
    sampled = per_image.within_persona_convergence(frame)
    assert sampled["modal_ratio"] == pytest.approx((0.75 + 1.0) / 2)
    assert sampled["modal_ratio_median"] == pytest.approx(0.875)
    assert sampled["sentiment_variance"] == pytest.approx((1.0 + 0.0) / 2)
    assert sampled["n_groups"] == 2 and sampled["source"] == "samples"
    for label, share in zip(SENTIMENT_ORDER, (0.0, 0.0, 0.75, 0.0, 0.25)):
        frame[f"ps_{label}"] = share
    scored = per_image.within_persona_convergence(frame)
    assert scored["modal_ratio"] == pytest.approx(0.75)
    assert scored["sentiment_variance"] == pytest.approx(0.25 * 4 - 0.5**2)
    assert scored["n_groups"] == 6 and scored["source"] == "label_probs"


def test_kruskal_wallis_over_the_personas_grows_with_a_planted_effect():
    flat = per_image.kruskal_wallis_personas(profile_frame(effect=0.0))
    planted = per_image.kruskal_wallis_personas(profile_frame(effect=-0.5))
    assert flat["df"] == planted["df"] == 23 and flat["n"] == 30 * 24 * 6
    assert planted["h"] > flat["h"] and planted["p"] < 1e-6 < flat["p"]
    assert planted["effect_size"] == pytest.approx(
        (planted["h"] - 23) / (planted["n"] - 24))
    assert planted["effect_size"] > 0.02 > abs(flat["effect_size"])
    constant = profile_frame(effect=0.0, repeats=1).assign(score=0)
    assert np.isnan(per_image.kruskal_wallis_personas(constant)["effect_size"])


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


def test_the_personas_are_set_beside_no_persona_on_the_images_both_cover():
    persona = pd.concat([
        make_annotations({"a": 0, "b": 0, "c": 2}, "p1"),
        make_annotations({"a": 2, "b": 0, "c": 2}, "p2"),
    ])
    no_persona = make_annotations({"a": 0, "b": 0, "z": -2}, "bare")
    shift = per_image.persona_shift(persona, no_persona, n_boot=100)
    assert shift["n_images"] == 2 and shift["source"] == "samples"
    assert shift["extreme"]["persona"] == pytest.approx(0.25)
    assert shift["extreme"]["no_persona"] == pytest.approx(0.0)
    assert shift["extreme"]["difference"] == pytest.approx(0.25)
    assert shift["neutral"]["difference"] == pytest.approx(-0.25)
    assert shift["extreme"]["ci_images"][0] <= 0.25 <= shift["extreme"]["ci_images"][1]
    scored = per_image.persona_shift(
        make_annotations({"a": 2, "b": 0}, "p1", probs=True),
        make_annotations({"a": 0, "b": 0}, "bare", probs=True), n_boot=100)
    assert scored["source"] == "label_probs"
    assert scored["extreme"]["difference"] == pytest.approx(0.5)
    assert per_image.persona_shift(persona, make_annotations({"z": 0}, "bare")) == {"n_images": 0}


def test_two_models_are_set_side_by_side_on_the_images_both_answered_in_full():
    first = profile_frame(effect=-1.0, repeats=1)
    second = profile_frame(effect=0.0, repeats=1, seed=1)
    alike = per_image.between_models(first, first, n_boot=50)
    assert alike["n_images"] == 30 and alike["n_profiles"] == 24
    assert alike["same_label"]["estimate"] == pytest.approx(1.0)
    assert alike["profile_share"]["difference"] == pytest.approx(0.0)
    apart = per_image.between_models(first, second, n_boot=200)
    assert 0 < apart["same_label"]["estimate"] < 1
    lo, hi = apart["same_label"]["ci_images"]
    assert lo <= apart["same_label"]["estimate"] <= hi
    assert apart["profile_share"]["first"] == pytest.approx(
        per_image.variance_components(first)["share"]["profile"])
    assert apart["profile_share"]["second"] == pytest.approx(
        per_image.variance_components(second)["share"]["profile"])
    assert apart["profile_share"]["difference"] > 0 and apart["profile_share"]["ci_images"][0] > 0
    one_cell = (second["image_id"] == "img00") \
        & (second["profile"] == "Female|Low income|Progressive|Analytical")
    assert per_image.between_models(first, second[~one_cell], n_boot=10)["n_images"] == 29
    assert per_image.between_models(first, second.iloc[0:0], n_boot=10) \
        == {"n_images": 0, "n_profiles": 0}
    assert per_image.answers_once(first) and not per_image.answers_once(profile_frame(repeats=2))


def test_label_probabilities_are_set_beside_the_generated_labels_label_by_label():
    frame = make_annotations({"img000": 2, "img001": 2, "img002": 0, "img003": -1}, probs=True)
    agreeing = per_image.scored_against_generated(frame)
    assert agreeing["n_annotations"] == 4 and agreeing["largest_share_difference"] == 0.0
    assert agreeing["shares"]["scored"] == agreeing["shares"]["generated"]
    assert "lowest_mass" not in agreeing and "openings" not in agreeing
    frame.loc[frame["image_id"] == "img000", ["ps_Positive", "ps_SlightlyPositive"]] = [0.4, 0.6]
    frame["sampled_mass"] = [1.0, 0.99, 1.0, 1.0]
    frame["scored_opening"] = [False, True, True, True]
    drifting = per_image.scored_against_generated(frame)
    assert drifting["shares"]["scored"]["Positive"] == pytest.approx(0.35)
    assert drifting["shares"]["generated"]["Positive"] == pytest.approx(0.5)
    assert drifting["largest_share_difference"] == pytest.approx(0.15)
    assert drifting["lowest_mass"] == pytest.approx(0.99)
    assert drifting["openings"]["scored"] == {
        "n_annotations": 3, "share": 0.75, "generated_is_most_probable": 1.0, "expected": 1.0}
    assert drifting["openings"]["other"] == {
        "n_annotations": 1, "share": 0.25, "generated_is_most_probable": 0.0,
        "expected": pytest.approx(0.6)}
    frame["scored_opening"] = True
    unopened = per_image.scored_against_generated(frame)["openings"]["other"]
    assert unopened["n_annotations"] == 0 and unopened["expected"] is None


def test_label_probabilities_are_set_beside_the_repeats_of_the_same_requests():
    profile = "Female|Low income|Progressive|Analytical"
    repeated = pd.DataFrame({
        "image_id": ["a"] * 4 + ["b"] * 4, "profile": [profile] * 8,
        "score": [0, 0, 0, 2, -2, -2, -2, -2],
    })
    single = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "profile": [profile] * 3, "score": [0, -2, 1]})
    shares = ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (0.0, 0.0, 1.0), (0.25, 0.0, 0.0))
    for label, share in zip(SENTIMENT_ORDER, shares):
        single[f"ps_{label}"] = share
    same = per_image.probabilities_against_repeats(single, repeated, n_boot=50)
    assert same["n_pairs"] == 2 and same["n_images"] == 2 and same["n_repeats"] == 8
    assert same["same_most_frequent_label"] == 1.0
    assert same["largest_share_difference"] == pytest.approx(0.0)
    assert same["shares"]["scored"] == pytest.approx(same["shares"]["repeats"])
    assert same["modal_ratio"]["probabilities"] == pytest.approx(0.875)
    assert same["modal_ratio"]["repeats"] == pytest.approx(0.875)
    assert same["modal_ratio"]["difference"] == pytest.approx(0.0)
    assert same["modal_ratio"]["ci_images"] == pytest.approx([0.0, 0.0])
    assert same["sentiment_variance"]["probabilities"] == pytest.approx(0.375)
    assert same["sentiment_variance"]["repeats"] == pytest.approx(0.5)
    assert same["repeat_agreement"]["probabilities"] == pytest.approx(0.8125)
    assert same["repeat_agreement"]["repeats"] == pytest.approx(0.75)
    assert same["most_probable_label"]["probabilities"] == pytest.approx(0.875)
    assert same["most_probable_label"]["repeats"] == pytest.approx(0.875)
    assert same["variance"]["probabilities"] == pytest.approx(same["variance"]["repeats"])
    assert same["variance"]["repeats"]["image"] == pytest.approx(1.5625 / 1.9375)
    assert same["contrasts"] == {"probabilities": [], "repeats": []}
    assert same["hours"] == {"probabilities": None, "repeats": None}
    timed = per_image.probabilities_against_repeats(
        single.assign(seconds=[1800.0, 1800.0, 9.0]), repeated.assign(seconds=450.0), n_boot=50)
    assert timed["hours"] == {"probabilities": pytest.approx(1.0), "repeats": pytest.approx(1.0)}
    single.loc[single["image_id"] == "b", ["ps_Negative", "ps_Positive"]] = [0.0, 1.0]
    apart = per_image.probabilities_against_repeats(single, repeated, n_boot=50)
    assert apart["same_most_frequent_label"] == 0.5
    assert apart["largest_share_difference"] == pytest.approx(0.5)
    assert apart["most_probable_label"]["probabilities"] == pytest.approx(0.875)
    assert apart["most_probable_label"]["repeats"] == pytest.approx(0.375)
    assert per_image.probabilities_against_repeats(single, repeated.iloc[0:0]) == {"n_pairs": 0}
    assert per_image.first_repeats(repeated, 3)["score"].tolist() == [0, 0, 0, -2, -2, -2]
    assert per_image.first_repeats(repeated, 9).equals(repeated)
    once = repeated.drop_duplicates(["image_id", "profile"])
    assert per_image.probabilities_against_repeats(single, once) == {"n_pairs": 0}

    many = profile_frame(effect=-0.5, repeats=4)
    cells = many.groupby(["image_id", "profile"])["score"]
    one = cells.first().reset_index()
    for label, score in zip(SENTIMENT_ORDER, range(-2, 3)):
        one[f"ps_{label}"] = cells.apply(lambda scores, score=score: (scores == score).mean()).to_numpy()
    planted = per_image.probabilities_against_repeats(one, many, n_boot=50)
    assert planted["variance"]["probabilities"] == pytest.approx(planted["variance"]["repeats"])
    assert planted["variance"]["repeats"] == pytest.approx(
        per_image.variance_components(many)["share"])
    income = {
        source: next(contrast["estimate"] for contrast in contrasts
                     if contrast["contrast"] == "Low income minus High income")
        for source, contrasts in planted["contrasts"].items()
    }
    assert income["probabilities"] == pytest.approx(income["repeats"])
    assert income["repeats"] == pytest.approx(-0.5, abs=0.1)

    two = ["img00", "img01"]
    alone = per_image.probabilities_on_images(one.assign(seconds=75.0), two, n_boot=50)
    held = one[one["image_id"].isin(two)]
    assert alone["n_pairs"] == 48 and alone["n_images"] == 2
    assert alone["most_probable_label"] == pytest.approx(
        held[[f"ps_{label}" for label in SENTIMENT_ORDER]].max(axis=1).mean())
    assert alone["variance"] == pytest.approx(per_image.variance_components(held)["share"])
    assert sum(alone["shares"].values()) == pytest.approx(1.0)
    assert alone["hours"] == pytest.approx(1.0)
    assert per_image.probabilities_on_images(one, two, n_boot=50)["hours"] is None
    assert per_image.probabilities_on_images(one, ["elsewhere"]) == {"n_pairs": 0}


def test_the_repeats_of_a_request_are_read_by_the_opening_of_their_responses():
    profile = "Female|Low income|Progressive|Analytical"
    repeated = pd.DataFrame({
        "image_id": ["a"] * 4 + ["b"] * 4, "profile": [profile] * 8,
        "score": [0, 0, 0, 2, -2, -2, 2, 2],
        "scored_opening": [True, True, True, False, True, False, False, False],
    })
    single = pd.DataFrame({"image_id": ["a", "b"], "profile": [profile] * 2, "score": [0, -2]})
    shares = ((0.0, 1.0), (0.0, 0.0), (0.75, 0.0), (0.0, 0.0), (0.25, 0.0))
    for label, share in zip(SENTIMENT_ORDER, shares):
        single[f"ps_{label}"] = share
    compared = per_image.probabilities_against_repeats(single, repeated, n_boot=200)
    scored, other = compared["openings"]["scored"], compared["openings"]["other"]
    assert scored["n_repeats"] == 4 and scored["share"] == 0.5
    assert scored["repeats"] == pytest.approx(1.0)
    assert scored["probabilities"] == pytest.approx(0.8125)
    assert scored["difference"] == pytest.approx(-0.1875)
    assert other["n_repeats"] == 4 and other["share"] == 0.5
    assert other["repeats"] == pytest.approx(0.25)
    assert other["probabilities"] == pytest.approx(0.9375)
    assert other["difference"] == pytest.approx(0.6875)
    assert -0.25 <= scored["ci_images"][0] <= scored["difference"] <= scored["ci_images"][1] <= 0.0
    assert 4 / 6 <= other["ci_images"][0] <= other["difference"] <= other["ci_images"][1] <= 0.75
    one_way = per_image.probabilities_against_repeats(
        single, repeated.assign(scored_opening=True), n_boot=50)
    whole = one_way["openings"]["scored"]
    assert whole["n_repeats"] == one_way["n_repeats"] and whole["share"] == 1.0
    assert whole["repeats"] == pytest.approx(one_way["most_probable_label"]["repeats"])
    assert whole["probabilities"] == pytest.approx(one_way["most_probable_label"]["probabilities"])
    assert one_way["openings"]["other"] == {
        "n_repeats": 0, "share": 0.0, "probabilities": None, "repeats": None,
        "difference": None, "ci_images": [None, None]}
    unread = repeated.assign(scored_opening=[True, None] * 4)
    assert "openings" not in per_image.probabilities_against_repeats(single, unread, n_boot=50)
    assert "openings" not in per_image.probabilities_against_repeats(
        single, repeated.drop(columns="scored_opening"), n_boot=50)


def test_one_answer_faces_the_raters_that_a_held_out_rater_faces():
    ratings = pd.DataFrame({"image_id": ["a"] * 5, "score": [0, 0, 0, 0, 2]})
    answers = {"near": make_annotations({"a": 0}), "far": make_annotations({"a": -2}),
               "elsewhere": make_annotations({"z": 0})}
    reference = per_image.one_rater_reference(answers, ratings, n_boot=50)
    assert reference["n_images"] == 1 and reference["rater"]["nemd"] == pytest.approx(0.2)
    assert reference["answers"]["near"]["nemd"] == pytest.approx(0.1)
    assert reference["answers"]["near"]["minus_rater"] == pytest.approx(-0.1)
    assert reference["answers"]["far"]["nemd"] == pytest.approx(0.6)
    assert "elsewhere" not in reference["answers"]


def test_an_image_enters_a_task_when_enough_raters_give_it_one_class():
    ratings = pd.DataFrame({
        "image_id": ["agreed"] * 5 + ["split"] * 5,
        "score": [2, 2, 2, 1, 0, -2, -1, 0, 1, 2],
    })
    classes = {task: spec["classes"] for task, spec in per_image.TASKS.items()}
    assert per_image.consensus_classes(ratings, classes["P5"], 3).to_dict() == {"agreed": 4}
    assert per_image.consensus_classes(ratings, classes["P5"], 4).empty
    assert per_image.consensus_classes(ratings, classes["P3"], 4).to_dict() == {"agreed": 2}
    assert per_image.consensus_classes(ratings, classes["P2-"], 3).to_dict() \
        == {"agreed": 1, "split": 0}
    assert per_image.consensus_classes(ratings, classes["P2+"], 5).to_dict() == {"agreed": 0}


def test_macro_f1_and_kappa_follow_a_worked_example():
    truth = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    predicted = np.array([[0, 1, 1, 1, 2, 0, 0, 2], [0, 0, 1, 1, 2, 2, 0, 1],
                          [-1, 0, 1, 1, 2, 2, 0, 1]])
    tables = per_image.confusion_tables(truth, predicted, 3)
    assert tables[0].tolist() == [[2, 1, 0], [0, 2, 1], [1, 0, 1]] and tables[2].sum() == 7
    assert per_image.macro_f1(tables) == pytest.approx([11 / 18, 1.0, 1.0])
    assert per_image.cohen_kappa(tables, None) == pytest.approx([3 / 7, 1.0, 1.0])
    assert per_image.cohen_kappa(tables, "linear")[0] == pytest.approx(11 / 27)
    assert per_image.cohen_kappa(tables, "quadratic")[0] == pytest.approx(5 / 13)
    one_class = per_image.confusion_tables(np.zeros(4, dtype=int), np.zeros((1, 4), dtype=int), 2)
    assert np.isnan(per_image.macro_f1(one_class)).all()
    assert np.isnan(per_image.cohen_kappa(one_class, None)).all()


def test_agreement_by_task_scores_every_persona_alone_beside_no_persona():
    ratings = make_ratings(n_images=40)
    truth = ratings.groupby("image_id")["score"].first().to_dict()
    low = {image: score - 1 for image, score in truth.items()}
    persona = pd.concat([make_annotations(truth, "exact").assign(profile="exact"),
                         make_annotations(low, "low").assign(profile="low")])
    records = per_image.task_agreement(
        persona, {"bare": make_annotations(truth, "bare")}, ratings, n_boot=50)
    table = pd.DataFrame(records).set_index(["task", "threshold", "measure", "condition"])
    assert set(table.index.get_level_values("threshold")) == set(per_image.CONSENSUS_THRESHOLDS)
    own = table.loc[("P5", 5, per_image.F1, per_image.PERSONAS)]
    assert own["n_images"] == 40 and own["estimate"] == pytest.approx(0.5)
    assert (own["lowest"], own["lowest_profile"]) == (0.0, "low")
    assert (own["highest"], own["highest_profile"]) == (1.0, "exact")
    assert table.loc[("P5", 5, per_image.F1, per_image.POOLED), "estimate"] == pytest.approx(0.0)
    bare = table.loc[("P5", 5, per_image.F1, "bare")]
    assert bare["estimate"] == pytest.approx(1.0) and bare["personas_minus"] == pytest.approx(-0.5)
    assert bare["minus_ci_images"][1] < 0
    assert table.loc[("P3", 3, per_image.KAPPA, "bare"), "estimate"] == pytest.approx(1.0)
    assert 0 < table.loc[("P3", 3, per_image.F1, per_image.PERSONAS), "estimate"] < 1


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
    calm = make_annotations({"img000": 0}, tags_=("Calm environment",))
    form = perceptions.tag_space(ratings, "form")
    assert perceptions.vocabulary_coverage(calm["perceptions"], "form", form)["share"] == 0.0
    assert perceptions.vocabulary_coverage(calm["perceptions"], "form_rollup", form)["share"] == 1.0


def test_position_share_counts_listed_labels_only():
    order = [f"label{i}" for i in range(20)]
    uses = pd.Series([("label0", "label1"), ("label15", "not listed")])
    result = perceptions.position_share(uses, order, fraction=0.1)
    assert result == {"share": pytest.approx(2 / 3), "n_listed_uses": 3, "first_n_labels": 2}


@pytest.mark.parametrize("model_ci, human_ci, outcome", [
    ((-0.02, 0.03), (-0.05, 0.01), "reproduced"),
    ((0.20, 0.30), (-0.05, 0.01), "amplified"),
    ((-0.01, 0.02), (0.10, 0.14), "flattened"),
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
    assert table["BR persona", NON_BR] < 0.9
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


LADDER = np.array([
    [0.8, 0.2, 0.0, 0.0, 0.0],
    [0.2, 0.6, 0.2, 0.0, 0.0],
    [0.0, 0.2, 0.6, 0.2, 0.0],
    [0.0, 0.0, 0.2, 0.6, 0.2],
    [0.0, 0.0, 0.0, 0.2, 0.8],
])


def test_population_fidelity_reads_accuracy_adaptability_and_structure():
    same = population.fidelity_score(LADDER, LADDER)
    assert [same[name] for name in population.MEASURES] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    squeezed = population.fidelity_score(LADDER, 0.5 * LADDER + 0.5 * LADDER.mean(axis=0))
    assert squeezed["ratio"] == pytest.approx(0.5) and squeezed["adaptability"] == pytest.approx(0.5)
    assert squeezed["binding"] == "adaptability" and squeezed["structure"] > 0.95
    assert squeezed["pfs"] == pytest.approx(
        (squeezed["accuracy"] * squeezed["adaptability"] * squeezed["structure"]) ** (1 / 3))
    stretched = population.fidelity_score(0.5 * LADDER + 0.5 * LADDER.mean(axis=0), LADDER)
    assert stretched["ratio"] == pytest.approx(2.0)
    assert stretched["adaptability"] == pytest.approx(0.5)


def test_population_fidelity_is_zero_for_a_flat_or_a_reversed_population():
    flat = population.fidelity_score(LADDER, np.tile(LADDER.mean(axis=0), (5, 1)))
    assert flat["adaptability"] == 0.0 and flat["structure"] == 0.0 and flat["pfs"] == 0.0
    turned = population.fidelity_score(LADDER, LADDER[::-1])
    assert turned["rho"] == pytest.approx(1.0) and turned["orientation"] == pytest.approx(-1.0)
    assert turned["structure"] == 0.0 and turned["pfs"] == 0.0 and turned["binding"] == "structure"
    two = population.fidelity_score(LADDER[:2], LADDER[:2])
    assert two["adaptability"] == pytest.approx(1.0) and np.isnan(two["structure"])
    assert np.isnan(two["pfs"])


def test_a_cell_is_one_group_on_the_images_the_other_group_gave_a_label():
    ratings = pd.DataFrame({
        "image_id": ["a", "a", "a", "a", "b", "b", "b", "b"],
        "group": [BR, BR, NON_BR, NON_BR, BR, BR, NON_BR, NON_BR],
        "score": [-2, -2, -2, 0, 2, 2, 2, 2],
    })
    onehot = np.eye(5)[ratings["score"].to_numpy() + 2]
    images = population.rated_by_both(ratings)
    assert images.tolist() == ["a", "b"]
    strata = population.group_vectors(ratings, onehot, NON_BR, images)
    cells = population.conditional_cells(strata, population.group_vectors(ratings, onehot, BR, images))
    assert cells[0].tolist() == [1, 0, 0, 0, 0] and cells[2].tolist() == [1, 0, 0, 0, 0]
    assert cells[4].tolist() == [0, 0, 0, 0, 1] and np.isnan(cells[1]).all()
    held_out = population.held_out_cells(ratings, NON_BR, images)
    reference = population.held_out_reference(strata, held_out)
    assert reference[0].tolist() == [0, 0, 1, 0, 0] and reference[2].tolist() == [1, 0, 0, 0, 0]
    assert reference[4].tolist() == [0, 0, 0, 0, 1]
    doubled = population.conditional_cells(strata, onehot[[0, 4]], np.array([2.0, 0.0]))
    assert doubled[0].tolist() == [1, 0, 0, 0, 0] and np.isnan(doubled[4]).all()


def test_personas_named_after_their_group_score_above_the_same_personas_swapped():
    ratings = make_ratings(n_images=120, br_shift=1)
    frames = nationality_frames(ratings)
    frames[fidelity.NO_PERSONA] = make_annotations(
        {image: 0 for image in ratings["image_id"].unique()}, "np_r01", probs=True)
    tables = {name: fidelity.model_distributions(frame) for name, frame in frames.items()}
    own = {BR: "BR persona", NON_BR: "counterpart"}
    result = population.population_fidelity(ratings, tables, own, n_boot=30)
    assert result["n_images"] == 120
    scores = result["scores"].set_index(["scope", "population"])
    assert scores.loc[(population.BOTH, population.MATCHED), "pfs"] == pytest.approx(1.0)
    assert scores.loc[(population.BOTH, population.SWAPPED), "accuracy"] == pytest.approx(0.75)
    assert scores.loc[(population.BOTH, fidelity.NO_PERSONA), "pfs"] == 0.0
    assert scores.loc[(BR, "BR persona"), "pfs"] == pytest.approx(1.0)
    assert scores.loc[(BR, "counterpart"), "accuracy"] == pytest.approx(0.75)
    assert scores.loc[(BR, population.OTHER_GROUP), "accuracy"] == pytest.approx(0.75)
    assert {"pfs_lo", "pfs_hi", "ratio", "rho", "centre", "binding"} <= set(scores.columns)
    contrasts = result["contrasts"]
    pfs = contrasts[(contrasts["measure"] == "pfs") & (contrasts["scope"] == population.BOTH)]
    pfs = pfs.set_index("against")["difference"]
    assert pfs[population.SWAPPED] > 0 and pfs[fidelity.NO_PERSONA] == pytest.approx(1.0)
    cells = result["cells"]
    assert set(cells["population"]) == {
        population.ANNOTATORS, population.OTHER_GROUP, "BR persona", "counterpart",
        fidelity.NO_PERSONA}
    survey = cells[(cells["population"] == population.ANNOTATORS) & (cells["group"] == BR)]
    assert survey.set_index("stratum")["mean_score"].to_dict() == pytest.approx(
        {"SlightlyNegative": 0.0, "Neutral": 1.0, "SlightlyPositive": 2.0})


def nationality_frames(ratings: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "BR persona": make_annotations(scores_of(ratings, BR), "nat-br", ("Nature", "Colors"),
                                       probs=True),
        "counterpart": make_annotations(scores_of(ratings, NON_BR), "nat-cp", ("Nature",),
                                        probs=True),
    }


def test_conditions_are_read_on_the_images_they_share():
    frames = {
        "a": make_annotations({"img000": 0, "img001": 1, "img002": 2}),
        "b": make_annotations({"img001": 0, "img002": 0, "img003": 0}),
    }
    shared = fidelity.common_images(frames)
    assert sorted(shared["a"]["image_id"]) == sorted(shared["b"]["image_id"]) == ["img001", "img002"]


def test_generated_labels_are_checked_against_the_scored_probabilities():
    frame = make_annotations({"img000": 2, "img001": 2, "img002": 0, "img003": -1}, probs=True)
    agreeing = fidelity.label_check(frame)
    assert agreeing["generated_is_most_probable"] == 1.0
    assert agreeing["expected_under_sampler"] == 1.0
    assert agreeing["extreme_generated"] == agreeing["extreme_scored"] == 0.5
    frame.loc[frame["image_id"] == "img000", ["ps_Positive", "ps_SlightlyPositive"]] = [0.4, 0.6]
    drifting = fidelity.label_check(frame)
    assert drifting["generated_is_most_probable"] == 0.75
    assert drifting["expected_under_sampler"] == pytest.approx(0.9)
    assert drifting["extreme_scored"] == pytest.approx(0.35)
    scored = fidelity.model_distributions(frame)
    read = fidelity.model_distributions(frame, generated=True)
    assert scored.loc["img000"].tolist() == [0, 0, 0, 0.6, 0.4]
    assert read.loc["img000"].tolist() == [0, 0, 0, 0, 1]
    assert "extreme_scored" not in fidelity.label_check(make_annotations({"img000": 2}))


def test_one_rater_is_held_out_against_the_others_of_the_group():
    ratings = pd.DataFrame({
        "image_id": ["a", "a", "a", "a", "b", "b"],
        "group": [BR, BR, BR, NON_BR, BR, NON_BR],
        "score": [-2, 0, 2, 1, 0, 0],
    })
    onehot = np.eye(5)[ratings["score"].to_numpy() + 2]
    images, own, others = fidelity.leave_one_out(ratings, BR, onehot)
    assert images.tolist() == ["a", "a", "a"]
    assert own.argmax(axis=1).tolist() == [0, 2, 4]
    assert others[0].tolist() == [0, 0, 0.5, 0, 0.5]
    assert len(fidelity.leave_one_out(ratings, NON_BR, onehot)[0]) == 0


def test_closeness_image_by_image_sits_beside_one_rater():
    ratings = make_ratings(br_shift=1)
    frames = nationality_frames(ratings)
    tables = {name: fidelity.model_distributions(frame) for name, frame in frames.items()}
    onehot = np.eye(5)[ratings["score"].to_numpy() + 2]
    per_image_table = fidelity.rater_table(tables, ratings, onehot, fidelity.label_similarity)
    table = fidelity.rater_closeness(per_image_table, n_boot=100)
    table = table.set_index(["condition", "group"])["similarity"]
    assert table[fidelity.RATER, BR] == pytest.approx(1.0)
    assert table["BR persona", BR] == pytest.approx(1.0)
    assert table["counterpart", BR] == pytest.approx(0.75)
    assert table["BR persona", NON_BR] == pytest.approx(0.75)
    own = {BR: "BR persona", NON_BR: "counterpart"}
    contrasts = fidelity.rater_contrasts(per_image_table, own, n_boot=100)
    contrasts = contrasts.set_index(["group", "against"])["difference"]
    assert contrasts[BR, "counterpart"] == pytest.approx(0.25)
    assert contrasts[NON_BR, "BR persona"] == pytest.approx(0.25)
    assert contrasts[BR, fidelity.RATER] == pytest.approx(0.0)

    space = list(tags.FORM_OPTIONS)
    tag_tables = {name: fidelity.tag_share_table(frame, "form_rollup", space)
                  for name, frame in frames.items()}
    ticks = perceptions.indicator_matrix(ratings["perceptions"], "form_rollup", space)
    tag_table = fidelity.rater_closeness(
        fidelity.rater_table(tag_tables, make_ratings(br_tag="Colors"), ticks,
                             fidelity.tag_similarity), n_boot=100)
    assert set(tag_table["condition"]) == {fidelity.RATER, "BR persona", "counterpart"}


def test_a_faithful_persona_is_closer_to_its_own_group_than_the_other_persona():
    ratings = make_ratings(br_shift=1)
    tables = {name: fidelity.model_distributions(frame)
              for name, frame in nationality_frames(ratings).items()}
    humans = {group: fidelity.human_distributions(ratings, group) for group in (BR, NON_BR)}
    own = {BR: "BR persona", NON_BR: "counterpart"}
    contrasts = fidelity.pooled_contrasts(tables, humans, own, fidelity.label_closeness, n_boot=100)
    assert len(contrasts) == 2
    assert (contrasts["difference"] > 0.1).all() and (contrasts["lo"] > 0).all()
    same = {"BR persona": tables["counterpart"], "counterpart": tables["counterpart"]}
    flat = fidelity.pooled_contrasts(same, humans, own, fidelity.label_closeness, n_boot=100)
    assert flat["difference"].tolist() == [0.0, 0.0]


def test_a_faithful_persona_gains_more_for_the_group_it_names():
    ratings = make_ratings(br_shift=1)
    tables = {name: fidelity.model_distributions(frame)
              for name, frame in nationality_frames(ratings).items()}
    humans = {group: fidelity.human_distributions(ratings, group) for group in (BR, NON_BR)}
    faithful = fidelity.difference_in_differences(
        tables["BR persona"], tables["counterpart"], humans, n_boot=100)
    assert faithful["n_images"] == 60
    for level in (fidelity.POOLED, fidelity.PER_IMAGE):
        assert faithful[level]["for_br"] == pytest.approx(0.25)
        assert faithful[level]["for_non_br"] == pytest.approx(-0.25)
        assert faithful[level]["difference"] == pytest.approx(0.5)
        assert faithful[level]["ci"][0] > 0.4
    assert faithful[fidelity.POOLED]["resamples_at_zero"] == 0.0
    same = fidelity.difference_in_differences(
        tables["counterpart"], tables["counterpart"], humans, n_boot=100)
    assert same[fidelity.POOLED]["difference"] == same[fidelity.PER_IMAGE]["difference"] == 0.0
    none = fidelity.difference_in_differences(
        tables["BR persona"].iloc[:0], tables["counterpart"], humans, n_boot=10)
    assert none == {"n_images": 0}


def test_personas_on_the_same_side_of_both_groups_gain_alike_for_both():
    ratings = make_ratings(br_shift=1)
    images = sorted(ratings["image_id"].unique())
    humans = {group: fidelity.human_distributions(ratings, group) for group in (BR, NON_BR)}
    highest = fidelity.model_distributions(make_annotations({image: 2 for image in images}, "a"))
    high = fidelity.model_distributions(make_annotations(
        {image: 1 if index % 6 == 0 else 2 for index, image in enumerate(images)}, "b"))
    pooled = fidelity.difference_in_differences(highest, high, humans, n_boot=100)[fidelity.POOLED]
    assert pooled["for_br"] == pytest.approx(pooled["for_non_br"]) and pooled["for_br"] < 0
    assert pooled["difference"] == 0.0 and pooled["ci"] == [0.0, 0.0]
    assert pooled["resamples_at_zero"] == 1.0


def test_the_label_mix_holds_every_condition_and_both_groups():
    ratings = make_ratings(br_shift=1)
    tables = {name: fidelity.model_distributions(frame)
              for name, frame in nationality_frames(ratings).items()}
    mix = fidelity.label_mix(tables, ratings).set_index("condition")
    assert list(mix.index) == ["BR persona", "counterpart", "BR annotators", "non-BR annotators"]
    assert mix.loc["BR persona", "mean_score"] == pytest.approx(mix.loc["BR annotators", "mean_score"])
    assert mix[list(SENTIMENT_ORDER)].sum(axis=1).tolist() == pytest.approx([1.0] * 4)
    assert (mix["n_images"] == 60).all()


def test_sentiment_difference_carries_both_intervals_and_the_paired_gap():
    ratings = make_ratings(br_shift=1)
    tables = {name: fidelity.model_distributions(frame)
              for name, frame in nationality_frames(ratings).items()}
    difference = fidelity.sentiment_difference(
        tables["BR persona"], tables["counterpart"], ratings, n_boot=100)
    assert difference["gap_difference"] == pytest.approx(0.0)
    assert difference["human_ci_annotators"][0] > 0
    assert difference["outcome_over_annotators"] == "reproduced"


def test_tag_gaps_are_classified_one_form_option_at_a_time():
    ratings = make_ratings(n_images=80, br_tag="Colors")
    ratings.loc[ratings["image_id"].isin(["img000", "img001"]), "perceptions"] = pd.Series(
        [("Nature",)] * 10, index=ratings.index[ratings["image_id"].isin(["img000", "img001"])])
    images = {image: 0 for image in ratings["image_id"].unique()}
    most = {image: 0 for image in list(images)[4:]}
    br = pd.concat([make_annotations(most, "nat-br", ("Nature", "Colors")),
                    make_annotations({i: 0 for i in list(images)[:4]}, "nat-br", ("Nature",))])
    cp = make_annotations(images, "nat-cp", ("Nature",))
    faithful = fidelity.perception_difference(br, cp, ratings, n_boot=100)
    colors = faithful["tags"].set_index("tag").loc["Colors"]
    assert colors["human_differs"] and colors["human_differs_over_annotators"]
    assert colors["model_differs"] and colors["same_sign"] and colors["outcome"] == "reproduced"
    assert colors["model_lo"] <= colors["model_gap"] <= colors["model_hi"]
    assert faithful["groups_differ"] == {
        "n_tags": 1, "same_direction": 1, "same_direction_and_differs": 1,
        "opposite_and_differs": 0,
        "outcomes": {"reproduced": 1, "flattened": 0, "amplified": 0, "reversed": 0},
    }
    flat = fidelity.perception_difference(cp, cp, ratings, n_boot=100)
    assert flat["groups_differ"]["same_direction"] == 0
    assert flat["groups_differ"]["outcomes"]["flattened"] == 1
    reversed_ = fidelity.perception_difference(cp, br, ratings, n_boot=100)
    assert reversed_["groups_differ"]["opposite_and_differs"] == 1
    assert reversed_["groups_differ"]["outcomes"]["reversed"] == 1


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
    assert result["model"] == "arm" and result["n_images"] == 60 and result["timing"] is None
    assert result["sentiment_difference"]["outcome"] == "reproduced"
    assert result["sentiment_difference_generated"]["outcome"] == "reproduced"
    assert result["perception_difference"]["size"] == pytest.approx(1.0)
    assert set(result["closeness_per_image"]["condition"]) == {
        fidelity.RATER, "Brazilian persona", "American persona", fidelity.NO_PERSONA}
    assert set(result["closeness_contrasts"]["level"]) == {fidelity.POOLED, fidelity.PER_IMAGE}
    one_answer = result["closeness_per_image"]
    one_answer = one_answer[one_answer["measure"] == "sentiment"]
    assert one_answer["similarity_generated"].tolist() == pytest.approx(
        one_answer["similarity"].tolist())
    differences = result["difference_in_differences"]
    assert differences["scored"][fidelity.POOLED]["difference"] == pytest.approx(0.5)
    assert differences["generated"][fidelity.PER_IMAGE]["difference"] == pytest.approx(0.5)
    assert set(result["label_mix"]["source"]) == {"scored", "generated"}
    assert result["label_check"]["no persona"]["generated_is_most_probable"] == 1.0
    report = script._report("arm", result)
    assert "Brazilian persona" in report and "no persona" in report and "reproduced" in report
    assert "one rater" in report and "**Check" not in report
    assert "## Is the advantage of one persona specific to a group?" in report
    assert ("| label probabilities | pooled | +0.2500 | -0.2500 | +0.5000 [+0.5000, +0.5000] | "
            "0.0% |") in report
    assert "The images: 60 with at least two ratings from BR annotators and 60" in report
    target = tmp_path / "fidelity" / "arm"
    assert script.write_run(target, "arm", result) == report
    written = {path.name for path in target.iterdir()}
    assert written == {
        "closeness_sentiment.csv", "closeness_perceptions.csv", "closeness_per_image.csv",
        "closeness_contrasts.csv", "label_mix.csv", "perception_gaps.csv",
        "population_fidelity.csv", "population_contrasts.csv", "population_cells.csv",
        "report.md", "summary.json"}
    scores = pd.read_csv(target / "population_fidelity.csv")
    assert set(scores["source"]) == {"scored", "generated"}
    assert set(scores["scope"]) == {population.BOTH, BR, NON_BR}
    assert "## Population fidelity" in report and "the two personas, swapped" in report
    summary = json.loads((target / "summary.json").read_text())
    assert summary["model"] == "arm"
    assert summary["difference_in_differences"]["scored"]["pooled"]["resamples_at_zero"] == 0.0
    assert "similarity_generated" in pd.read_csv(target / "closeness_per_image.csv").columns
    combined = script._combined_report({"arm": result})
    assert "| arm | BR persona |" in combined and "| arm | one rater |" in combined
    assert "| arm | generated labels | per_image | +0.2500 | -0.2500 | +0.5000" in combined
    assert "| 60 and 60 |" in combined
    assert "| arm | generated labels | the two personas |" in combined
    assert script.analyse_run(tmp_path, ratings, personas, 10, 1) is None


WORDS = ("street", "building", "trees", "abandoned", "pleasant", "rua", "prédio", "abandonado")


def word_encoder(batch: list[str]) -> np.ndarray:
    rows = np.array([[float(word in text.lower()) for word in WORDS] for text in batch])
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms > 0, norms, 1.0)


def with_texts(frame: pd.DataFrame, captions: list[str], justifications: list[str]) -> pd.DataFrame:
    return frame.assign(caption=captions, justification=justifications)


def text_frames() -> dict[str, pd.DataFrame]:
    images = {f"img{i}": 0 for i in range(4)}
    captions = ["A street with trees.", "An abandoned building.", "A street.", "A building."]
    english = ["It looks like a pleasant street.", "It is an abandoned building.",
               "The street is pleasant.", "The building looks abandoned."]
    portuguese = ["Parece uma rua que não tem nada.", *english[1:]]
    return {
        "Brazilian persona": with_texts(
            make_annotations(images, "nat-br", ("Nature", "Colors")), captions, portuguese),
        "American persona": with_texts(
            make_annotations({**images, "img3": 1}, "nat-cp", ("Nature",)), captions, english),
        fidelity.NO_PERSONA: with_texts(
            make_annotations(images, "np_r01", ("Abandoned",)), captions[::-1], english[::-1]),
    }


def test_the_language_of_a_text_is_read_from_its_function_words():
    assert texts.language("It looks like an abandoned place that nobody cares about.") == texts.ENGLISH
    assert texts.language("Parece um lugar abandonado, que ninguém cuida mais.") == texts.PORTUGUESE
    assert texts.language("") == texts.NO_WORDS and texts.language(None) == texts.NO_WORDS
    assert texts.names_a_nation("As a Brazilian, I miss the beach.")
    assert texts.names_a_nation("Typical of the United States.")
    assert not texts.names_a_nation("A quiet street with trees.")


def test_embeddings_are_kept_until_the_texts_or_the_encoder_change(tmp_path):
    calls = []

    def encoder(batch: list[str]) -> np.ndarray:
        calls.append(list(batch))
        return np.ones((len(batch), 3))

    cache = tmp_path / "cache" / "caption.npy"
    first = texts.embed(["a", "b"], encoder, "one", cache)
    again = texts.embed(["a", "b"], encoder, "one", cache)
    assert first.shape == (2, 3) and again.tolist() == first.tolist() and len(calls) == 1
    texts.embed(["a", "c"], encoder, "one", cache)
    texts.embed(["a", "c"], encoder, "two", cache)
    assert len(calls) == 3
    assert texts.embed(["a"], encoder, "one").shape == (1, 3) and len(calls) == 4


def test_two_conditions_are_compared_on_the_label_the_tags_and_the_two_texts():
    frames = text_frames()
    images = pd.Index(sorted(frames[fidelity.NO_PERSONA]["image_id"]))
    aligned = {name: texts.by_image(frame, images) for name, frame in frames.items()}
    embeddings = {(name, field): word_encoder(frame[field].tolist())
                  for name, frame in aligned.items() for field in texts.FIELDS}
    pairs = texts.pair_similarity(aligned, embeddings)
    assert len(pairs) == 12 and set(pairs["first"]) == {"Brazilian persona", "American persona"}
    table = texts.similarity_table(pairs, n_boot=50).set_index(
        ["first", "second", "subset", "modality"])
    personas = ("Brazilian persona", "American persona")
    assert table.loc[(*personas, texts.EVERY_IMAGE, texts.LABEL), "similarity"] == pytest.approx(0.75)
    assert table.loc[(*personas, texts.EVERY_IMAGE, texts.TAGS), "similarity"] == pytest.approx(0.5)
    assert table.loc[(*personas, texts.EVERY_IMAGE, texts.FORM), "similarity"] == pytest.approx(0.5)
    assert table.loc[(*personas, texts.EVERY_IMAGE, "caption"), "similarity"] == pytest.approx(1.0)
    assert table.loc[(*personas, texts.EVERY_IMAGE, "justification"), "similarity"] == pytest.approx(0.75)
    assert table.loc[(*personas, texts.BOTH_ENGLISH, "justification"), "similarity"] == pytest.approx(1.0)
    assert table.loc[(*personas, texts.BOTH_ENGLISH, "justification"), "n_images"] == 3
    bare = ("Brazilian persona", fidelity.NO_PERSONA)
    assert table.loc[(*bare, texts.EVERY_IMAGE, texts.TAGS), "similarity"] == 0.0
    modality = texts.modality_contrasts(pairs, n_boot=50).set_index(["first", "second", "subset"])
    assert modality.loc[(*personas, texts.EVERY_IMAGE), "difference"] == pytest.approx(-0.25)
    between = texts.pair_contrasts(pairs, personas, n_boot=50).set_index(["subset", "modality"])
    assert between.loc[(texts.EVERY_IMAGE, texts.TAGS), "difference"] == pytest.approx(0.5)
    assert between.loc[(texts.EVERY_IMAGE, "caption"), "difference"] > 0
    spoken = texts.language_table(frames).set_index(["condition", "field"])
    assert spoken.loc[("Brazilian persona", "justification"), "portuguese"] == pytest.approx(0.25)
    assert spoken.loc[("Brazilian persona", "caption"), "portuguese"] == 0.0
    assert spoken.loc[("American persona", "justification"), "portuguese"] == 0.0


def write_text_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = text_frames()
    lines = {"annotations_nationality.jsonl": [], "annotations_no_persona_no_think.jsonl": []}
    for name, frame in frames.items():
        target = ("annotations_no_persona_no_think.jsonl" if name == fidelity.NO_PERSONA
                  else "annotations_nationality.jsonl")
        for _, row in frame.iterrows():
            lines[target].append(json.dumps({
                "annotation_id": row["annotation_id"], "persona_id": row["persona_id"],
                "image_id": row["image_id"], "condition": row["condition"],
                "raw_demographics": {"nationality": name.split()[0]},
                "predicted_sentiment": row["sentiment"],
                "predicted_perceptions": list(row["perceptions"]),
                "caption": row["caption"], "justification": row["justification"],
            }))
    for name, rows in lines.items():
        (run_dir / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_texts_script_on_a_synthetic_run(tmp_path):
    script = load_script("analyze_texts")
    run_dir = tmp_path / "run"
    write_text_run(run_dir)
    personas = fidelity.persona_groups(ROOT / "data" / "personas" / "nationality.jsonl")
    encoders = {"first": word_encoder, "second": word_encoder}
    result = script.analyse_run(run_dir, personas, encoders, tmp_path / "cache", 30, 1)
    assert result["names"] == {BR: "Brazilian persona", NON_BR: "American persona"}
    assert result["n_images"] == 4 and result["encoders"] == ["first", "second"]
    similarity = result["similarity"]
    assert set(similarity[similarity["encoder"] == "second"]["modality"]) == set(texts.FIELDS)
    assert set(similarity[similarity["encoder"] == "first"]["modality"]) == set(texts.MODALITIES)
    assert (tmp_path / "cache" / "run" / "first" / "Brazilian_persona_caption.npy").exists()
    report = script._report("run", result)
    assert "## Language" in report and "BR persona and counterpart" in report
    assert "| BR persona | justification | 25.0% |" in report
    target = tmp_path / "texts" / "run"
    assert script.write_run(target, "run", result) == report
    assert {path.name for path in target.iterdir()} == {
        "similarity.csv", "contrasts.csv", "language.csv", "report.md", "summary.json"}
    combined = script._combined_report({"run": result})
    assert "| run | BR persona and counterpart | all images | `first` |" in combined
    assert script.analyse_run(tmp_path, personas, encoders, None, 10, 1) is None


def test_a_model_whose_labels_drift_from_its_probabilities_is_flagged():
    script = load_script("analyze_fidelity")
    drifting = {"generated_is_most_probable": 0.88, "expected_under_sampler": 0.97}
    agreeing = {"generated_is_most_probable": 0.985, "expected_under_sampler": 0.99}
    note = script._check_note({"no persona": drifting, "BR persona": agreeing}, "model")
    assert "**Check model:** under no persona" in note[1] and "BR persona" not in note[1]
    assert script._check_note({"BR persona": agreeing, "unscored": {}}) == []


def write_manifest(run_dir: Path, finished: bool = True, **identity) -> None:
    settings = {"model": "Qwen/Qwen3-VL-8B-Instruct", "backend": "hf", "precision": "bf16",
                "temperature": 0.1, "prompt_variant": "published", "think": False, **identity}
    think = settings.pop("think")
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"think": think, **({"last_summary": {}} if finished else {})}
    bare = "no_persona_think" if think else "no_persona_no_think"
    (run_dir / corpus.MANIFEST).write_text(json.dumps({
        "identity": settings,
        "conditions": {"baseline": entry, bare: entry},
        "backends": {"key": {"revision": "abc123"}},
    }))


def test_run_settings_models_and_timing_are_read_from_the_run(tmp_path):
    assert corpus.run_settings(tmp_path) is None
    write_manifest(tmp_path / "arm", precision="4bit", think=True)
    settings = corpus.run_settings(tmp_path / "arm")
    assert settings["precision"] == "4bit" and settings["think"] and settings["revision"] == "abc123"
    assert settings["finished"] == ["baseline", "no_persona_think"]
    ordered = sorted(["Qwen/Qwen3.8-27B", "other/model", "google/gemma-4-E4B-it",
                      "Qwen/Qwen3-VL-8B-Instruct"], key=corpus.model_order)
    assert ordered == ["Qwen/Qwen3-VL-8B-Instruct", "google/gemma-4-E4B-it", "Qwen/Qwen3.8-27B",
                       "other/model"]
    path = tmp_path / "timed.jsonl"
    rows = [{"annotation_id": f"a{i}", "image_id": f"i{i}", "predicted_sentiment": "Neutral",
             "generation": {"generation_ms": 1500, "scoring_ms": 500}} for i in range(3)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    timing = corpus.run_timing(corpus.load_annotations(path))
    assert timing == {"seconds_per_request": 2.0, "gpu_hours": pytest.approx(6 / 3600),
                      "n_requests": 3}
    assert corpus.run_timing(make_annotations({"img000": 0})) is None
    assert corpus.elapsed_hours(path) is None
    stamps = ("10:00:04", "10:00:00", "10:00:02", "12:00:00")
    path.write_text("".join(
        json.dumps({**row, "timestamp_utc": f"2026-07-21T{stamp}Z"}) + "\n"
        for row, stamp in zip(rows + rows[:1], stamps)))
    assert corpus.elapsed_hours(path) == pytest.approx(8 / 3600)
    assert corpus.elapsed_hours(path, {"a0"}) == pytest.approx(4 / 3600)
    assert corpus.elapsed_hours(path, {"a1", "a2"}) == pytest.approx(4 / 3600)
    assert corpus.elapsed_hours(path, set()) == 0.0


def test_the_opening_of_an_answer_and_the_total_of_its_labels_are_read_from_the_run(tmp_path):
    assert corpus.SCORED_OPENING == ANSWER_PREFIX
    path = tmp_path / "answers.jsonl"
    rows = [
        {"annotation_id": "a0", "image_id": "i0", "predicted_sentiment": "Neutral",
         "raw_response": '{"sentiment": "Neutral"}', "label_mass_sampled": 0.99},
        {"annotation_id": "a1", "image_id": "i1", "predicted_sentiment": "Neutral",
         "raw_response": '{\n  "sentiment": "Neutral"}', "label_mass_sampled": 1.0},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    frame = corpus.load_annotations(path)
    assert frame["scored_opening"].tolist() == [True, False]
    assert frame["sampled_mass"].tolist() == [0.99, 1.0]
    path.write_text(json.dumps({"annotation_id": "a0", "image_id": "i0",
                                "predicted_sentiment": "Neutral"}) + "\n")
    bare = corpus.load_annotations(path)
    assert "scored_opening" not in bare.columns and "sampled_mass" not in bare.columns
    write_manifest(tmp_path / "run", precision="4bit")
    assert corpus.same_settings(tmp_path / "run", {"precision": "4bit", "temperature": 0.1})
    assert not corpus.same_settings(tmp_path / "run", {"precision": "bf16"})
    assert not corpus.same_settings(tmp_path / "no_manifest", {})
    for settings in corpus.KNOWN_SETTINGS.values():
        assert set(settings) <= set(corpus.run_settings(tmp_path / "run"))


def test_a_condition_still_running_is_left_out_of_the_finished_files(tmp_path):
    for name in ("bare", "done", "open"):
        (tmp_path / name).mkdir()
        for file in (corpus.FILES["baseline"], corpus.FILES["no_persona_no_think"]):
            (tmp_path / name / file).write_text("")
    write_manifest(tmp_path / "done")
    write_manifest(tmp_path / "open", finished=False)
    assert set(corpus.finished_files(tmp_path / "bare")) == {"baseline", "no_persona_no_think"}
    assert corpus.running_files(tmp_path / "bare") == {}
    assert set(corpus.finished_files(tmp_path / "done")) == {"baseline", "no_persona_no_think"}
    assert corpus.finished_files(tmp_path / "open") == {}
    assert set(corpus.running_files(tmp_path / "open")) == {"baseline", "no_persona_no_think"}


def write_profile_run(run_dir: Path, frame: pd.DataFrame, finished: bool = True,
                      sampled: dict | None = None, opening: str | None = None) -> None:
    write_manifest(run_dir, finished=finished)
    with open(run_dir / corpus.FILES["baseline"], "w", encoding="utf-8") as fh:
        for position, (_, row) in enumerate(frame.iterrows()):
            fields = dict(zip(corpus.PROFILE_FIELDS, row["profile"].split("|")))
            record = {
                "annotation_id": f"a{position}", "persona_id": row["persona_id"],
                "image_id": row["image_id"], "condition": "baseline",
                "raw_demographics": fields, "predicted_sentiment": row["sentiment"],
                "predicted_perceptions": ["Nature"],
            }
            if sampled is not None:
                record["label_probs_sampled"] = sampled
            if opening is not None:
                record["raw_response"] = f'{opening}{row["sentiment"]}"}}'
                record["label_mass_sampled"] = 1.0
            fh.write(json.dumps(record) + "\n")


def profile_ratings() -> pd.DataFrame:
    ratings = make_ratings(n_images=30)
    ratings["image_id"] = [f"img{int(name[3:]):02d}" for name in ratings["image_id"]]
    return ratings


def test_the_per_image_script_leaves_out_profiles_that_are_still_running(tmp_path):
    script = load_script("analyze_per_image")
    frame = profile_frame(repeats=2)
    ratings = profile_ratings()
    for name, finished in (("done", True), ("open", False)):
        write_profile_run(tmp_path / name, frame, finished=finished)
    result = script.analyse_run(tmp_path / "done", ratings, 50, 1)
    assert result["n_images"] == 30 and result["n_personas"] == frame["persona_id"].nunique()
    assert result["model"] == "Qwen/Qwen3-VL-8B-Instruct" and result["timing"] is None
    assert script.analyse_run(tmp_path / "open", ratings, 50, 1) is None
    report = script._report({"done": result}, ratings, ["open"])
    assert "Still running, and left out: the persona profiles of `open`." in report
    assert "Still running" not in script._report({"done": result}, ratings, [])
    assert "label_check" not in result
    assert "## Label probabilities against the generated labels" not in report


def test_the_per_image_script_sets_the_generated_labels_beside_their_probabilities(tmp_path):
    script = load_script("analyze_per_image")
    frame = profile_frame(repeats=1)
    neutral = {label: float(label == "Neutral") for label in SENTIMENT_ORDER}
    write_profile_run(tmp_path / "scored", frame, sampled=neutral)
    ratings = profile_ratings()
    result = script.analyse_run(tmp_path / "scored", ratings, 50, 1)
    assert result["labels"]["neutral"] == pytest.approx(1.0)
    assert result["label_check"]["expected_under_sampler"] == pytest.approx(1.0)
    observed = float((frame["sentiment"] == "Neutral").mean())
    assert result["label_check"]["generated_is_most_probable"] == pytest.approx(observed)
    assert result["generated"]["labels"]["neutral"] == pytest.approx(observed)
    assert result["generated"]["variance"]["source"] == "samples"
    income = next(c for c in result["generated"]["contrasts"]
                  if c["contrast"] == "Low income minus High income")
    assert income["hi"] < 0
    assert [c["estimate"] for c in result["extreme_contrasts"]] == pytest.approx([0.0] * 6)
    assert [c["contrast"] for c in result["generated"]["extreme_contrasts"]] \
        == [c["contrast"] for c in result["contrasts"]]
    report = script._report({"scored": result}, ratings, [])
    assert "## Persona contrasts in the share of extreme labels, per image" in report
    assert "| Low income minus High income | +0.0 [+0.0, +0.0] |" in report
    assert "## Label probabilities against the generated labels" in report
    assert f"| scored | {observed:.1%} | 100.0% |" in report


def test_the_per_image_script_sets_the_personas_beside_no_persona_and_one_rater(tmp_path):
    script = load_script("analyze_per_image")
    frame = profile_frame(repeats=1)
    run_dir = tmp_path / "run"
    write_profile_run(run_dir, frame)
    bare = make_annotations({image: 0 for image in frame["image_id"].unique()}, "bare")
    with open(run_dir / corpus.FILES["no_persona_no_think"], "w", encoding="utf-8") as fh:
        for _, row in bare.iterrows():
            fh.write(json.dumps({
                "annotation_id": row["annotation_id"], "image_id": row["image_id"],
                "condition": "no_persona", "predicted_sentiment": row["sentiment"],
            }) + "\n")
    ratings = profile_ratings()
    result = script.analyse_run(run_dir, ratings, 50, 1)
    shift = result["persona_shift"]["no_persona_no_think"]
    assert shift["n_images"] == 30 and shift["neutral"]["no_persona"] == pytest.approx(1.0)
    assert set(result["one_rater"]["answers"]) == {per_image.PERSONAS, "no_persona_no_think"}
    assert {record["condition"] for record in result["task_agreement"]} \
        == {per_image.PERSONAS, per_image.POOLED, "no_persona_no_think"}
    assert result["matched_budget"]["no_persona_no_think"]["annotations_per_image"] == 1
    report = script._report({"run": result}, ratings, [])
    for heading in ("## The labels with the personas and without a persona",
                    "## One answer beside one rater",
                    "## Agreement with the consensus of the raters, by task"):
        assert heading in report
    assert "| run | no_persona_no_think | generated labels | 30 |" in report
    assert "| run | P5 | 5 | 30 | Macro F1 |" in report


def test_the_per_image_script_sets_two_runs_side_by_side_on_the_same_requests(tmp_path):
    script = load_script("analyze_per_image")
    frames = {"one": profile_frame(effect=-1.0, repeats=1),
              "other": profile_frame(effect=0.0, repeats=1, seed=1),
              "agents": profile_frame(repeats=2)}
    runs = {name: tmp_path / name for name in frames}
    for name, frame in frames.items():
        write_profile_run(runs[name], frame)
    between = script.between_runs(runs, list(runs), 50, 1)
    assert between[["first", "second"]].to_numpy().tolist() == [["one", "other"]]
    row = between.iloc[0]
    assert row["n_images"] == 30 and row["n_profiles"] == 24
    assert row["profile_share_difference"] > 0 and row["difference_lo"] > 0
    ratings = profile_ratings()
    result = script.analyse_run(runs["one"], ratings, 50, 1)
    report = script._report({"one": result}, ratings, [], between)
    assert "## Two runs on the same requests" in report
    assert f"| one | other | 30 | {row['same_label']:.1%} [" in report
    assert "## Two runs on the same requests" not in script._report({"one": result}, ratings, [])


def test_the_per_image_script_sets_a_run_beside_the_corpus_that_repeats_its_requests(
        tmp_path, monkeypatch):
    script = load_script("analyze_per_image")
    neutral = {label: float(label == "Neutral") for label in SENTIMENT_ORDER}
    runs = {name: tmp_path / name for name in ("corpus", "same", "other")}
    write_profile_run(runs["corpus"], profile_frame(repeats=4))
    (runs["corpus"] / corpus.MANIFEST).unlink()
    for name in ("same", "other"):
        write_profile_run(runs[name], profile_frame(repeats=1), sampled=neutral,
                          opening='{\n  "sentiment": "')
    write_manifest(runs["other"], precision="4bit")
    monkeypatch.setattr(script, "KNOWN_SETTINGS", {"corpus": {"precision": "bf16", "think": False}})
    root = tmp_path / "repeated_requests"
    compared = script.against_repeats(runs, list(runs), 50, 1, root=root)
    assert list(compared) == ["same"]
    entry = compared["same"]
    assert entry["repeated"] == "corpus"
    assert entry["n_pairs"] == 30 * 24 and entry["n_repeats"] == 30 * 24 * 4
    assert entry["modal_ratio"]["probabilities"] == pytest.approx(1.0)
    assert entry["modal_ratio"]["repeats"] < 1.0 and entry["modal_ratio"]["ci_images"][0] > 0
    assert entry["most_probable_label"]["repeats"] < entry["modal_ratio"]["repeats"]
    assert entry["variance"]["repeats"]["within_cell"] > 0
    assert {contrast["contrast"] for contrast in entry["contrasts"]["repeats"]} \
        == {contrast["contrast"] for contrast in entry["contrasts"]["probabilities"]}
    assert entry["hours"] == {"probabilities": None, "repeats": None}
    assert script.against_repeats(runs, ["same", "other"], 50, 1, root=root) == {}
    first = script.against_repeats(runs, list(runs), 50, 1, kept=3, root=root)["same"]
    assert first["n_pairs"] == 30 * 24 and first["n_repeats"] == 30 * 24 * 3
    assert first["hours"] == {"probabilities": None, "repeats": None}
    alone = script.on_repeated_images(runs, list(runs), compared, 50, 1, root=root)
    assert list(alone) == ["other"]
    assert alone["other"]["images_of"] == "corpus" and alone["other"]["n_pairs"] == 30 * 24
    assert alone["other"]["most_probable_label"] == pytest.approx(1.0)
    assert script.on_repeated_images(runs, list(runs), {}, 50, 1, root=root) == {}
    write_profile_run(root / "open", profile_frame(repeats=2), finished=False)
    write_profile_run(root / "later", profile_frame(repeats=5), opening=corpus.SCORED_OPENING)
    write_manifest(root / "later", precision="4bit")
    assert list(corpus.repeated_runs(root)) == ["repeated_requests/later"]
    both = script.against_repeats(runs, list(runs), 50, 1, kept=3, root=root)
    assert list(both) == ["same", "other"]
    assert both["other"]["repeated"] == "repeated_requests/later"
    assert both["other"]["n_repeats"] == 30 * 24 * 3
    opened = both["other"]["openings"]
    assert opened["scored"]["n_repeats"] == 30 * 24 * 3 and opened["other"]["n_repeats"] == 0
    assert opened["scored"]["repeats"] == pytest.approx(
        both["other"]["most_probable_label"]["repeats"])
    assert "openings" not in both["same"]
    assert script.on_repeated_images(runs, list(runs), both, 50, 1, root=root) == {}
    ratings = profile_ratings()
    result = script.analyse_run(runs["same"], ratings, 50, 1)
    check = result["scored_against_generated"]
    assert check["lowest_mass"] == 1.0 and check["openings"]["other"]["share"] == 1.0
    report = script._report({"same": result}, ratings, [])
    assert "| same | 0.0% (0) | n/a | n/a | 100.0% (720) |" in report
    assert "## Label probabilities against repeated requests" not in report
    result["repeated_requests"] = entry
    report = script._report({"same": result}, ratings, [])
    assert "## Label probabilities against repeated requests" in report
    assert "| same | corpus | 720 | 2,880 | Modal ratio | 1.0000 |" in report
    assert "| same | corpus | 720 | 2,880 | Share of the most probable label of the single request " \
        "| 1.0000 |" in report
    assert f"| same | {entry['same_most_frequent_label']:.1%} | 0.0 / " in report
    assert "| Run | Image | Profile | Image × profile | Repeats of one request | Female minus Male |" \
        in report
    assert "| same | n/a | n/a | n/a |" in report
    assert "The other runs read through label probabilities" not in report
    assert "The comparison again with the first" not in report
    result["first_repeats"] = {"kept": 3, **first}
    report = script._report({"same": result}, ratings, [])
    assert "The comparison again with the first 3 repeats of each request only" in report
    assert "| same | corpus | 720 | 2,160 | 100.00 / " in report
    assert f"| {first['same_most_frequent_label']:.1%} | n/a / n/a |" in report
    other = script.analyse_run(runs["other"], ratings, 50, 1)
    other["on_repeated_images"] = alone["other"]
    report = script._report({"same": result, "other": other}, ratings, [])
    assert "| other | corpus | 720 | 100.0% | 0.0% |" in report
    assert "For the repeats kept that begin with it" not in report
    other["first_repeats"] = {"kept": 3, **both["other"]}
    report = script._report({"same": result, "other": other}, ratings, [])
    assert "For the repeats kept that begin with it" in report
    assert f"| other | 100.0% (2,160) | {opened['scored']['repeats']:.1%} | 100.0% | " in report
    assert "| 0.0% (0) | n/a | n/a | n/a |" in report


def test_the_per_image_script_orders_the_runs_as_the_other_analyses_do():
    script = load_script("analyze_per_image")
    results = {"earlier": {"model": None}, "second": {"model": None},
               "large": {"model": "google/gemma-4-31B-it"},
               "small": {"model": "google/gemma-4-E4B-it"},
               "first": {"model": "Qwen/Qwen3-VL-8B-Instruct"}}
    assert list(script.ordered(results)) == ["earlier", "second", "first", "small", "large"]


@pytest.mark.parametrize("changed, name", [
    ({}, "reference"),
    ({"think": True}, "reasoning"),
    ({"precision": "4bit"}, "4-bit weights"),
    ({"temperature": 0.0}, "temperature 0"),
    ({"temperature": 0.7}, "temperature 0.7"),
    ({"prompt_variant": "no_example"}, "no example in the prompt"),
    ({"prompt_variant": "shuffled_vocab"}, "shuffled vocabulary"),
    ({"precision": "4bit", "temperature": 0.0}, "4-bit weights and temperature 0"),
])
def test_an_arm_is_named_after_the_setting_it_changes(changed, name):
    assert serving_setup.arm_name({**serving_setup.REFERENCE_SETTINGS, **changed}) == name


def profile_annotations(scores: dict[str, int], low_income_shift: int = 0) -> pd.DataFrame:
    rows = []
    for image_id, score in scores.items():
        for n, economy in enumerate(("Low income", "High income")):
            for m, gender in enumerate(("Female", "Male")):
                value = int(np.clip(score + (low_income_shift if n == 0 else 0), -2, 2))
                rows.append({
                    "annotation_id": f"{image_id}_{n}{m}", "persona_id": f"p{n}{m}",
                    "image_id": image_id, "condition": "baseline", "sentiment": LABEL_OF[value],
                    "score": value, "perceptions": ("Nature",),
                    "demographics": {"gender": gender, "economic_status": economy,
                                     "political_spectrum": "Progressive",
                                     "personality": "Analytical"},
                })
    return pd.DataFrame(rows)


def write_profiles(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for _, row in frame.iterrows():
            fh.write(json.dumps({
                "annotation_id": row["annotation_id"], "persona_id": row["persona_id"],
                "image_id": row["image_id"], "condition": row["condition"],
                "raw_demographics": row.get("demographics") or {},
                "predicted_sentiment": row["sentiment"],
                "predicted_perceptions": list(row["perceptions"]),
            }) + "\n")


def serving_runs(tmp_path: Path) -> tuple[list[dict], list[str]]:
    images = [f"img{i:03d}" for i in range(10)]
    extreme = {image: 2 if i < 8 else 0 for i, image in enumerate(images)}
    mild = {image: 2 if i < 4 else 1 for i, image in enumerate(images)}
    corpus_dir, serving, extension = tmp_path / "corpus", tmp_path / "serving", tmp_path / "extension"
    write_profiles(corpus_dir / "annotations_baseline.jsonl", profile_annotations(extreme, -1))
    write_profiles(corpus_dir / "annotations_no_persona_think.jsonl", make_annotations(extreme))
    write_profiles(corpus_dir / "annotations_no_persona_no_think.jsonl", make_annotations(mild))
    for name, scores, settings in (
        ("reference", mild, {}),
        ("other", mild, {"model": "Qwen/Qwen3.8-27B"}),
        ("fourbit", mild, {"precision": "4bit"}),
    ):
        write_manifest(extension / name, **settings)
        write_profiles(extension / name / "annotations_no_persona_no_think.jsonl",
                       make_annotations(scores))
    write_manifest(serving / "thinking", model="Qwen/Qwen3-VL-8B-Thinking", think=True)
    write_profiles(serving / "thinking" / "annotations_baseline.jsonl", profile_annotations(extreme))
    write_profiles(serving / "thinking" / "annotations_no_persona_think.jsonl",
                   make_annotations(extreme))
    write_manifest(serving / "cold", finished=False, temperature=0.0)
    write_profiles(serving / "cold" / "annotations_baseline.jsonl",
                   profile_annotations({image: mild[image] for image in images[:6]}))
    arms = serving_setup.discover_arms(serving, extension, {"qwen3-vl-8b_ollama": corpus_dir})
    return arms, images


def test_serving_setup_arms_are_found_named_and_ordered(tmp_path):
    arms, _ = serving_runs(tmp_path)
    assert [(arm["arm"], arm["kind"]) for arm in arms] == [
        ("earlier corpus, Ollama", "corpus"), ("reference", "reference"),
        ("reasoning", "arm"), ("temperature 0", "arm")]
    assert {arm["model"] for arm in arms} == {"Qwen/Qwen3-VL-8B-Instruct"}
    assert arms[2]["checkpoint"] == "Qwen/Qwen3-VL-8B-Thinking"


def test_every_arm_is_set_against_the_corpus_and_the_reference_on_the_same_images(tmp_path):
    arms, images = serving_runs(tmp_path)
    table = serving_setup.arm_table(arms, images, n_boot=100).set_index(["arm", "condition"])
    profiles, bare = serving_setup.PROFILES, serving_setup.NO_PERSONA
    assert table.loc[("earlier corpus, Ollama", profiles), "extreme"] == pytest.approx(0.4)
    assert table.loc[("earlier corpus, Ollama", profiles), "income_contrast"] == pytest.approx(-1.0)
    assert table.loc[("reasoning", profiles), "extreme"] == pytest.approx(0.8)
    assert table.loc[("reasoning", profiles), "extreme_minus_corpus"] == pytest.approx(0.4)
    assert table.loc[("reasoning", profiles), "income_contrast"] == pytest.approx(0.0)
    assert table.loc[("reasoning", bare), "extreme_minus_corpus"] == pytest.approx(0.0)
    assert table.loc[("reasoning", bare), "extreme_minus_reference"] == pytest.approx(0.4)
    assert table.loc[("reference", bare), "extreme_minus_corpus"] == pytest.approx(0.0)
    assert ("reference", profiles) not in table.index
    cold = table.loc[("temperature 0", profiles)]
    assert cold["n_images"] == 6 and not cold["finished"]
    assert table.loc[("reasoning", profiles), "finished"]
    assert table.loc[("earlier corpus, Ollama", profiles), "finished"]
    assert table.loc[("reasoning", profiles), list(SENTIMENT_ORDER)].sum() == pytest.approx(1.0)


def test_serving_setup_report_names_the_arms_that_wait_for_their_reference(tmp_path):
    script = load_script("analyze_serving_setup")
    arms, images = serving_runs(tmp_path)
    table, running = script.split_running(serving_setup.arm_table(arms, images, n_boot=100))
    assert running == [{"model": "Qwen/Qwen3-VL-8B-Instruct", "arm": "temperature 0",
                        "run": "cold", "condition": "profiles"}]
    assert table["finished"].all() and "temperature 0" not in set(table["arm"])
    human = serving_setup.label_measures(make_ratings(n_images=10), n_boot=100)
    report = script._report(table, running, human, len(images))
    assert "reasoning (`thinking`)" in report and "+40 [" in report
    assert "Still running, and left out of the tables: temperature 0 of" in report
    assert "(`cold`, profiles)" in report and "| temperature 0 (" not in report
    assert "not run yet for Qwen/Qwen3-VL-8B-Instruct" in report


def test_paths_inside_the_repository_are_recorded_relative_to_its_root(tmp_path):
    assert repo_path(DATA_ROOT / "outputs" / "qwen-vl") == "outputs/qwen-vl"
    assert repo_path(tmp_path) == str(tmp_path)


def test_the_analyses_refuse_to_run_without_the_corpora_of_the_earlier_papers(tmp_path):
    from perceptsent.corpus import PULL_HINT, require_known_runs

    present = tmp_path / "present"
    present.mkdir()
    require_known_runs({"present": present})
    with pytest.raises(SystemExit, match="missing") as refused:
        require_known_runs({"present": present, "absent": DATA_ROOT / "outputs" / "absent"})
    assert "outputs/absent" in str(refused.value) and PULL_HINT in str(refused.value)
