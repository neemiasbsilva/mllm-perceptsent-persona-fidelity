"""The published prompt is frozen; the new blocks and variants are derived from it."""

import hashlib

import pytest

from annotator.nodes.assembler import prompt_assembler
from annotator.prompts import vision


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


PROFILE = {
    "gender": "Female", "economic_status": "Low income",
    "political_spectrum": "Conservative", "personality": "Pragmatic",
}


def test_published_prompts_are_byte_identical_to_the_workshop_run():
    """Hashes taken from the code that produced the workshop corpus."""
    assert sha(vision.ANNOTATION_INSTRUCTION) == vision.PUBLISHED_INSTRUCTION_SHA256
    assert sha(vision.build_no_persona_system_prompt()) == (
        "69a837855a89630be03991f738c204d35b5a83a4178ae542b779bcd0ed131e24"
    )
    assert sha(vision.build_baseline_system_prompt(PROFILE)) == (
        "4a04807705390fd739bc1cb6ce7adf95ed94a9e94b717e2a377ef57c76faa901"
    )
    assert vision.instruction_sha256("published") == vision.PUBLISHED_INSTRUCTION_SHA256


def test_nationality_personas_differ_in_one_word():
    brazilian = vision.build_nationality_system_prompt({"nationality": "Brazilian"})
    american = vision.build_nationality_system_prompt({"nationality": "American"})
    pairs = [(a, b) for a, b in zip(brazilian.split(), american.split()) if a != b]
    assert pairs == [("Brazilian", "American")]
    assert "- Nationality: Brazilian" in brazilian
    assert "Gender" not in brazilian.split("TASK")[0]
    # Same rules and same instruction as a workshop profile.
    assert brazilian.endswith(vision.ANNOTATION_INSTRUCTION)
    assert "CRITICAL RULES:" in brazilian


def test_nationality_persona_needs_a_nationality():
    with pytest.raises(ValueError):
        vision.build_nationality_system_prompt({})


def test_no_example_variant_removes_only_the_example():
    variant = vision.build_annotation_instruction("no_example")
    assert "Example response" not in variant
    assert variant == vision.ANNOTATION_INSTRUCTION.replace(vision._EXAMPLE_BLOCK, "")
    assert len(vision.ANNOTATION_INSTRUCTION) - len(variant) == len(vision._EXAMPLE_BLOCK)
    assert variant.endswith("No markdown, no code fences, no additional text.")


def test_shuffled_vocabulary_keeps_the_labels_and_changes_the_order():
    shuffled = vision.shuffled_vocabulary()
    assert sorted(shuffled) == sorted(vision._PERCEPTIONS_VOCAB)
    assert shuffled != vision._PERCEPTIONS_VOCAB
    assert shuffled == vision.shuffled_vocabulary()          # fixed seed
    variant = vision.build_annotation_instruction("shuffled_vocab")
    assert len(variant) == len(vision.ANNOTATION_INSTRUCTION)
    assert variant != vision.ANNOTATION_INSTRUCTION
    assert vision.vocabulary_order("shuffled_vocab") == shuffled
    assert vision.vocabulary_order("published") == vision._PERCEPTIONS_VOCAB


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        vision.build_annotation_instruction("something_else")


def _state(condition, demographics, variant="published"):
    return {
        "persona_id": "p", "image_id": "i", "condition": condition,
        "persona_record": {"raw_demographics": demographics}, "prompt_variant": variant,
    }


def test_assembler_routes_every_condition():
    assert prompt_assembler(_state("baseline", PROFILE))["system_prompt"] == (
        vision.build_baseline_system_prompt(PROFILE)
    )
    nationality = prompt_assembler(_state("nationality", {"nationality": "Brazilian"}))
    assert "- Nationality: Brazilian" in nationality["system_prompt"]
    for condition in ("no_persona_think", "no_persona_no_think"):
        assert prompt_assembler(_state(condition, {}))["system_prompt"] == (
            vision.NO_PERSONA_SYSTEM_PROMPT
        )
    no_example = prompt_assembler(_state("baseline", PROFILE, "no_example"))
    assert "Example response" not in no_example["system_prompt"]


def test_assembler_defaults_to_the_published_variant_and_rejects_unknowns():
    state = _state("baseline", PROFILE)
    del state["prompt_variant"]
    assert prompt_assembler(state)["system_prompt"] == vision.build_baseline_system_prompt(PROFILE)
    with pytest.raises(ValueError):
        prompt_assembler(_state("full_persona", PROFILE))
    with pytest.raises(ValueError):
        prompt_assembler(_state("baseline", PROFILE, "bogus"))
