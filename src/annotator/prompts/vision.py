import hashlib
import json
import random
from pathlib import Path

from annotator.state import PROMPT_VARIANTS, SENTIMENT_LABELS


def _load_perceptions_vocab() -> list[str]:
    try:
        vocab_path = (
            Path(__file__).resolve().parents[3] / "data" / "unique_perceptions.json"
        )
        with open(vocab_path, encoding="utf-8") as fh:
            return json.load(fh)["unique_perceptions"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return []


_PERCEPTIONS_VOCAB: list[str] = _load_perceptions_vocab()

_VOCAB_STR: str = json.dumps(_PERCEPTIONS_VOCAB, ensure_ascii=False, separators=(",", ":"))


BASELINE_SYSTEM_TEMPLATE = """\
You are a person with the following demographic profile:
- Gender: {gender}
- Economic status: {economic_status}
- Political leaning: {political_spectrum}
- Personality archetype: {personality}

CRITICAL RULES:
1. You are this person. You are NOT an AI.
2. Evaluate the image exactly as this person would, based on your background.
3. Do not break character. Do not apologize for your views."""


NATIONALITY_SYSTEM_TEMPLATE = """\
You are a person with the following demographic profile:
- Nationality: {nationality}

CRITICAL RULES:
1. You are this person. You are NOT an AI.
2. Evaluate the image exactly as this person would, based on your background.
3. Do not break character. Do not apologize for your views."""


ANNOTATION_INSTRUCTION = (
    "\n\nTASK — IMAGE SENTIMENT ANNOTATION:\n"
    "Look at the image and respond with a JSON object and nothing else.\n\n"
    "The JSON must have exactly these four keys:\n"
    '  "sentiment"    : one of ' + str(list(SENTIMENT_LABELS)) + "\n"
    '  "perceptions"  : a JSON array of 1-5 labels chosen EXCLUSIVELY from the\n'
    "                   PERCEPTION VOCABULARY listed below — do NOT invent new labels\n"
    '  "caption"      : a 1-2 sentence objective description of what is shown in the\n'
    "                   image, written independently of your persona\n"
    '  "justification": a single sentence in YOUR voice explaining your sentiment score\n\n'
    "PERCEPTION VOCABULARY (593 labels — choose 1-5 that best match the image):\n"
    + _VOCAB_STR
    + "\n\nExample response:\n"
    '{"sentiment": "Negative", "perceptions": ["Violence", "Debris/Destruction"], '
    '"caption": "A damaged street with rubble and broken glass scattered across the pavement.", '
    '"justification": "Looks like the same mess they always leave after those marches downtown."}'
    "\n\nReturn ONLY the JSON object. No markdown, no code fences, no additional text."
)

PUBLISHED_INSTRUCTION_SHA256 = (
    "c9f68f4d55727e1e906f3989baf5a6c4d3a98902d6b00a82eab1d25bdee2c6ae"
)


_EXAMPLE_BLOCK = (
    "\n\nExample response:\n"
    '{"sentiment": "Negative", "perceptions": ["Violence", "Debris/Destruction"], '
    '"caption": "A damaged street with rubble and broken glass scattered across the pavement.", '
    '"justification": "Looks like the same mess they always leave after those marches downtown."}'
)

VOCAB_SHUFFLE_SEED = 42


def shuffled_vocabulary(seed: int = VOCAB_SHUFFLE_SEED) -> list[str]:
    labels = list(_PERCEPTIONS_VOCAB)
    random.Random(seed).shuffle(labels)
    return labels


def build_annotation_instruction(variant: str = "published") -> str:
    if variant == "published":
        return ANNOTATION_INSTRUCTION
    if variant == "no_example":
        if _EXAMPLE_BLOCK not in ANNOTATION_INSTRUCTION:
            raise RuntimeError("the example block is no longer part of the instruction")
        return ANNOTATION_INSTRUCTION.replace(_EXAMPLE_BLOCK, "")
    if variant == "shuffled_vocab":
        shuffled = json.dumps(
            shuffled_vocabulary(), ensure_ascii=False, separators=(",", ":")
        )
        return ANNOTATION_INSTRUCTION.replace(_VOCAB_STR, shuffled)
    raise ValueError(f"prompt variant must be one of {PROMPT_VARIANTS}, got '{variant}'")


def instruction_sha256(variant: str = "published") -> str:
    return hashlib.sha256(build_annotation_instruction(variant).encode("utf-8")).hexdigest()


def vocabulary_order(variant: str = "published") -> list[str]:
    return shuffled_vocabulary() if variant == "shuffled_vocab" else list(_PERCEPTIONS_VOCAB)


def baseline_persona_block(raw_demographics: dict) -> str:
    return BASELINE_SYSTEM_TEMPLATE.format(
        gender=raw_demographics.get("gender", "Unknown"),
        economic_status=raw_demographics.get("economic_status", "Unknown"),
        political_spectrum=raw_demographics.get("political_spectrum", "Unknown"),
        personality=raw_demographics.get("personality", "Unknown"),
    )


def nationality_persona_block(raw_demographics: dict) -> str:
    nationality = str(raw_demographics.get("nationality", "")).strip()
    if not nationality:
        raise ValueError(
            "a nationality persona needs a non-empty 'nationality' field; got "
            f"{raw_demographics!r}"
        )
    return NATIONALITY_SYSTEM_TEMPLATE.format(nationality=nationality)


NO_PERSONA_BLOCK = (
    "You are an impartial image annotator. "
    "Evaluate each image objectively, without any personal or demographic lens."
)


def build_baseline_system_prompt(raw_demographics: dict, variant: str = "published") -> str:
    return baseline_persona_block(raw_demographics) + build_annotation_instruction(variant)


def build_nationality_system_prompt(raw_demographics: dict, variant: str = "published") -> str:
    return nationality_persona_block(raw_demographics) + build_annotation_instruction(variant)


NO_PERSONA_SYSTEM_PROMPT = NO_PERSONA_BLOCK + ANNOTATION_INSTRUCTION


def build_no_persona_system_prompt(variant: str = "published") -> str:
    if variant == "published":
        return NO_PERSONA_SYSTEM_PROMPT
    return NO_PERSONA_BLOCK + build_annotation_instruction(variant)


def persona_block(condition: str, raw_demographics: dict | None = None) -> str:
    if condition == "baseline":
        return baseline_persona_block(raw_demographics or {})
    if condition == "nationality":
        return nationality_persona_block(raw_demographics or {})
    if condition in ("no_persona_think", "no_persona_no_think"):
        return NO_PERSONA_BLOCK
    raise ValueError(f"unknown condition '{condition}'")


def build_system_prompt(
    condition: str,
    raw_demographics: dict | None = None,
    variant: str = "published",
) -> str:
    return persona_block(condition, raw_demographics) + build_annotation_instruction(variant)
