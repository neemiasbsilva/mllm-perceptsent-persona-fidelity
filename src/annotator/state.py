from typing import TypedDict


SENTIMENT_LABELS = (
    "Positive",
    "SlightlyPositive",
    "Neutral",
    "SlightlyNegative",
    "Negative",
)

CONDITIONS = ("baseline", "nationality", "no_persona_think", "no_persona_no_think")

PERSONA_CONDITIONS = ("baseline", "nationality")

PROMPT_VARIANTS = ("published", "no_example", "shuffled_vocab")


class AnnotationState(TypedDict):
    persona_id: str
    image_id: str

    condition: str

    persona_record: dict

    prompt_variant: str

    image_b64: str

    system_prompt: str

    predicted_sentiment: str

    predicted_perceptions: list[str]

    caption: str

    justification: str

    raw_response: str

    parse_retries: int

    label_scores: dict | None

    generation: dict
