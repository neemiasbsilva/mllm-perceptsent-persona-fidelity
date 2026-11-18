from annotator.prompts.vision import build_system_prompt
from annotator.state import AnnotationState, CONDITIONS, PROMPT_VARIANTS
from annotator.logging_config import get_logger

log = get_logger(__name__)


def prompt_assembler(state: AnnotationState) -> AnnotationState:
    condition = state["condition"]
    persona = state["persona_record"]
    variant = state.get("prompt_variant") or "published"

    if condition not in CONDITIONS:
        raise ValueError(
            f"Unknown condition '{condition}'. Expected one of {CONDITIONS}."
        )
    if variant not in PROMPT_VARIANTS:
        raise ValueError(
            f"Unknown prompt variant '{variant}'. Expected one of {PROMPT_VARIANTS}."
        )

    system_prompt = build_system_prompt(
        condition, persona.get("raw_demographics") or {}, variant
    )

    log.debug(
        "prompt_assembler_complete",
        persona_id=state["persona_id"],
        image_id=state["image_id"],
        condition=condition,
        prompt_variant=variant,
        prompt_chars=len(system_prompt),
    )

    return {**state, "system_prompt": system_prompt}
