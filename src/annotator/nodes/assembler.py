"""Node: prompt_assembler.

Constructs the system prompt from the persona record, the condition and the
prompt variant, and stores it in ``state['system_prompt']``.
"""

from annotator.prompts.vision import build_system_prompt
from annotator.state import AnnotationState, CONDITIONS, PROMPT_VARIANTS
from persona_generator.logging_config import get_logger

log = get_logger(__name__)


def prompt_assembler(state: AnnotationState) -> AnnotationState:
    """Assemble the system prompt for this (persona, condition) pair.

    Args:
        state: Must have ``condition`` and ``persona_record`` set.
               ``prompt_variant`` defaults to ``published``.

    Returns:
        Updated state with ``system_prompt`` populated.

    Raises:
        ValueError: If ``condition`` or ``prompt_variant`` is not an expected value.
    """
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
