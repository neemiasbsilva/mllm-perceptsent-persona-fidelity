#!/usr/bin/env bash
# Serving-setup check (docs/jisa_extension_plan.md, section 3.7).
#
# The workshop reported 77% extreme labels for Qwen3-VL-8B under Ollama; the
# same profiles and images give 41% under transformers.  This script changes
# ONE thing at a time from the main-run setup, on the 50 workshop images with
# the two small models, so the difference can be attributed.
#
# Reference arm (not run here): the main run itself, i.e.
#   MODEL=... STAGES="profiles no_persona_profiles" PROFILE_SET=0050 bash run-extension.sh
# which run-extension.sh already produces as part of the profile sets.
#
# Arms
#   reasoning       reasoning on (Qwen needs its Thinking checkpoint)
#   4bit            4-bit weights
#   t00, t07        temperature 0 and 0.7 (main run: 0.1)
#   no_example      the prompt without its single example answer
#   shuffled_vocab  the perception vocabulary in a shuffled order
#
# About 15 GPU-hours for both models; the two reasoning arms take most of it.
#
# ENV
#   MODELS="Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it"
#   QWEN_THINKING_MODEL="Qwen/Qwen3-VL-8B-Thinking"   used for Qwen's reasoning arm
#   ARMS="reasoning 4bit t00 t07 no_example shuffled_vocab"
#   LIMIT=                                            cap requests (smoke testing)

set -euo pipefail

MODELS="${MODELS:-Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it}"
QWEN_THINKING_MODEL="${QWEN_THINKING_MODEL:-Qwen/Qwen3-VL-8B-Thinking}"
ARMS="${ARMS:-reasoning 4bit t00 t07 no_example shuffled_vocab}"
export OUT_ROOT="${OUT_ROOT:-outputs/serving_setup}"
export STAGES="profiles no_persona_profiles"
export PROFILE_SET="0050"
export LIMIT="${LIMIT:-}"

run_arm() {
  # $1 = model, remaining = VAR=value overrides for run-extension.sh
  local model="$1"; shift
  echo ""
  echo "##### $model  ::  $*"
  env MODEL="$model" "$@" bash "$(dirname "$0")/run-extension.sh"
}

for MODEL in $MODELS; do
  for ARM in $ARMS; do
    case "$ARM" in
      reasoning)
        # The reasoning block precedes the answer, so the token cap must cover both.
        THINK_MODEL="$MODEL"
        case "$MODEL" in Qwen/Qwen3-VL-8B-Instruct) THINK_MODEL="$QWEN_THINKING_MODEL" ;; esac
        run_arm "$THINK_MODEL" THINK=1 HF_THINK_MAX_NEW_TOKENS="${HF_THINK_MAX_NEW_TOKENS:-4096}"
        ;;
      4bit)           run_arm "$MODEL" PRECISION=4bit ;;
      t00)            run_arm "$MODEL" TEMPERATURE=0.0 ;;
      t07)            run_arm "$MODEL" TEMPERATURE=0.7 ;;
      no_example)     run_arm "$MODEL" PROMPT_VARIANT=no_example ;;
      shuffled_vocab) run_arm "$MODEL" PROMPT_VARIANT=shuffled_vocab ;;
      *) echo "ERROR: unknown arm '$ARM'" >&2; exit 1 ;;
    esac
  done
done

echo ""
echo "=== Serving-setup check complete: $OUT_ROOT ==="
