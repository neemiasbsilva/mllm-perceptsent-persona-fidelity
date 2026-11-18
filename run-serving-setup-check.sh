#!/usr/bin/env bash

set -euo pipefail

MODELS="${MODELS:-Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it}"
QWEN_THINKING_MODEL="${QWEN_THINKING_MODEL:-Qwen/Qwen3-VL-8B-Thinking}"
ARMS="${ARMS:-reasoning 4bit t00 t07 no_example shuffled_vocab}"
export OUT_ROOT="${OUT_ROOT:-outputs/serving_setup}"
export STAGES="profiles no_persona_profiles"
export PROFILE_SET="0050"
export LIMIT="${LIMIT:-}"

run_arm() {
  local model="$1"; shift
  echo ""
  echo "##### $model  ::  $*"
  env MODEL="$model" "$@" bash "$(dirname "$0")/run-extension.sh"
}

for MODEL in $MODELS; do
  for ARM in $ARMS; do
    case "$ARM" in
      reasoning)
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
