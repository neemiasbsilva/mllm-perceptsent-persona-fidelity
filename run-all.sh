#!/usr/bin/env bash

set -euo pipefail

SMALL_MODELS="${SMALL_MODELS:-Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it}"
LARGE_MODELS="${LARGE_MODELS:-google/gemma-4-31B-it Qwen/Qwen3.8-27B}"
LARGE_PRECISION="${LARGE_PRECISION:-4bit}"
LARGE_NEED_GIB="${LARGE_NEED_GIB:-24}"
THINKING_MODELS="${THINKING_MODELS:-Qwen/Qwen3-VL-8B-Thinking google/gemma-4-E4B-it}"
THINK_MAX_NEW_TOKENS="${HF_THINK_MAX_NEW_TOKENS:-4096}"
STEPS="${STEPS:-smoke smoke_reasoning fidelity serving_setup profiles}"
FINAL_PROFILE_SET="${FINAL_PROFILE_SET:-1000}"
HERE="$(cd "$(dirname "$0")" && pwd)"

is_large() { case " $LARGE_MODELS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
precision_of() { if is_large "$1"; then echo "$LARGE_PRECISION"; else echo bf16; fi; }
need_gib_of() { if is_large "$1"; then echo "$LARGE_NEED_GIB"; else echo 17; fi; }

run_stage() {
  local stage="$1" model="$2"
  echo ""
  echo "##### $stage  ::  $model  [$(precision_of "$model")]  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env MODEL="$model" PRECISION="$(precision_of "$model")" NEED_GIB="$(need_gib_of "$model")" \
    STAGES="$stage" PROFILE_SET="$FINAL_PROFILE_SET" bash "$HERE/run-extension.sh"
}

cd "$HERE"
echo "=== Persona-fidelity queue: $STEPS ==="
echo "  Small models : $SMALL_MODELS  [bf16]"
echo "  Large models : $LARGE_MODELS  [$LARGE_PRECISION]"

for STEP in $STEPS; do
  case "$STEP" in
    smoke)
      for MODEL in $SMALL_MODELS $LARGE_MODELS; do
        echo ""
        echo "##### smoke  ::  $MODEL  [$(precision_of "$MODEL")]"
        uv run python scripts/smoke_test_model.py --model "$MODEL" --precision "$(precision_of "$MODEL")"
      done
      ;;
    smoke_reasoning)
      for MODEL in $THINKING_MODELS; do
        echo ""
        echo "##### smoke  ::  $MODEL  [bf16, reasoning, $THINK_MAX_NEW_TOKENS tokens]"
        HF_THINK_MAX_NEW_TOKENS="$THINK_MAX_NEW_TOKENS" \
          uv run python scripts/smoke_test_model.py --model "$MODEL" --think
      done
      ;;
    fidelity|profiles)
      for MODEL in $SMALL_MODELS $LARGE_MODELS; do
        run_stage "$STEP" "$MODEL"
      done
      ;;
    serving_setup)
      echo ""
      echo "##### serving setup  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
      HF_THINK_MAX_NEW_TOKENS="$THINK_MAX_NEW_TOKENS" bash "$HERE/run-serving-setup-check.sh"
      ;;
    *) echo "ERROR: unknown step '$STEP' (smoke, smoke_reasoning, fidelity, serving_setup, profiles)" >&2; exit 1 ;;
  esac
done

echo ""
echo "=== Queue complete $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
