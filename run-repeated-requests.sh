#!/usr/bin/env bash

set -euo pipefail

MODELS="${MODELS:-Qwen/Qwen3-VL-8B-Instruct google/gemma-4-31B-it Qwen/Qwen3.8-27B}"
LARGE_MODELS="${LARGE_MODELS:-google/gemma-4-31B-it Qwen/Qwen3.8-27B}"
LARGE_PRECISION="${LARGE_PRECISION:-4bit}"
LARGE_NEED_GIB="${LARGE_NEED_GIB:-24}"
REPEATS="${REPEATS:-20}"
HERE="$(cd "$(dirname "$0")" && pwd)"

export OUT_ROOT="${OUT_ROOT:-outputs/repeated_requests}"
export STAGES="profiles"
export PROFILE_SET="${PROFILE_SET:-0050}"
export PROFILE_PERSONAS="data/personas/profiles_24_repeated_${REPEATS}.jsonl"
export LABEL_PROBS="${LABEL_PROBS:-0}"
export LIMIT="${LIMIT:-}"

is_large() { case " $LARGE_MODELS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
precision_of() { if is_large "$1"; then echo "$LARGE_PRECISION"; else echo bf16; fi; }
need_gib_of() { if is_large "$1"; then echo "$LARGE_NEED_GIB"; else echo 17; fi; }

cd "$HERE"
echo "=== Repeated requests: every profile $REPEATS times on image set $PROFILE_SET ==="
echo "  Models  : $MODELS"
echo "  Personas: $PROFILE_PERSONAS"
echo "  Output  : $OUT_ROOT"

if [ ! -f "$PROFILE_PERSONAS" ]; then
  uv run python scripts/build_extension_personas.py --repeats "$REPEATS"
fi

for MODEL in $MODELS; do
  echo ""
  echo "##### repeated requests  ::  $MODEL  [$(precision_of "$MODEL")]  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env MODEL="$MODEL" PRECISION="$(precision_of "$MODEL")" NEED_GIB="$(need_gib_of "$MODEL")" \
    bash "$HERE/run-extension.sh"
done

echo ""
echo "=== Repeated requests complete: $OUT_ROOT  $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
