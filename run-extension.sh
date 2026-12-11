#!/usr/bin/env bash

set -euo pipefail

MODEL="${MODEL:?set MODEL to a HuggingFace repo id}"
PRECISION="${PRECISION:-bf16}"
TEMPERATURE="${TEMPERATURE:-0.1}"
THINK="${THINK:-0}"
PROMPT_VARIANT="${PROMPT_VARIANT:-published}"
LABEL_PROBS="${LABEL_PROBS:-1}"
STAGES="${STAGES:-fidelity profiles}"
PROFILE_SET="${PROFILE_SET:-0300}"
NEED_GIB="${NEED_GIB:-17}"
OUT_ROOT="${OUT_ROOT:-outputs/extension}"
LIMIT="${LIMIT:-}"
PUSH_DEFAULT=1; [ -n "$LIMIT" ] && PUSH_DEFAULT=0
PUSH="${PUSH:-$PUSH_DEFAULT}"

FIDELITY_IDS="data/image_sets/fidelity.txt"
PROFILE_IDS="data/image_sets/profiles_${PROFILE_SET}.txt"
NATIONALITY_PERSONAS="data/personas/nationality.jsonl"
PROFILE_PERSONAS="${PROFILE_PERSONAS:-data/personas/profiles_24.jsonl}"

THINK_TAG="nothink"; THINK_ARG="--no-think"
if [ "$THINK" = "1" ]; then THINK_TAG="think"; THINK_ARG="--think"; fi
TAG="$(basename "$MODEL" | tr ':/.' '___')__${PRECISION}__t$(echo "$TEMPERATURE" | tr -d '.')__${THINK_TAG}"
[ "$PROMPT_VARIANT" = "published" ] || TAG="${TAG}__${PROMPT_VARIANT}"
OUT_DIR="$OUT_ROOT/$TAG"

LIMIT_ARG=""; [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
PROBS_ARG=""; [ "$LABEL_PROBS" = "1" ] && PROBS_ARG="--label-probs"

COMMON_ARGS="--backend hf --model $MODEL --precision $PRECISION --temperature $TEMPERATURE \
  --prompt-variant $PROMPT_VARIANT --max-concurrent 1 --output-dir $OUT_DIR $PROBS_ARG $LIMIT_ARG"

echo "=== Journal extension run ==="
echo "  Model       : $MODEL   [$PRECISION]"
echo "  Temperature : $TEMPERATURE    Reasoning: $THINK_TAG    Prompt: $PROMPT_VARIANT"
echo "  Stages      : $STAGES    (profile set: $PROFILE_SET)"
echo "  Label probs : $LABEL_PROBS"
echo "  Output      : $OUT_DIR"
echo "  Push to Hub : $PUSH"
[ -n "$LIMIT" ] && echo "  [SMOKE TEST] Limit: $LIMIT requests per stage"
echo ""

. "$(dirname "$0")/preflight.sh"

for f in "$NATIONALITY_PERSONAS" "$PROFILE_PERSONAS"; do
  [ -f "$f" ] || { echo "ERROR: $f not found. Run: uv run python scripts/build_extension_personas.py" >&2; exit 1; }
done
case " $STAGES " in *" fidelity "*) preflight_image_ids "$FIDELITY_IDS" ;; esac
case " $STAGES " in *" profiles "*|*" no_persona_profiles "*) preflight_image_ids "$PROFILE_IDS" ;; esac
if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
  preflight_gpu_free "$NEED_GIB"
fi
preflight_backend hf "$MODEL"
if [ "$PUSH" = "1" ]; then preflight_hub_push; fi

OUTPUTS=""

case " $STAGES " in *" fidelity "*)
  echo ""
  echo "--- Fidelity: nationality personas  ->  $OUT_DIR"
  uv run python scripts/run_annotation.py \
    --condition nationality \
    --personas-jsonl "$NATIONALITY_PERSONAS" \
    --image-ids-file "$FIDELITY_IDS" \
    --order image \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_nationality.jsonl"

  echo ""
  echo "--- Fidelity: no persona, same images  ->  $OUT_DIR"
  uv run python scripts/run_annotation_no_persona.py \
    --image-ids-file "$FIDELITY_IDS" \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_no_persona_${THINK_TAG/nothink/no_think}.jsonl"
  if [ "$PUSH" = "1" ]; then push_run_dir "$OUT_DIR"; fi
;; esac

case " $STAGES " in *" profiles "*)
  echo ""
  PROFILE_COUNT="$(grep -c . "$PROFILE_PERSONAS")"
  echo "--- Profiles: $PROFILE_COUNT personas of $PROFILE_PERSONAS on set $PROFILE_SET  ->  $OUT_DIR"
  uv run python scripts/run_annotation.py \
    --condition baseline \
    --personas-jsonl "$PROFILE_PERSONAS" \
    --image-ids-file "$PROFILE_IDS" \
    --n-personas "$PROFILE_COUNT" \
    --order image \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_baseline.jsonl"
  if [ "$PUSH" = "1" ]; then push_run_dir "$OUT_DIR"; fi
;; esac

case " $STAGES " in *" no_persona_profiles "*)
  echo ""
  echo "--- No persona on profile set $PROFILE_SET  ->  $OUT_DIR"
  uv run python scripts/run_annotation_no_persona.py \
    --image-ids-file "$PROFILE_IDS" \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_no_persona_${THINK_TAG/nothink/no_think}.jsonl"
  if [ "$PUSH" = "1" ]; then push_run_dir "$OUT_DIR"; fi
;; esac

echo ""
echo "=== Complete ==="
report_output $OUTPUTS
echo "  Manifest: $OUT_DIR/run_manifest.json"
