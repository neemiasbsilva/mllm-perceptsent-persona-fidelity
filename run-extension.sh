#!/usr/bin/env bash
# Journal-extension runs for ONE model (docs/jisa_extension_plan.md, sections 3.1,
# 3.2 and 3.5).  Run it once per model; every arm gets its own output directory.
#
# Stages
#   fidelity   BR persona and its counterpart on data/image_sets/fidelity.txt
#              (3,296 images), then no persona on the same images.
#   profiles   The 24 workshop profiles on data/image_sets/profiles_<N>.txt.
#              The sets are nested and the run resumes, so PROFILE_SET=0300
#              followed by PROFILE_SET=1000 only adds the 700 new images.
#   no_persona_profiles
#              No persona on the profile set.  Only for arms that skip the
#              fidelity stage, whose image set already contains the profile sets.
#
# Main-run setup (the defaults): full precision, no reasoning, temperature 0.1,
# the published prompt, one request per condition and image, label
# probabilities stored with every annotation.
#
# Run the smoke test first, every time a model or a setting is new:
#   uv run python scripts/smoke_test_model.py --model "$MODEL" --precision "$PRECISION"
#
# ENV
#   MODEL=                     HF repo id (required), e.g. google/gemma-4-31B-it
#   PRECISION=bf16             4bit for the 27B to 31B models on a 32 GB card
#   TEMPERATURE=0.1
#   THINK=0                    1 requests reasoning (needs a larger token budget)
#   PROMPT_VARIANT=published   no_example | shuffled_vocab (serving-setup check)
#   LABEL_PROBS=1              0 skips the label-probability passes
#   STAGES="fidelity profiles"
#   PROFILE_SET=0300           0050 | 0300 | 1000
#   NEED_GIB=17                VRAM the model needs; raise it for the large models
#   OUT_ROOT=outputs/extension
#   LIMIT=                     cap requests per stage (smoke testing)
#
# Examples
#   MODEL=google/gemma-4-E4B-it bash run-extension.sh
#   MODEL=Qwen/Qwen3-VL-8B-Instruct PROFILE_SET=1000 STAGES=profiles bash run-extension.sh
#   MODEL=google/gemma-4-31B-it PRECISION=4bit NEED_GIB=24 bash run-extension.sh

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

FIDELITY_IDS="data/image_sets/fidelity.txt"
PROFILE_IDS="data/image_sets/profiles_${PROFILE_SET}.txt"
NATIONALITY_PERSONAS="data/personas/nationality.jsonl"
PROFILE_PERSONAS="data/personas/profiles_24.jsonl"

# One directory per arm.  Annotation IDs do not encode the model or its
# settings, so two arms in one directory would be mixed up by the resume logic;
# the run manifest refuses that, and the tag keeps it from being attempted.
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
[ -n "$LIMIT" ] && echo "  [SMOKE TEST] Limit: $LIMIT requests per stage"
echo ""

# shellcheck source=preflight.sh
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
;; esac

case " $STAGES " in *" profiles "*)
  echo ""
  echo "--- Profiles: 24 workshop profiles on set $PROFILE_SET  ->  $OUT_DIR"
  uv run python scripts/run_annotation.py \
    --condition baseline \
    --personas-jsonl "$PROFILE_PERSONAS" \
    --image-ids-file "$PROFILE_IDS" \
    --n-personas 24 \
    --order image \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_baseline.jsonl"
;; esac

case " $STAGES " in *" no_persona_profiles "*)
  echo ""
  echo "--- No persona on profile set $PROFILE_SET  ->  $OUT_DIR"
  uv run python scripts/run_annotation_no_persona.py \
    --image-ids-file "$PROFILE_IDS" \
    $THINK_ARG $COMMON_ARGS
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_no_persona_${THINK_TAG/nothink/no_think}.jsonl"
;; esac

echo ""
echo "=== Complete ==="
report_output $OUTPUTS
echo "  Manifest: $OUT_DIR/run_manifest.json"
