#!/usr/bin/env bash
# Temperature 0.0 ablation, both models, HuggingFace backend
#
# Addresses reviewer note 2 in new_paper.tex: "Maybe run an extra experiment
# with temperature 0? Today it is 0.1."  Both the paper's own model
# (Qwen3-VL-8B) and the gemma4 sanity-check model are re-run at T=0.0 on the
# same personas and the same 50 images, so the only variable that changes
# against the published corpus is the decoding temperature.
#
# Each model runs two conditions, because a persona arm without its own
# no-persona reference at the same temperature cannot be read: the persona
# effect is the *difference* between them, and comparing a T=0.0 persona run
# against the published T=0.1 no-persona baseline would confound temperature
# with persona conditioning.
#
#   persona     — the two profiles differing only in economic_status
#   no_persona  — the neutral-observer prompt over the same 50 images
#
# Backend is HuggingFace/PyTorch for both models.  Besides being faster here
# than Ollama (~1.3 s vs ~2.8 s per annotation for gemma4), it is the only
# backend that makes T=0.0 unambiguous: `do_sample=False` is genuine greedy
# decoding, whereas an Ollama temperature of 0 still runs the sampler.
#
#   ⚠ WHAT TO EXPECT AT T=0.0
#   Greedy decoding is deterministic, and all agents of a profile share one
#   system prompt — so they produce *identical* annotations.  Within-persona
#   convergence is then trivially 1.0 and carries no information.  That is the
#   point of the ablation, but it also means replicate agents are redundant:
#   AGENTS_PER_PROFILE defaults to 5 rather than 50, cutting the run 10x with
#   no loss of signal.  Set AGENTS_PER_PROFILE=50 for exact symmetry with the
#   T=0.1 arm if the paper needs matched group sizes.  For the same reason
#   NP_RUNS defaults to 1: repeated no-persona passes would be byte-identical.
#
# ENV overrides:
#   MODELS="google/gemma-4-E4B-it Qwen/Qwen3-VL-8B-Instruct"
#   AGENTS_PER_PROFILE=5     — see note above; 50 for full symmetry
#   NP_RUNS=1                — no-persona passes over the image set
#   STAGES="persona no_persona"
#   MAX_CONCURRENT=1         — HF generation is sequential; leave at 1
#   LIMIT=                   — cap triples (smoke testing)
#   SKIP_GPU_CHECK=1         — bypass the "is the GPU free" preflight
#   DIMENSION=economic_status
#   FIX="gender=Female,political_spectrum=Conservative,personality=Analytical"

set -euo pipefail

MODELS="${MODELS:-google/gemma-4-E4B-it Qwen/Qwen3-VL-8B-Instruct}"
AGENTS_PER_PROFILE="${AGENTS_PER_PROFILE:-5}"
NP_RUNS="${NP_RUNS:-1}"
STAGES="${STAGES:-persona no_persona}"
MAX_CONCURRENT="${MAX_CONCURRENT:-1}"
LIMIT="${LIMIT:-}"
DIMENSION="${DIMENSION:-economic_status}"
FIX="${FIX:-gender=Female,political_spectrum=Conservative,personality=Analytical}"

TEMPERATURE=0.0
BASELINE_JSONL="outputs/qwen-vl/annotations_baseline.jsonl"
SUBSET_JSONL="outputs/personas_${DIMENSION}_t0.jsonl"
N_PERSONAS=$(( AGENTS_PER_PROFILE * 2 ))

LIMIT_ARG=""
[ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"

echo "=== Temperature 0.0 ablation (reviewer note 2) ==="
echo "  Models       : $MODELS"
echo "  Backend      : hf (greedy, do_sample=False)"
echo "  Temperature  : $TEMPERATURE"
echo "  Stages       : $STAGES"
echo "  Agents/level : $AGENTS_PER_PROFILE   (${N_PERSONAS} personas x 50 images)"
echo "  No-persona   : $NP_RUNS run(s) x 50 images"
echo "  Dimension    : $DIMENSION   (holding $FIX)"
[ -n "$LIMIT" ] && echo "  [SMOKE TEST] Limit: $LIMIT triples"
echo ""

# shellcheck source=preflight.sh
. "$(dirname "$0")/preflight.sh"

preflight_common "$BASELINE_JSONL"
[ "${SKIP_GPU_CHECK:-0}" = "1" ] || preflight_gpu_free 17
for M in $MODELS; do
  preflight_backend hf "$M"
done
build_subset "$DIMENSION" "$FIX" "$AGENTS_PER_PROFILE" "$SUBSET_JSONL"

PERSONA_OUTPUTS=""
ALL_OUTPUTS=""

for MODEL in $MODELS; do
  TAG=$(basename "$MODEL" | tr ':/.' '___')_t00
  OUT_DIR="outputs/$TAG"

  case " $STAGES " in *" persona "*)
    echo ""
    echo "--- Persona: $MODEL @ T=$TEMPERATURE  ->  $OUT_DIR"
    uv run python scripts/run_annotation.py \
      --condition baseline \
      --backend hf \
      --model "$MODEL" \
      --temperature "$TEMPERATURE" \
      --personas-jsonl "$SUBSET_JSONL" \
      --images-from-jsonl "$BASELINE_JSONL" \
      --n-personas "$N_PERSONAS" --n-images 50 \
      --max-concurrent "$MAX_CONCURRENT" \
      --output-dir "$OUT_DIR" \
      $LIMIT_ARG
    PERSONA_OUTPUTS="$PERSONA_OUTPUTS $OUT_DIR/annotations_baseline.jsonl"
    ALL_OUTPUTS="$ALL_OUTPUTS $OUT_DIR/annotations_baseline.jsonl"
  ;; esac

  case " $STAGES " in *" no_persona "*)
    echo ""
    echo "--- No-persona: $MODEL @ T=$TEMPERATURE  ->  $OUT_DIR"
    # think/no-think is an Ollama runtime switch with no HF equivalent, so a
    # single pass is produced here rather than the two published variants.
    uv run python scripts/run_annotation_no_persona.py \
      --no-think \
      --backend hf \
      --model "$MODEL" \
      --temperature "$TEMPERATURE" \
      --baseline-jsonl "$BASELINE_JSONL" \
      --n-runs "$NP_RUNS" \
      --max-concurrent "$MAX_CONCURRENT" \
      --output-dir "$OUT_DIR" \
      $LIMIT_ARG
    ALL_OUTPUTS="$ALL_OUTPUTS $OUT_DIR/annotations_no_persona_no_think.jsonl"
  ;; esac
done

# Greedy decoding must reproduce byte-identical text for agents that share a
# profile.  If it does not, temperature is not reaching the model and the whole
# ablation is measuring noise instead of determinism.
if [ -n "$PERSONA_OUTPUTS" ]; then
  echo ""
  echo "--- Determinism check"
  for f in $PERSONA_OUTPUTS; do
    [ -e "$f" ] || continue
    uv run python - "$f" <<'PY'
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
groups = defaultdict(set)
for r in rows:
    key = (r["raw_demographics"].get("economic_status"), r["image_id"])
    groups[key].add(r["caption"])
multi = [k for k, v in groups.items() if len(v) > 1]
total = len(groups)
print(f"  {sys.argv[1]}")
print(f"    {total} (profile, image) groups | "
      f"{total - len(multi)} fully deterministic | {len(multi)} divergent")
if multi:
    print(f"    NOTE: {len(multi)} groups vary at T=0. Expected 0 under greedy "
          f"decoding — check that --temperature reached the model.")
PY
  done
fi

echo ""
echo "=== Complete ==="
report_output $ALL_OUTPUTS
echo ""
echo "Next: bash prepare-comparison-set.sh"
echo "      bash scripts/sync_to_paper_repo.sh"
