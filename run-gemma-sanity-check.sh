#!/usr/bin/env bash
# gemma4 sanity check at the published temperature (0.1)
#
# Addresses reviewer note 1 in new_paper.tex: "run an extra small model as a
# sanity check. Perhaps gemma 4b?"  The model is gemma4:e4b — google/gemma-4-E4B-it,
# ~4B effective parameters, the same checkpoint culture-mllm registers as gemma4_e4b.
#
# PUBLISHED_PARITY makes this arm match the generation settings that actually
# produced outputs/qwen-vl/annotations_baseline.jsonl, so the two are comparable:
#
#     temperature   0.1        applied
#     num_predict   -1         applied  (unlimited)
#     think         not set    ChatOllama dropped it; model default was used
#     num_ctx       not set    ChatOllama dropped it; Ollama default was used
#     seed          not set    ChatOllama dropped it
#
# The three unset parameters are deliberate.  "Correcting" them would make this
# run differ from the corpus it is meant to be compared with, turning a model
# comparison into a model-plus-configuration comparison.
#
# Backend defaults to HF bf16 — ~2x faster than Ollama here (~1.3 s vs ~2.8 s
# per annotation) and identical in everything parity controls: same personas,
# same images, same prompt, same retry ladder, same temperature, and a token
# cap raised so it never binds.  The one difference it cannot erase is weight
# precision (bf16 vs the published Q4_K_M); report that alongside the results.
#
# For a bit-exact match of the published knobs, including quantisation:
#     BACKEND=ollama MODEL=gemma4:e4b bash run-gemma-sanity-check.sh
#
# For the temperature-0 arm across both models, see run-temperature0-ablation.sh.
#
# Scope: a full replication of the published experiment — all 1,200 personas
# (24 profiles x 50 agents) against the same 50 images, so this arm compares
# directly against outputs/qwen-vl/annotations_baseline.jsonl with no
# subsetting on either side.  60,000 calls, roughly 25 h at ~1.5 s each.
#
# Only the temperature-0 arm (run-temperature0-ablation.sh) narrows to the economic_status
# subset, where greedy decoding makes the full population redundant.
#
# ENV overrides:
#   MODEL="google/gemma-4-E4B-it"   — HF repo id (or Ollama tag when BACKEND=ollama)
#   BACKEND=hf                      — "ollama" for the quantised published path
#   PUBLISHED_PARITY=1              — 0 to use the corrected parameter set
#   TEMPERATURE=0.1                 — published temperature
#   MAX_CONCURRENT=1                — HF generation is sequential; leave at 1
#   NP_RUNS=5                       — no-persona passes over the image set
#   STAGES="persona no_persona"
#   LIMIT=                          — cap triples (smoke testing)
#   N_PERSONAS=1200                 — full published population

set -euo pipefail

MODEL="${MODEL:-google/gemma-4-E4B-it}"
BACKEND="${BACKEND:-hf}"
PUBLISHED_PARITY="${PUBLISHED_PARITY:-1}"
TEMPERATURE="${TEMPERATURE:-0.1}"
NP_RUNS="${NP_RUNS:-5}"
STAGES="${STAGES:-persona no_persona}"
MAX_CONCURRENT="${MAX_CONCURRENT:-1}"
LIMIT="${LIMIT:-}"
N_PERSONAS="${N_PERSONAS:-1200}"

BASELINE_JSONL="outputs/qwen-vl/annotations_baseline.jsonl"
PERSONAS_JSONL="outputs/personas_baseline.jsonl"

LIMIT_ARG=""
[ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"

TAG=$(basename "$MODEL" | tr ':/.' '___')_t$(echo "$TEMPERATURE" | tr -d '.')
[ "$PUBLISHED_PARITY" = "1" ] || TAG="${TAG}_${BACKEND}"
OUT_DIR="outputs/$TAG"

echo "=== gemma4 sanity check (reviewer note 1) ==="
PARITY_ARG=""
PARITY_LABEL="corrected params"
if [ "$PUBLISHED_PARITY" = "1" ]; then
  PARITY_ARG="--published-parity"
  PARITY_LABEL="published parity (matches annotations_baseline.jsonl)"
fi

echo "  Model       : $MODEL   [backend: $BACKEND]"
echo "  Config      : $PARITY_LABEL"
echo "  Temperature : $TEMPERATURE"
echo "  Stages      : $STAGES"
echo "  Personas    : $N_PERSONAS (full published population) x 50 images"
echo "  No-persona  : $NP_RUNS run(s) x 50 images"
echo "  Output      : $OUT_DIR"
[ -n "$LIMIT" ] && echo "  [SMOKE TEST] Limit: $LIMIT triples"
echo ""

# shellcheck source=preflight.sh
. "$(dirname "$0")/preflight.sh"

preflight_common "$BASELINE_JSONL"
# Only the HF path allocates the full bf16 model in this process; Ollama
# manages its own residency and loads a 9.6 GB quantised copy.
if [ "$BACKEND" = "hf" ] && [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
  preflight_gpu_free 17
fi
preflight_backend "$BACKEND" "$MODEL"
# Rebuild the full 1,200-agent persona file from the published corpus, so the
# replication uses the same persona identities rather than fresh UUIDs.
echo ""
echo "--- Persona source: full 1,200-agent population"
uv run python scripts/build_persona_subset.py --rebuild-full

OUTPUTS=""

case " $STAGES " in *" persona "*)
  echo ""
  echo "--- Persona: $MODEL @ T=$TEMPERATURE  ->  $OUT_DIR"
  uv run python scripts/run_annotation.py \
    --condition baseline \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --temperature "$TEMPERATURE" \
    --personas-jsonl "$PERSONAS_JSONL" \
    --images-from-jsonl "$BASELINE_JSONL" \
    --n-personas "$N_PERSONAS" --n-images 50 \
    --max-concurrent "$MAX_CONCURRENT" \
    --output-dir "$OUT_DIR" \
    $PARITY_ARG \
    $LIMIT_ARG
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_baseline.jsonl"
;; esac

# The persona effect is the difference against a no-persona reference produced
# by the same model at the same temperature; the published baseline is a
# different model, so it cannot serve that role here.
case " $STAGES " in *" no_persona "*)
  echo ""
  echo "--- No-persona: $MODEL @ T=$TEMPERATURE  ->  $OUT_DIR"
  NP_THINK_ARG="--no-think"
  [ "$BACKEND" = "ollama" ] && NP_THINK_ARG="--both"
  uv run python scripts/run_annotation_no_persona.py \
    $NP_THINK_ARG \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --temperature "$TEMPERATURE" \
    --baseline-jsonl "$BASELINE_JSONL" \
    --n-runs "$NP_RUNS" \
    --max-concurrent "$MAX_CONCURRENT" \
    --output-dir "$OUT_DIR" \
    $PARITY_ARG \
    $LIMIT_ARG
  OUTPUTS="$OUTPUTS $OUT_DIR/annotations_no_persona_no_think.jsonl"
;; esac

echo ""
echo "=== Complete ==="
report_output $OUTPUTS
echo ""
echo "Next: bash run-gemma-no-persona.sh       # think + no-think no-persona references"
echo "      bash run-temperature0-ablation.sh"
echo "      bash scripts/sync_to_paper_repo.sh"
