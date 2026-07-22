#!/usr/bin/env bash
# gemma4 no-persona references — think AND no-think, HuggingFace backend
#
# Completes the T=0.1 gemma sanity-check arm.  run-gemma-sanity-check.sh produces
# the persona corpus (outputs/gemma-4-E4B-it_t01/annotations_baseline.jsonl); the
# persona *effect* is the difference against a no-persona reference from the same
# model at the same temperature, which this script produces.
#
# It mirrors the published qwen-vl no-persona layout, which carries two files:
#     annotations_no_persona_think.jsonl      extended reasoning enabled
#     annotations_no_persona_no_think.jsonl   direct answer
#
# Under the HF backend the think / no-think split is genuine for gemma-4: its
# chat template honours enable_thinking (it injects a <|think|> token), so the
# think pass emits a reasoning channel before the JSON while the no-think pass
# answers directly.  The reasoning channel is stripped before parsing, so both
# files share the published record schema.  (This differs from the published
# qwen Ollama pair, whose two files turned out statistically indistinguishable —
# see docs/running_gemma_and_temperature0.md, "Known issues".)
#
# Same 50 images as the published baseline (pinned via --baseline-jsonl), so the
# reference lines up with both the gemma persona corpus and the qwen arm.
#
# Scope: NP_RUNS independent passes x 50 images per mode.  Default NP_RUNS=5
# matches the qwen-vl no-persona files (250 records each).  The think pass emits
# ~8x more tokens (reasoning), so budget ~30-45 min for the full pair.
#
# ENV overrides:
#   MODEL="google/gemma-4-E4B-it"   — HF repo id
#   TEMPERATURE=0.1                 — published temperature
#   NP_RUNS=5                       — passes over the image set, per mode
#   MODES="think no_think"          — which variants to produce
#   MAX_CONCURRENT=1                — HF generation is sequential; leave at 1
#   OUT_DIR=outputs/gemma-4-E4B-it_t01
#   LIMIT=                          — cap images per pass (smoke testing)
#   SKIP_GPU_CHECK=1                — bypass the "is the GPU free" preflight

set -euo pipefail

MODEL="${MODEL:-google/gemma-4-E4B-it}"
TEMPERATURE="${TEMPERATURE:-0.1}"
NP_RUNS="${NP_RUNS:-5}"
MODES="${MODES:-think no_think}"
MAX_CONCURRENT="${MAX_CONCURRENT:-1}"
OUT_DIR="${OUT_DIR:-outputs/gemma-4-E4B-it_t01}"
LIMIT="${LIMIT:-}"

BASELINE_JSONL="outputs/qwen-vl/annotations_baseline.jsonl"

LIMIT_ARG=""
[ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"

# Map the requested MODES onto run_annotation_no_persona.py's flags; --both is a
# single invocation that runs think then no-think, resumable either way.
# " no_think " never matches the " think " test (the underscore breaks the
# leading space), so the two checks are independent.
HAS_THINK=0; HAS_NOTHINK=0
case " $MODES " in *" think "*) HAS_THINK=1 ;; esac
case " $MODES " in *" no_think "*) HAS_NOTHINK=1 ;; esac
if [ "$HAS_THINK" = 1 ] && [ "$HAS_NOTHINK" = 1 ]; then
  MODE_ARG="--both"
elif [ "$HAS_THINK" = 1 ]; then
  MODE_ARG="--think"
elif [ "$HAS_NOTHINK" = 1 ]; then
  MODE_ARG="--no-think"
else
  echo "ERROR: MODES must contain 'think' and/or 'no_think' (got '$MODES')" >&2
  exit 1
fi

echo "=== gemma4 no-persona references (think + no-think, HF) ==="
echo "  Model       : $MODEL   [backend: hf]"
echo "  Temperature : $TEMPERATURE"
echo "  Modes       : $MODES   ($MODE_ARG)"
echo "  No-persona  : $NP_RUNS run(s) x 50 images per mode"
echo "  Output      : $OUT_DIR"
[ -n "$LIMIT" ] && echo "  [SMOKE TEST] Limit: $LIMIT images/pass"
echo ""

# shellcheck source=preflight.sh
. "$(dirname "$0")/preflight.sh"

preflight_common "$BASELINE_JSONL"
[ "${SKIP_GPU_CHECK:-0}" = "1" ] || preflight_gpu_free 17
preflight_backend hf "$MODEL"

echo ""
echo "--- No-persona: $MODEL @ T=$TEMPERATURE  ->  $OUT_DIR"
# --published-parity here only raises the HF token budget (see build_annotator_node);
# the think pass overrides it with the larger think budget so its reasoning
# channel is never truncated.
uv run python scripts/run_annotation_no_persona.py \
  $MODE_ARG \
  --backend hf \
  --model "$MODEL" \
  --temperature "$TEMPERATURE" \
  --baseline-jsonl "$BASELINE_JSONL" \
  --n-runs "$NP_RUNS" \
  --max-concurrent "$MAX_CONCURRENT" \
  --output-dir "$OUT_DIR" \
  --published-parity \
  $LIMIT_ARG

echo ""
echo "=== Complete ==="
report_output \
  "$OUT_DIR/annotations_no_persona_think.jsonl" \
  "$OUT_DIR/annotations_no_persona_no_think.jsonl"
echo ""
echo "Next: bash prepare-comparison-set.sh"
echo "      bash scripts/sync_to_paper_repo.sh"
