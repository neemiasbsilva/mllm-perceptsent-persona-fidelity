#!/usr/bin/env bash
# Assemble the cross-model comparison and hand it to the analysis repo
#
# Run this once run-gemma-sanity-check.sh and run-temperature0-ablation.sh have
# both finished.  It performs no inference; it
# reorganises what they produced into corpora the analysis notebooks can
# compare directly, then copies them into ../analyzing-persona-effects-mllm.
#
# THE TWO SCALES, AND WHY THEY NEED DIFFERENT TREATMENT
#
#   T=0.1 arms  full population — 1,200 personas x 50 images
#               Qwen 59,708 published, gemma4 ~60,000.  Same personas, same
#               images: they compare directly, no filtering on either side.
#
#   T=0.0 arms  economic_status subset — 10 personas x 50 images = 500 each.
#               Greedy decoding makes replicate agents byte-identical, so the
#               full population would add cost without signal.
#
# Comparing a T=0.0 arm against a full T=0.1 corpus would confound temperature
# with the persona population.  So the T=0.1 corpora are additionally filtered
# down to the T=0.0 persona subset, giving matched controls for the
# temperature comparisons only.
#
# WHAT COMES OUT
#
#   A. model @ T=0.1   gemma4 ~60,000   vs  Qwen 59,708        (direct)
#   B. model @ T=0.0   gemma4     500   vs  Qwen 500           (direct)
#   C. temperature     gemma4 T=0.1 matched vs gemma4 T=0.0    (filtered)
#   D. temperature     Qwen   T=0.1 matched vs Qwen   T=0.0    (filtered)
#   E. persona effect  each arm against its own no-persona reference
#
# Every pairing is reported as an intersection on (persona_id, image_id), so a
# short or misaligned arm surfaces here rather than inside a notebook.
#
# ENV overrides:
#   PAPER_REPO=/home/neemias/analyzing-persona-effects-mllm
#   DRY_RUN=1   — report alignment, copy nothing
#   FORCE=1     — continue even if some arms are incomplete

set -euo pipefail

PAPER_REPO="${PAPER_REPO:-/home/neemias/analyzing-persona-effects-mllm}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
DEST="$PAPER_REPO/data"

PUBLISHED="outputs/qwen-vl/annotations_baseline.jsonl"
SUBSET_T01="outputs/personas_economic_status.jsonl"
SUBSET_T00="outputs/personas_economic_status_t0.jsonl"

GEMMA_T01="outputs/gemma-4-E4B-it_t01"
GEMMA_T00="outputs/gemma-4-E4B-it_t00"
QWEN_T00="outputs/Qwen3-VL-8B-Instruct_t00"
QWEN_T01_MATCHED="outputs/qwen3vl-8b_t01_matched"
GEMMA_T01_MATCHED="outputs/gemma-4-E4B-it_t01_matched"

echo "=== Cross-model comparison set ==="
echo ""

# ── Completeness ──────────────────────────────────────────────────────────────
# Report rather than assume: a run killed at 4,900/5,000 still produces a file,
# and the shortfall would silently shrink every downstream intersection.

echo "--- Inventory"
INCOMPLETE=0
check() {
  # $1 = path, $2 = expected records, $3 = label
  if [ ! -f "$1" ]; then
    printf "  %-58s %-8s MISSING\n" "$3" "-"
    INCOMPLETE=$((INCOMPLETE + 1))
    return
  fi
  local n; n=$(wc -l < "$1")
  if [ "$n" -lt "$2" ]; then
    printf "  %-58s %6s/%-6s INCOMPLETE\n" "$3" "$n" "$2"
    INCOMPLETE=$((INCOMPLETE + 1))
  else
    printf "  %-58s %6s/%-6s ok\n" "$3" "$n" "$2"
  fi
}

check "$PUBLISHED"                                    59708 "Qwen T=0.1 published (persona)"
check "$GEMMA_T01/annotations_baseline.jsonl"         59000 "gemma4 T=0.1 persona (full population)"
check "$GEMMA_T01/annotations_no_persona_no_think.jsonl" 250 "gemma4 T=0.1 no-persona (no-think)"
check "$GEMMA_T01/annotations_no_persona_think.jsonl"    250 "gemma4 T=0.1 no-persona (think)"
check "$GEMMA_T00/annotations_baseline.jsonl"            500 "gemma4 T=0.0 persona"
check "$GEMMA_T00/annotations_no_persona_no_think.jsonl"  50 "gemma4 T=0.0 no-persona"
check "$QWEN_T00/annotations_baseline.jsonl"             500 "Qwen T=0.0 persona"
check "$QWEN_T00/annotations_no_persona_no_think.jsonl"   50 "Qwen T=0.0 no-persona"

if [ "$INCOMPLETE" -gt 0 ]; then
  echo ""
  echo "  $INCOMPLETE arm(s) missing or short."
  if [ "$FORCE" != "1" ]; then
    echo "  Finish 03/04 first, or re-run with FORCE=1 to proceed anyway." >&2
    exit 1
  fi
  echo "  FORCE=1 — continuing with what exists."
fi

# ── Matched controls for the temperature comparisons ─────────────────────────
# Only needed where a 500-record T=0.0 arm meets a 60,000-record T=0.1 corpus.

if [ -f "$SUBSET_T00" ]; then
  echo ""
  echo "--- Matched T=0.1 controls on the T=0.0 persona subset"
  uv run python scripts/build_comparison_set.py --filter \
    --from "$PUBLISHED" \
    --personas "$SUBSET_T00" \
    --out "$QWEN_T01_MATCHED/annotations_baseline.jsonl"
  if [ -f "$GEMMA_T01/annotations_baseline.jsonl" ]; then
    uv run python scripts/build_comparison_set.py --filter \
      --from "$GEMMA_T01/annotations_baseline.jsonl" \
      --personas "$SUBSET_T00" \
      --out "$GEMMA_T01_MATCHED/annotations_baseline.jsonl"
  fi
else
  echo ""
  echo "  note: $SUBSET_T00 absent — run run-temperature0-ablation.sh first for comparisons C and D"
fi

# ── Alignment ─────────────────────────────────────────────────────────────────

echo ""
echo "--- A. Model comparison @ T=0.1 (full population, direct)"
uv run python scripts/build_comparison_set.py --report \
  "$GEMMA_T01/annotations_baseline.jsonl" \
  "$PUBLISHED" || true

echo ""
echo "--- B. Model comparison @ T=0.0 (economic_status subset, direct)"
uv run python scripts/build_comparison_set.py --report \
  "$GEMMA_T00/annotations_baseline.jsonl" \
  "$QWEN_T00/annotations_baseline.jsonl" || true

echo ""
echo "--- C. Temperature comparison (gemma4, T=0.1 matched vs T=0.0)"
uv run python scripts/build_comparison_set.py --report \
  "$GEMMA_T01_MATCHED/annotations_baseline.jsonl" \
  "$GEMMA_T00/annotations_baseline.jsonl" || true

echo ""
echo "--- D. Temperature comparison (Qwen, T=0.1 matched vs T=0.0)"
uv run python scripts/build_comparison_set.py --report \
  "$QWEN_T01_MATCHED/annotations_baseline.jsonl" \
  "$QWEN_T00/annotations_baseline.jsonl" || true

# ── Hand-off ──────────────────────────────────────────────────────────────────

echo ""
echo "--- Copying to $DEST"
[ -d "$PAPER_REPO" ] || { echo "ERROR: $PAPER_REPO not found" >&2; exit 1; }
mkdir -p "$DEST"

MAPPINGS="
$PUBLISHED:annotations_baseline.jsonl
outputs/qwen-vl/annotations_no_persona_think.jsonl:annotations_no_persona_think.jsonl
outputs/qwen-vl/annotations_no_persona_no_think.jsonl:annotations_no_persona_no_think.jsonl
$QWEN_T01_MATCHED/annotations_baseline.jsonl:annotations_qwen3vl_t01_matched.jsonl
$GEMMA_T01_MATCHED/annotations_baseline.jsonl:annotations_gemma4_t01_matched.jsonl
$GEMMA_T01/annotations_baseline.jsonl:annotations_gemma4_t01.jsonl
$GEMMA_T01/annotations_no_persona_no_think.jsonl:annotations_gemma4_t01_no_persona.jsonl
$GEMMA_T01/annotations_no_persona_think.jsonl:annotations_gemma4_t01_no_persona_think.jsonl
$GEMMA_T00/annotations_baseline.jsonl:annotations_gemma4_t00.jsonl
$GEMMA_T00/annotations_no_persona_no_think.jsonl:annotations_gemma4_t00_no_persona.jsonl
$QWEN_T00/annotations_baseline.jsonl:annotations_qwen3vl_t00.jsonl
$QWEN_T00/annotations_no_persona_no_think.jsonl:annotations_qwen3vl_t00_no_persona.jsonl
"

COPIED=0
for entry in $MAPPINGS; do
  src="${entry%%:*}"; dst="${entry##*:}"
  [ -f "$src" ] || { printf "  skip    %-56s (absent)\n" "$dst"; continue; }
  n=$(wc -l < "$src")
  if [ "$DRY_RUN" = "1" ]; then
    printf "  would   %-56s %6s records\n" "$dst" "$n"
  else
    cp "$src" "$DEST/$dst"
    printf "  copied  %-56s %6s records\n" "$dst" "$n"
    COPIED=$((COPIED + 1))
  fi
done

echo ""
echo "=== Complete — $COPIED file(s) in $DEST ==="
cat <<'PYSNIP'

Add to analyzing-persona-effects-mllm/src/config.py:

  # T=0.1, full 1,200-persona population — compare directly against
  # annotations_baseline.jsonl, no filtering needed on either side
  GEMMA_T01        = PROJECT_ROOT / "data" / "annotations_gemma4_t01.jsonl"

  # T=0.1 filtered to the T=0.0 persona subset, for temperature comparisons only
  QWEN_T01_MATCHED = PROJECT_ROOT / "data" / "annotations_qwen3vl_t01_matched.jsonl"
  GEMMA_T01_MATCHED = PROJECT_ROOT / "data" / "annotations_gemma4_t01_matched.jsonl"
  GEMMA_T00        = PROJECT_ROOT / "data" / "annotations_gemma4_t00.jsonl"
  QWEN_T00         = PROJECT_ROOT / "data" / "annotations_qwen3vl_t00.jsonl"

  # No-persona references, one per arm
  GEMMA_T01_NP       = PROJECT_ROOT / "data" / "annotations_gemma4_t01_no_persona.jsonl"
  GEMMA_T01_NP_THINK = PROJECT_ROOT / "data" / "annotations_gemma4_t01_no_persona_think.jsonl"
  GEMMA_T00_NP       = PROJECT_ROOT / "data" / "annotations_gemma4_t00_no_persona.jsonl"
  QWEN_T00_NP        = PROJECT_ROOT / "data" / "annotations_qwen3vl_t00_no_persona.jsonl"

Its load_annotations(path) already accepts any of these — the schema is identical.
Pair arms on (persona_id, image_id) before computing per-image statistics.
PYSNIP
