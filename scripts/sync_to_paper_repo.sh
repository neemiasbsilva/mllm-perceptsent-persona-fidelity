#!/usr/bin/env bash
# Copy annotation corpora into the analysis repository that builds the new paper.
#
# That repo's loader (src/data_loading.py::load_annotations) is path-agnostic and
# reads any JSONL with the published record schema, so the new corpora drop in
# without code changes — only src/config.py needs the extra path constants,
# which this script prints at the end rather than editing for you.
#
# ENV overrides:
#   PAPER_REPO=/home/neemias/analyzing-persona-effects-mllm
#   DRY_RUN=1     — list what would be copied, copy nothing

set -euo pipefail

PAPER_REPO="${PAPER_REPO:-/home/neemias/analyzing-persona-effects-mllm}"
DEST="$PAPER_REPO/data"
DRY_RUN="${DRY_RUN:-0}"

[ -d "$PAPER_REPO" ] || { echo "ERROR: $PAPER_REPO not found" >&2; exit 1; }
mkdir -p "$DEST"

# source-path : destination-name
MAPPINGS="
outputs/qwen-vl/annotations_baseline.jsonl:annotations_baseline.jsonl
outputs/qwen-vl/annotations_no_persona_think.jsonl:annotations_no_persona_think.jsonl
outputs/qwen-vl/annotations_no_persona_no_think.jsonl:annotations_no_persona_no_think.jsonl
outputs/gemma-4-E4B-it_t01/annotations_baseline.jsonl:annotations_gemma4_e4b_t01.jsonl
outputs/gemma-4-E4B-it_t00/annotations_baseline.jsonl:annotations_gemma4_e4b_t00.jsonl
outputs/Qwen3-VL-8B-Instruct_t00/annotations_baseline.jsonl:annotations_qwen3vl_8b_t00.jsonl
outputs/no_persona_qwen3-vl_8b_r50/annotations_no_persona_think.jsonl:annotations_no_persona_think_r50.jsonl
outputs/no_persona_qwen3-vl_8b_r50/annotations_no_persona_no_think.jsonl:annotations_no_persona_no_think_r50.jsonl
"

echo "=== Syncing annotation corpora -> $DEST"
COPIED=0
for entry in $MAPPINGS; do
  src="${entry%%:*}"
  dst="${entry##*:}"
  if [ ! -f "$src" ]; then
    printf "  skip    %-62s (not produced yet)\n" "$src"
    continue
  fi
  n=$(wc -l < "$src")
  if [ "$DRY_RUN" = "1" ]; then
    printf "  would   %-52s -> %-40s %6s records\n" "$src" "$dst" "$n"
  else
    cp "$src" "$DEST/$dst"
    printf "  copied  %-52s -> %-40s %6s records\n" "$src" "$dst" "$n"
    COPIED=$((COPIED + 1))
  fi
done

echo ""
echo "Add to $PAPER_REPO/src/config.py:"
cat <<'PYSNIP'

  GEMMA_T01_PATH  = PROJECT_ROOT / "data" / "annotations_gemma4_e4b_t01.jsonl"
  GEMMA_T00_PATH  = PROJECT_ROOT / "data" / "annotations_gemma4_e4b_t00.jsonl"
  QWEN_T00_PATH   = PROJECT_ROOT / "data" / "annotations_qwen3vl_8b_t00.jsonl"
  NP_THINK_R50    = PROJECT_ROOT / "data" / "annotations_no_persona_think_r50.jsonl"
  NP_NOTHINK_R50  = PROJECT_ROOT / "data" / "annotations_no_persona_no_think_r50.jsonl"
PYSNIP
echo "Copied $COPIED file(s)."
