#!/usr/bin/env bash
# Shared preflight helpers for the gemma / temperature-0 experiment drivers.
# Sourced, not executed.
#
# Every check here has a matching failure mode that otherwise only surfaces
# hundreds of annotations into a multi-hour run, as an opaque parse error.

preflight_common() {
  # $1 = published annotations JSONL, which defines the pinned 50-image set
  local baseline_jsonl="$1"

  echo "--- Preflight"

  if [ ! -f "$baseline_jsonl" ]; then
    echo "ERROR: $baseline_jsonl not found — it defines the 50-image set." >&2
    exit 1
  fi

  local image_dir="${IMAGE_DIR:-}"
  if [ -z "$image_dir" ] && [ -f .env ]; then
    image_dir=$(grep -E '^IMAGE_DIR=' .env | cut -d= -f2-)
  fi
  if [ -z "$image_dir" ] || [ ! -d "$image_dir" ]; then
    echo "ERROR: IMAGE_DIR ('$image_dir') is unset or missing. Set it in .env." >&2
    exit 1
  fi

  local missing
  missing=$(uv run python - "$baseline_jsonl" "$image_dir" <<'PY'
import json, sys
from pathlib import Path
ids = {json.loads(l)["image_id"] for l in open(sys.argv[1]) if l.strip()}
print(sum(1 for i in ids if not (Path(sys.argv[2]) / f"{i}.jpg").exists()))
PY
  )
  if [ "$missing" != "0" ]; then
    echo "ERROR: $missing of the pinned images are missing from $image_dir." >&2
    exit 1
  fi
  echo "  OK — image set complete under $image_dir"
}

preflight_gpu_free() {
  # $1 = GiB the run needs resident (gemma4-E4B and Qwen3-VL-8B are ~17 in bf16)
  #
  # These models do not fit alongside each other on a 32 GB card.  Without this
  # check a second concurrent run dies with a CUDA OOM partway through, after
  # the image cache is built and the output directory already exists.
  local need_gib="${1:-17}"

  command -v nvidia-smi >/dev/null 2>&1 || return 0

  local free_mib
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  local free_gib=$(( free_mib / 1024 ))

  if [ "$free_gib" -lt "$need_gib" ]; then
    echo "ERROR: only ${free_gib} GiB VRAM free; this run needs ~${need_gib} GiB." >&2
    echo "  Another job is holding the GPU:" >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory \
               --format=csv,noheader | sed 's/^/    /' >&2
    echo "  Run the experiments sequentially, or set SKIP_GPU_CHECK=1 to override." >&2
    exit 1
  fi
  echo "  OK — ${free_gib} GiB VRAM free"
}

preflight_backend() {
  # $1 = backend (hf|ollama), $2 = model id/tag
  local backend="$1" model="$2"

  case "$backend" in
    hf)
      # Fail now if the weights or their optional deps are absent, rather than
      # after the image cache has been built.
      if ! uv run python - "$model" <<'PY'
import sys
from transformers import AutoConfig
try:
    AutoConfig.from_pretrained(sys.argv[1])
except Exception as exc:
    print(f"ERROR: cannot load config for {sys.argv[1]}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
      then
        echo "  Hint: uv sync --group hf   (needs transformers>=5.8.1 + torchvision)" >&2
        exit 1
      fi
      echo "  OK — HF weights resolvable for $model"
      ;;
    ollama)
      command -v ollama >/dev/null 2>&1 || {
        echo "ERROR: 'ollama' not on PATH." >&2; exit 1; }
      local url="${OLLAMA_BASE_URL:-http://localhost:11434}"
      curl -sf --max-time 5 "$url/api/tags" >/dev/null || {
        echo "ERROR: no Ollama server at $url. Run: ollama serve" >&2; exit 1; }
      if ! ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$model"; then
        echo "  Model '$model' not present — pulling…"
        ollama pull "$model"
      fi
      echo "  OK — Ollama server up, $model present"
      ;;
    *)
      echo "ERROR: unknown backend '$backend' (expected hf or ollama)" >&2
      exit 1
      ;;
  esac
}

build_subset() {
  # $1 = dimension, $2 = fixed levels, $3 = agents/profile, $4 = output path
  echo ""
  echo "--- Persona subset: $1 x $3 agents/level"
  uv run python scripts/build_persona_subset.py \
    --dimension "$1" --fix "$2" --agents-per-profile "$3" --output "$4"
}

report_output() {
  for f in "$@"; do
    [ -e "$f" ] || continue
    printf "  %-64s %6s records\n" "$f" "$(wc -l < "$f")"
  done
}

preflight_image_ids() {
  # $1 = image-ID list (one ID per line) that the run will annotate
  #
  # The extension runs take their images from data/image_sets/*.txt instead of
  # an annotations file.  Same failure mode as preflight_common: a missing
  # image only surfaces once the run reaches it.
  local ids_file="$1"

  echo "--- Preflight: image set $ids_file"

  if [ ! -f "$ids_file" ]; then
    echo "ERROR: $ids_file not found. Run: uv run python scripts/build_image_sets.py" >&2
    exit 1
  fi

  local image_dir="${IMAGE_DIR:-}"
  if [ -z "$image_dir" ] && [ -f .env ]; then
    image_dir=$(grep -E '^IMAGE_DIR=' .env | cut -d= -f2-)
  fi
  if [ -z "$image_dir" ] || [ ! -d "$image_dir" ]; then
    echo "ERROR: IMAGE_DIR ('$image_dir') is unset or missing. Set it in .env." >&2
    exit 1
  fi

  local missing
  missing=$(uv run python - "$ids_file" "$image_dir" <<'PY'
import sys
from pathlib import Path
ids = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
print(sum(1 for i in ids if not (Path(sys.argv[2]) / f"{i}.jpg").exists()))
PY
  )
  if [ "$missing" != "0" ]; then
    echo "ERROR: $missing of the images in $ids_file are missing from $image_dir." >&2
    exit 1
  fi
  echo "  OK — $(grep -c . "$ids_file") images present under $image_dir"
}
