# Running the Gemma Sanity Check and the Temperature-0 Ablation

**Purpose:** Operational runbook for `run-gemma-sanity-check.sh` (reviewer note 1 — an extra small model as a sanity check) and `run-temperature0-ablation.sh` (reviewer note 2 — an extra experiment at temperature 0). Both re-run the published methodology on the `economic_status` persona dimension against the same 50 images, and both produce JSONL that the analysis repository consumes unchanged.

---

## ⚠️ Run them sequentially, not in parallel

Gemma-4-E4B bf16 occupies **17.3 GB** and Qwen3-VL-8B bf16 roughly **16 GB**. On a 32 GB card the two together will OOM. Use a separate `screen` session for each, but start `run-temperature0-ablation.sh` only after `run-gemma-sanity-check.sh` has finished.

Both scripts now refuse to start when another job holds the GPU:

```
ERROR: only 14 GiB VRAM free; this run needs ~17 GiB.
  Another job is holding the GPU:
    55745, .venv/bin/python3, 16712 MiB
  Run the experiments sequentially, or set SKIP_GPU_CHECK=1 to override.
```

`SKIP_GPU_CHECK=1` exists for multi-GPU machines; on a single 32 GB card, overriding it will OOM.

---

## What each script does

| | run-gemma-sanity-check.sh | run-temperature0-ablation.sh |
|---|---|---|
| Reviewer note | 1 — small-model sanity check | 2 — temperature 0 |
| Models | `google/gemma-4-E4B-it` | `google/gemma-4-E4B-it`, `Qwen/Qwen3-VL-8B-Instruct` |
| Temperature | 0.1 (published) | 0.0 (greedy, `do_sample=False`) |
| Persona stage | **1,200 personas** × 50 images = 60,000 | 10 personas × 50 images = 500 per model |
| No-persona stage | 5 runs × 50 images = 250 | 1 run × 50 images = 50 per model |
| Total annotations | 60,250 | 1,100 |
| Wall clock | **~25 h** | ~35 min |
| Backend | HuggingFace bf16 | HuggingFace bf16 |

### The two scripts work at different scales, deliberately

**`run-gemma-sanity-check.sh` is a full replication.** It runs the entire published population — all 1,200 personas (24 profiles × 50 agents) — so the gemma arm compares directly against `outputs/qwen-vl/annotations_baseline.jsonl` with no subsetting on either side. That is what makes it a genuine model-vs-model sanity check rather than a comparison of two different persona samples. It costs ~25 h.

**`run-temperature0-ablation.sh` narrows to the economic_status subset** — the two profiles differing only in `economic_status`, 5 agents each. At temperature 0 greedy decoding makes replicate agents byte-identical, so the full population would add ~120× the cost for no additional signal.

Both pin the image set to the exact 50 image IDs in `outputs/qwen-vl/annotations_baseline.jsonl`.

### Both stages matter

Each script runs a **persona** stage and a **no-persona** stage, controlled by `STAGES="persona no_persona"`. The no-persona stage is not optional bookkeeping: the persona effect is the *difference* between the two, and both sides have to come from the same model at the same temperature. Comparing a gemma T=0.0 persona run against the published Qwen T=0.1 no-persona baseline would confound three variables at once.

Run one stage alone with `STAGES=persona` or `STAGES=no_persona`.

Inside `run-gemma-sanity-check.sh` the HF no-persona stage produces the `no_think` variant only. The full think / no-think pair — matching the published qwen-vl layout — is produced by the companion driver `run-gemma-no-persona.sh` (see *Step 1b* below). For gemma-4 that split is genuine even under HF: its chat template honours `enable_thinking` (it injects a `<|think|>` token), so the think pass emits a reasoning channel before the JSON while the no-think pass answers directly. The reasoning is stripped before parsing, so both files keep the published record schema. This is unlike the published qwen Ollama pair, whose two variants turned out statistically indistinguishable (see *Known issues* below).

### Why HuggingFace rather than Ollama

Measured on the RTX 5090 with the real 593-label prompt:

| Backend | s/annotation |
|---|---|
| HF bf16 | **1.3 – 1.7** |
| Ollama Q4_K_M (best of concurrency 1 / 4 / 8 / 12) | 2.83 |

Ollama is slower because extended reasoning is genuinely applied there, and gemma4 spends ~800 tokens on chain-of-thought before emitting the JSON. Raising concurrency did not help (8 → 3.07 s, 12 → 3.12 s).

The methodology is unaffected. The HF backend (`src/annotator/nodes/hf_backend.py`) is an adapter exposing the same `ainvoke(messages) -> .content` surface as `ChatOllama`, so the pipeline keeps the published LangGraph, system prompt, JSON parse/retry ladder, and output schema. Only the transport differs.

Ollama remains available on either script via `BACKEND=ollama MODEL=gemma4:e4b`.

---

## Step 0 — one-time prep

```bash
cd /home/neemias/mllm-persona-evaluation
uv sync --group hf          # transformers>=5.8.1, torchvision, kernels
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # want ~0 MiB
```

If Ollama is still holding VRAM from an earlier run:

```bash
ollama stop gemma4:e4b
```

Requirements the scripts check for you at preflight, and fail fast on: `IMAGE_DIR` in `.env` pointing at the PerceptSent JPEGs, all 50 pinned images present on disk, and the model weights resolvable.

---

## Step 1 — run-gemma-sanity-check.sh (gemma @ T = 0.1)

```bash
screen -S gemma-t01
```

Inside the session:

```bash
cd /home/neemias/mllm-persona-evaluation
bash run-gemma-sanity-check.sh 2>&1 | tee outputs/log_03_gemma_t01.txt
```

Detach with **`Ctrl-A`** then **`D`**.

Outputs, both under `outputs/gemma-4-E4B-it_t01/`:
- `annotations_baseline.jsonl` — 60,000 persona records
- `annotations_no_persona_no_think.jsonl` — 250 no-persona records

This is the long one — budget a full day. It is resumable, so an interruption costs only the in-flight annotation.

The banner should read `Config: published parity (matches annotations_baseline.jsonl)` and `Personas: 1200 (full published population)`. If it says anything else, stop and check before committing 25 h of GPU time.

---

## Step 1b — run-gemma-no-persona.sh (think + no-think references)

`run-gemma-sanity-check.sh` writes only the `no_think` no-persona file. Run this companion driver to add the `think` variant (and to (re)confirm `no_think`), matching the two-file qwen-vl layout the analysis repo expects:

```bash
bash run-gemma-no-persona.sh 2>&1 | tee outputs/log_gemma_no_persona.txt
```

It reuses the same 50 pinned images and writes into the same arm directory. Outputs, both under `outputs/gemma-4-E4B-it_t01/`:
- `annotations_no_persona_think.jsonl` — 250 records (reasoning enabled, then stripped)
- `annotations_no_persona_no_think.jsonl` — 250 records (direct answer)

`NP_RUNS=5` matches the qwen-vl no-persona files. `MODES="think"` or `MODES="no_think"` runs a single variant; `LIMIT=2` is a ~1-minute smoke test. The think pass emits ~8× more tokens (≈700 of reasoning vs ≈86 direct), so budget ~30–45 min for the full pair; it is resumable by `annotation_id`.

Sanity check the split: the `think` records should carry richer justifications than `no_think`, and the two files should not be byte-identical for the same run/image — that is the distinction the published qwen pair lacked.

---

## Step 2 — run-temperature0-ablation.sh (T = 0.0, both models)

Only after `run-gemma-sanity-check.sh` has finished:

```bash
screen -S temp0
```

```bash
cd /home/neemias/mllm-persona-evaluation
bash run-temperature0-ablation.sh 2>&1 | tee outputs/log_04_temp0.txt
```

Detach with **`Ctrl-A`** then **`D`**.

The script runs both stages for gemma, releases it, then does the same for Qwen — so it never needs both models resident at once. It finishes with a determinism check that should report `0 divergent`.

Outputs, per model directory (`outputs/gemma-4-E4B-it_t00/`, `outputs/Qwen3-VL-8B-Instruct_t00/`):
- `annotations_baseline.jsonl` — 500 persona records
- `annotations_no_persona_no_think.jsonl` — 50 no-persona records

`NP_RUNS` defaults to 1 because repeated no-persona passes at T=0 would be byte-identical.

### Why only 5 agents per profile at T = 0

Greedy decoding is deterministic and all agents of a profile share one system prompt, so replicate agents produce byte-identical annotations — verified at 100/100 `(profile, image)` groups. Within-persona convergence is then trivially 1.0 and carries no information, which is precisely what the ablation is meant to show.

For matched group sizes against the T = 0.1 arm:

```bash
AGENTS_PER_PROFILE=50 bash run-temperature0-ablation.sh 2>&1 | tee outputs/log_04_temp0.txt
```

That is 5,000 annotations per model (~4 h total) and yields the same ~2 distinct outputs per image.

### Qwen variant

`Qwen/Qwen3-VL-8B-Instruct` is used rather than `Qwen3-VL-8B-Thinking-FP8`. The Thinking variant consumes its entire generation budget on chain-of-thought before reaching the JSON (47 s/call, 0/4 parsed successfully). Instruct also matches the `qwen3-vl:8b` Ollama tag the published run used.

---

## Monitoring without attaching

From any other terminal:

```bash
# progress against the 60,000 target
wc -l outputs/gemma-4-E4B-it_t01/annotations_baseline.jsonl

# failures — should stay at 0
wc -l outputs/gemma-4-E4B-it_t01/annotation_failures.jsonl

tail -f outputs/log_03_gemma_t01.txt
nvidia-smi
```

Screen management:

```bash
screen -ls                    # list sessions
screen -r gemma-t01           # reattach
screen -X -S gemma-t01 quit   # kill
```

---

## Recovering from an interruption

Both scripts are resumable: re-run the identical command. Completed `(persona, image)` pairs are skipped by `annotation_id`, so nothing is redone or duplicated.

Do **not** change `AGENTS_PER_PROFILE` or `--fix` and resume into an existing output directory — mixing persona sets in one file will corrupt the downstream grouping. Delete the directory and start clean if the scope changes.

Output directories are per model *and* per temperature by design: the resume key encodes only `(persona, image, condition)`, so a shared directory would make the T = 0.0 run skip every triple T = 0.1 had already written. The published `outputs/qwen-vl/annotations_baseline.jsonl` is never touched.

---

## Step 3 — assemble the comparison and hand it off

Once `run-gemma-sanity-check.sh` and `run-temperature0-ablation.sh` have both finished:

```bash
DRY_RUN=1 bash prepare-comparison-set.sh   # inventory + alignment, copies nothing
bash prepare-comparison-set.sh             # build and copy
```

No inference happens here. The script checks every arm for completeness, builds the matched Qwen control, reports how many observations each comparison can actually pair, copies everything into `/home/neemias/analyzing-persona-effects-mllm/data/`, and prints the constants for that repo's `src/config.py`.

### Two scales, two treatments

**T=0.1 arms compare directly.** Both cover the full 1,200-persona population against the same 50 images, so gemma's ~60,000 records line up against the published 59,708 with no filtering on either side. The model is the only variable. (The published corpus is 292 short of 60,000 because those annotations exhausted their retries; the intersection handles it.)

**T=0.0 arms need a matched control.** They cover only the 10-persona economic_status subset. Comparing 500 T=0.0 records against a 60,000-record T=0.1 corpus would confound temperature with the persona population, so stage 5 filters both T=0.1 corpora down to those same 10 personas:

```
source   : outputs/qwen-vl/annotations_baseline.jsonl  (59708 records)
personas : 10 from outputs/personas_economic_status_t0.jsonl
kept     : ~500 records over 50 images
```

Those filtered files are used *only* for comparisons C and D.

### Comparisons the stage-5 output supports

| | Arm A | Arm B | Paired obs. |
|---|---|---|---|
| A. Model @ T=0.1 | gemma4 60,000 | Qwen 59,708 | ~59,708 (direct) |
| B. Model @ T=0.0 | gemma4 500 | Qwen 500 | ~500 (direct) |
| C. Temperature, gemma4 | T=0.1 matched | T=0.0 | ~500 (filtered) |
| D. Temperature, Qwen | T=0.1 matched | T=0.0 | ~500 (filtered) |
| E. Persona effect | each persona arm | its own no-persona arm | 50 images |

Every pairing is reported as an intersection on `(persona_id, image_id)`, so a short or misaligned arm surfaces at this step rather than inside a notebook. A `WARNING: … loses >50% of its records to the intersection` means one arm is incomplete — check it before analysing.

Comparison A carries the full statistical power of the published design. C and D span only the 10 personas of the T=0.0 subset; raise `AGENTS_PER_PROFILE` in `run-temperature0-ablation.sh` if the paper needs wider coverage there.

### One caveat for comparison D

The published Qwen arm ran through Ollama (Q4_K_M quantised) while the T=0.0 Qwen arm runs HF bf16. Quantisation therefore varies alongside temperature. Comparison A is unaffected — both its arms are what they claim — but D should be described as *temperature and precision* unless a bf16 Qwen run at T=0.1 is added:

```bash
MODELS="Qwen/Qwen3-VL-8B-Instruct" TEMPERATURE=0.1 \
  bash run-gemma-sanity-check.sh
```

---

## Environment overrides

Both scripts:

| Variable | Default | Notes |
|---|---|---|
| `LIMIT` | *(unset)* | Cap triples — smoke testing |
| `STAGES` | `persona no_persona` | Run one stage alone if needed |
| `NP_RUNS` | `5` (sanity-check) / `1` (ablation) | No-persona passes over the image set |
| `MAX_CONCURRENT` | `1` | HF generation is sequential; leave at 1 |
| `SKIP_GPU_CHECK` | `0` | Bypass the "is the GPU free" preflight |
| `DIMENSION` | `economic_status` | Persona dimension under test |
| `FIX` | `gender=Female,political_spectrum=Conservative,personality=Analytical` | Levels held constant |

`run-gemma-sanity-check.sh` only: `MODEL`, `BACKEND` (`hf` / `ollama`), `TEMPERATURE`.
`run-temperature0-ablation.sh` only: `MODELS` (space-separated), `AGENTS_PER_PROFILE`.

Smoke test either script in about a minute:

```bash
LIMIT=10 bash run-gemma-sanity-check.sh
```

---

## Known issues in the published configuration

Discovered while wiring the temperature flag; they affect how the new paper should describe the setup.

**`ChatOllama` silently discarded three parameters.** It declares `reasoning`, not `think`, and `options` is not a field at all (the class inherits `extra="ignore"`). Verified against the pinned langchain-ollama 1.0.1: the published annotator singleton resolves to `think=None`, `num_ctx=None`, `seed=None`.

- `Seed 42` and `Context window 4,096` in the published Table 3 were **never in effect** — those rows should be corrected or dropped.
- Extended reasoning fell back to the model default rather than being set explicitly.
- The two no-persona files, which should differ only in `think`, are statistically indistinguishable (212/250 identical sentiment for the same run/image, 42/250 byte-identical captions). They are the same condition twice, which matters for the NPT vs NPNoT contrast in the new paper.

`build_annotator_node` now passes every parameter as a declared field. The published singleton is deliberately left unchanged so the original corpus stays reproducible.

**No seed is set, on purpose.** Every agent of a profile shares one system prompt, so a fixed seed would make them produce identical annotations and drive within-persona variance to zero. Unseeded sampling is what makes replicate agents meaningful, and it matches what the published run actually did.

**`num_ctx` was raised from 4,096 to 8,192.** The system prompt embeds the 593-label vocabulary at ~3,400 tokens and reasoning adds ~800 more, so 4,096 sat on the overflow boundary and intermittently truncated the JSON — yielding records with a valid sentiment but an empty caption and justification (1 in 10 in the first smoke run). Since the published run never applied `num_ctx` at all, raising it costs no fidelity. Empty-field rate went to 0/40.

**Empty text fields now trigger a retry.** The pipeline previously judged success on `predicted_sentiment` alone, so a record with an empty caption and justification was written as a success — silently thinning the corpus the text analysis is built on. Those responses now re-enter the existing retry ladder.

**Infrastructure failures now abort instead of being retried.** A model that cannot load — missing weights, or an occupied GPU — used to be caught by the annotator's generic exception handler and treated as a bad generation, so every triple re-attempted the 15 GB load and re-validated against the HF Hub. One OOM produced 889 hub request lines against a healthy run's 47, and would have written thousands of empty records before anyone noticed. `HFBackendError` now propagates to the top with the actual cause:

```
Out of VRAM loading google/gemma-4-E4B-it: 14.5 GiB free of 31.4 GiB.
Another job is most likely holding the GPU — check `nvidia-smi` and run the
experiments sequentially.
```

HTTP client loggers (`httpx`, `httpcore`, `huggingface_hub`, `urllib3`, `filelock`) are also pinned to `WARNING`, so the run log carries annotation events rather than request chatter.
