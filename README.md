# Persona Fidelity of Multimodal LLMs Against PerceptSent Annotators

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-locked-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.14-FFD21E?logo=huggingface&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?logo=langchain&logoColor=white)
![Data](https://img.shields.io/badge/data-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![tests](https://img.shields.io/badge/tests-173-4c1)
![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)

Persona prompts change what multimodal LLMs say about urban scenes, but a change is not
fidelity. This repository holds the experiments of the journal extension of *Stable
Behavior, Limited Variation: Persona Validity in LLM Agents for Urban Sentiment
Perception* (the conference version), on the sentiment label, in three directions:

1. **Scale.** Four open multimodal LLMs of two families and two sizes give the 24
   personas of the conference version on 1,000 images, with the probability of every
   sentiment label read from the model in place of repeated agents.
2. **Serving setup.** One setting changed at a time on the 50 images of the conference
   version shows where its extremity bias comes from.
3. **Fidelity.** PerceptSent's Brazilian (BR) and non-Brazilian (non-BR) annotators rated
   the same 3,270 images, so a Brazilian and an American persona can be set against the
   two groups on the same images with two terms of Population Fidelity: **accuracy**,
   whether each persona is close to the group it names, and **adaptability**, whether the
   gap between the two personas is the gap between the two groups. **Sensitivity**, whether
   a persona changes the answers of its model at all, needs no human reference and is
   reported beside them.

Every answer also carries perception tags, a caption and a justification; the paper
analyses the sentiment label alone and leaves the rest for future work.

## Design

| | |
|---|---|
| Human reference | PerceptSent: 25,000 ratings of 5,000 images; 9,920 by BR annotators (992 tasks), 15,080 by non-BR annotators (1,508 tasks); 3,270 images rated by both groups, with 8,720 BR and 7,630 non-BR ratings from 52 and 66 annotator IDs |
| Personas | The 24 personas of the conference version (gender × economic status × political orientation × personality); a Brazilian persona and an American persona, whose prompts differ in one word, beside no persona |
| Images | Persona set: 1,000 images, the 50 of the conference version and 950 with at least two ratings from each group, stratified by scene type and by the band of the mean human rating. Fidelity set: 3,296 images, the 3,270 shared ones and the 26 images of the conference version outside them |
| Models | Qwen3-VL-8B-Instruct and Gemma-4-E4B-it in bf16, Gemma-4-31B-it and Qwen3.8-27B in 4-bit NF4 on a 32 GB GPU, through transformers, at temperature 0.1 without reasoning; beside the conference corpus (Qwen3-VL-8B under Ollama) and the Gemma-4-E4B corpus of the same design, both on 50 images |
| Answer | The prompt of the conference version, unchanged byte for byte: one sentiment of five, one to five perception tags, a caption and a justification. The analyses read the sentiment label |
| Label probabilities | The probability of each of the five labels, read by teacher forcing after the canonical start of the answer, under the model and under the sampler of the run; one request per persona and image stands for the repeated agents of the conference version |
| Measures | Persona contrasts within image, with 95% intervals from 2,000 bootstrap resamples of the images, and the label variance split into image, persona, their interaction and repeats. Accuracy: 1 − normalised earth mover's distance (nEMD) between the label distribution of a condition and that of a group, pooled and image by image. Adaptability: the gap in mean rating between the two personas, within image, beside the gap between the two groups. Structure needs three groups, so no composite score is computed |

## Repository

```
src/annotator/       annotation pipeline: prompts, transformers and Ollama backends,
                     label scoring, run manifest
src/perceptsent/     human reference: groups, image sets, statistics, fidelity measures,
                     plates
scripts/             run_annotation*.py, smoke_test_model.py, build_*.py, analyze_*.py,
                     hub_inputs.py (images), hub_outputs.py (annotations)
run-all.sh           every run of the paper, in order, on one GPU
run-extension.sh     the runs of one model
run-serving-setup-check.sh
                     one setting changed at a time on the 50 images of the conference
                     version
data/                PerceptSent ratings, prompt vocabulary, image lists, persona files,
                     the BR and non-BR annotator groups
outputs/analysis/    analysis tables; the annotations of the runs are in the Hugging Face
                     dataset and land in outputs/ when pulled
notebooks/           human_groups, per_image, fidelity, serving_setup: one per analysis,
                     drawing the plates
figures/             the plates, PDF and PNG
tests/               173 tests that load no model and reach no network
```

Git holds the code, the commands and the inputs the runs need. Images and annotations
live in the private Hugging Face dataset, and the scripts move them in and out.

## Installation

Python 3.11 and a recent [uv](https://docs.astral.sh/uv/) (the lock was written by uv
0.13). The repository is private: clone it with an SSH key or a personal access token.

```bash
git clone https://github.com/neemiasbsilva/mllm-perceptsent-persona-fidelity.git
cd mllm-perceptsent-persona-fidelity
uv sync --locked --all-groups
uv run pytest
```

`uv sync` is exact: the groups it is not given are uninstalled. `hf` holds the
transformers backend (torch, transformers, bitsandbytes on Linux), `notebooks` the
plotting stack, `dev` pytest; the tests need `hf`.

## Data

| What | Where |
|---|---|
| PerceptSent ratings | `data/perceptsent-raw/dataset.json`, the public release ([Lopes et al., 2023](https://doi.org/10.1109/TAFFC.2022.3225238)) |
| Prompt vocabulary | `data/unique_perceptions.json`, the 593 labels of the prompt of the conference version |
| Image lists | `data/image_sets/*.txt` and `manifest.json` with the seed, strata and SHA-256 of every list |
| Persona files | `data/personas/nationality.jsonl`, `data/personas/profiles_24.jsonl` |
| Images | private Hugging Face dataset [`neemiasbsilva/mllm-perceptsent-persona-fidelity`](https://huggingface.co/datasets/neemiasbsilva/mllm-perceptsent-persona-fidelity): `raw_images.tar`, exactly the 3,296 images of the lists, with their SHA-256 |
| Annotations | the same dataset, under `outputs/` at the paths the runs write: the conference corpus (`outputs/qwen-vl/`), the Gemma-4-E4B corpus (`outputs/gemma-4-E4B-it_t01/`) and every run of this study (`outputs/extension/<run>/`, `outputs/serving_setup/<run>/`) |
| Annotator groups | `data/annotator_groups/br_assignment_hashes.json`: the MD5 hashes of the 992 PerceptSent tasks answered by Brazilian (BR) annotators, as the public release hashes its task IDs; every other task, 1,508, is non-BR. Released with this study and written by `scripts/build_group_labels.py` from the raw Brazilian file of the PerceptSent authors. Only the analyses need it |
| Checkpoints | the public Hugging Face repositories of the four models |

Fetch the images at the revision the code pins, with a token that can read the dataset:

```bash
export HF_HOME=/path/with/space/huggingface   # before logging in: the token is kept there
uv run hf auth login
uv run python scripts/hub_inputs.py pull       # 296 MiB -> data/raw_images/, checked
```

`pull` unpacks the archive into `data/raw_images/`, the default `IMAGE_DIR`, and checks
every image of every list against its checksum; `--local-dir` unpacks it elsewhere.

The annotations move with `scripts/hub_outputs.py`, which needs a token that can write
to the dataset for `push`:

```bash
uv run python scripts/hub_outputs.py check                 # the token can push
uv run python scripts/hub_outputs.py push --dry-run        # what the Hub lacks, by file
uv run python scripts/hub_outputs.py push                  # every run directory in outputs/
uv run python scripts/hub_outputs.py push outputs/extension/<run>
uv run python scripts/hub_outputs.py pull                  # every run, at main
uv run python scripts/hub_outputs.py pull outputs/qwen-vl --revision <commit>
```

`push` uploads the `*.jsonl` files and the `run_manifest.json` of each run directory that
differ from the Hub, never `run.log`, `outputs/analysis/` or `outputs/smoke/`, and never
deletes a file on the Hub. It snapshots each file up to its last complete record, so it is
safe while a run is still writing. `pull` keeps a local file that differs from the Hub,
such as a run still in progress, unless `--force` is given.

The checkpoints download into `$HF_HOME` the first time a run loads them. On a cluster
whose GPU nodes have no internet, fetch them on the login node first:

```bash
uv run hf download Qwen/Qwen3-VL-8B-Instruct    # 16 GiB
uv run hf download google/gemma-4-E4B-it        # 15 GiB
uv run hf download google/gemma-4-31B-it        # 58 GiB
uv run hf download Qwen/Qwen3.8-27B             # 52 GiB
uv run hf download Qwen/Qwen3-VL-8B-Thinking    # 16 GiB, serving-setup check only
export HF_HUB_OFFLINE=1
```

## Reproducing the experiments

**1. Smoke test** every model and setting before its first run: twenty requests through
the real pipeline and eight checks, from the persona reaching the model to a second
setting being refused in the same directory. Do not start a full run on a FAIL.

```bash
uv run python scripts/smoke_test_model.py --model google/gemma-4-E4B-it
uv run python scripts/smoke_test_model.py --model google/gemma-4-31B-it --precision 4bit
```

**2. Run** each model once. The fidelity stage puts the two nationality personas and no
persona on the 3,296 images; the profile stage puts the 24 personas on a persona set
(1,000 images in the paper).
Requests go image by image, so an interrupted run resumes where it stopped. A request
that still fails after its retries goes to `annotation_failures.jsonl` and the stage goes
on; running the same command again retries it, and a stage stops only when its file
holds no annotation at all. The persona
sets are nested and go in list order, so a run on 1,000 images holds the 300-image set
complete once it passes its 300th image. After every stage the run pushes its directory
to the Hugging Face dataset; a failed push leaves the files in place and says how to
push them later.

```bash
MODEL=Qwen/Qwen3-VL-8B-Instruct bash run-extension.sh
MODEL=google/gemma-4-E4B-it     bash run-extension.sh
MODEL=google/gemma-4-31B-it PRECISION=4bit NEED_GIB=24 bash run-extension.sh
MODEL=Qwen/Qwen3.8-27B      PRECISION=4bit NEED_GIB=24 bash run-extension.sh
MODEL=google/gemma-4-E4B-it STAGES=profiles PROFILE_SET=1000 bash run-extension.sh
```

| Variable | Default | |
|---|---|---|
| `MODEL` | | Hugging Face repository, required |
| `PRECISION` | `bf16` | `4bit` for the 27B to 31B models on a 32 GB card |
| `TEMPERATURE` | `0.1` | |
| `THINK` | `0` | `1` asks for reasoning |
| `PROMPT_VARIANT` | `published` | `no_example`, `shuffled_vocab` |
| `LABEL_PROBS` | `1` | `0` skips the label probabilities |
| `STAGES` | `fidelity profiles` | also `no_persona_profiles` |
| `PROFILE_SET` | `0300` | `0050`, `0300`, `1000`; nested |
| `NEED_GIB` | `17` | GPU memory the run checks for |
| `OUT_ROOT` | `outputs/extension` | |
| `LIMIT` | | cap of requests per stage |
| `PUSH` | `1` (`0` with `LIMIT`) | push the run directory to the dataset after every stage |

Each run writes to `outputs/extension/<model>__<precision>__t<temperature>__<reasoning>/`.
Its `run_manifest.json` records the model, the checkpoint revision, the precision, the
prompt hash, the persona and image files with their hashes and the package versions, and
refuses a second model or setting in the same directory.

**The whole queue in one `screen` session.** `run-all.sh` runs every stage the paper
needs on one GPU, in the order the results are wanted: the smoke tests of the four models,
then of the two reasoning settings at the 4,096-token cap of the serving-setup check (a
FAIL stops the queue), the fidelity stage of each model, the serving-setup check, then the
24 personas on 1,000 images. The small models
run in bf16, the large ones in 4-bit on a 32 GB card. At the rates of the paper's budget
that is about 50 GPU-hours for the fidelity stage, 15 for the serving setup and 120 for
the 24 personas.

```bash
screen -S persona -L -Logfile "$HOME/persona-queue.log"
cd mllm-perceptsent-persona-fidelity
git pull --ff-only
uv sync --locked --all-groups
uv run python scripts/hub_outputs.py check
uv run python scripts/hub_inputs.py pull
bash run-all.sh
```

`Ctrl-a d` detaches and leaves the queue running; `screen -r persona` reattaches and
`tail -f "$HOME/persona-queue.log"` follows it from outside. To resume after a stop, leave
out the steps that are done; each stage skips the annotations it already holds:

```bash
STEPS="smoke_reasoning fidelity serving_setup profiles" bash run-all.sh
STEPS="fidelity serving_setup profiles" bash run-all.sh
STEPS="profiles" bash run-all.sh
LARGE_MODELS="google/gemma-4-31B-it Qwen/Qwen3.6-27B" bash run-all.sh
```

| Variable | Default | |
|---|---|---|
| `STEPS` | `smoke smoke_reasoning fidelity serving_setup profiles` | in this order |
| `SMALL_MODELS` | `Qwen/Qwen3-VL-8B-Instruct google/gemma-4-E4B-it` | bf16 |
| `LARGE_MODELS` | `google/gemma-4-31B-it Qwen/Qwen3.8-27B` | `LARGE_PRECISION` |
| `LARGE_PRECISION` | `4bit` | `bf16` with `LARGE_NEED_GIB=64` on an 80 GB card |
| `THINKING_MODELS` | `Qwen/Qwen3-VL-8B-Thinking google/gemma-4-E4B-it` | the `smoke_reasoning` step |
| `HF_THINK_MAX_NEW_TOKENS` | `4096` | reasoning cap of `smoke_reasoning` and the serving-setup check |
| `FINAL_PROFILE_SET` | `1000` | |

On a cluster whose GPU nodes have no internet, set `PUSH=0` and push from the login node
with `uv run python scripts/hub_outputs.py push`.

**3. Serving setup.** The conference corpus gives 77% extreme labels for Qwen3-VL-8B
under Ollama. This check changes one setting at a time of the reference (transformers,
bf16, temperature 0.1, no reasoning, the unchanged prompt) on the 50 images of the
conference version with the 24 personas and with no persona, for the two small models
(about 15 GPU-hours): reasoning, 4-bit weights, temperature 0 and 0.7, the prompt
without its example, and a shuffled vocabulary.

```bash
bash run-serving-setup-check.sh
```

**4. Analyses** need no GPU and pick up every run under `outputs/extension/`. Pull the
annotations first; the analyses refuse to run without the conference corpus and the
Gemma-4-E4B corpus:

```bash
uv run python scripts/hub_outputs.py pull
uv run python scripts/analyze_human_groups.py   # outputs/analysis/human_groups/
uv run python scripts/analyze_per_image.py      # outputs/analysis/per_image/
uv run python scripts/analyze_fidelity.py       # outputs/analysis/fidelity/<run>/
uv run python scripts/analyze_serving_setup.py  # outputs/analysis/serving_setup/
```

`analyze_human_groups.py` and `analyze_fidelity.py` split the ratings into BR and non-BR
annotators with `data/annotator_groups/br_assignment_hashes.json`. `analyze_human_groups.py` sets the BR and non-BR ratings of the 3,270
shared images side by side: the share of each label, and the gap in mean rating within
image, overall, by the number of ratings each group gave to an image and by stratum, each
with an interval that resamples images and one that resamples annotators.
`analyze_per_image.py` reads the 24 personas of every run on its persona set beside the
two earlier corpora on 50 images: label mix, variance shares, agreement between two
repeats of one request, persona contrasts within image, in mean rating and in the share
of extreme labels, and the distance to the raters of each image, persona against no
persona at a matched budget. For every run it gives the statistics the conference paper
printed: the modal ratio and the sentiment variance within a persona and image (over
the agents of a persona where a run has them, over the label probabilities of one
request otherwise) and the Kruskal-Wallis test over the generated labels grouped by the
24 personas, with its effect size (H - k + 1) / (n - k); on the conference corpus they
reproduce the published 0.871, 0.211 and 0.0078. It also sets the labels with the personas beside those
without a persona on the images both cover (the shares of extreme labels and of Neutral,
paired within image), one answer beside one rater held out against the other raters of
the image, and the agreement with the consensus of the raters by task
(`task_agreement.csv`): Macro F1 and Cohen's kappa on the two binary tasks, the
three-class task and the five-class task of PerceptSent, on the images to which at least
three, four or five of the five raters give the same class, with every persona scored
alone beside the no-persona answers. `analyze_fidelity.py` reads
the three conditions of a run on the images they share and writes one folder per run and
`outputs/analysis/fidelity/report.md`, the table of every model: the label mix of every
condition, the accuracy of each condition for each group, pooled and image by image
beside one rater, the paired differences between a persona and the others on its own
group, the gap between the two personas against the gap between the groups, and how
often the generated label is the most probable one under the label probabilities.
`analyze_serving_setup.py` sets every setting of step 3 against the earlier corpus of its
model on the 50 images. `analyze_per_image.py` and `analyze_serving_setup.py` name in
their report a condition or setting whose stage has not ended, read from
`run_manifest.json`, and leave it out of the tables and of the plates until the manifest
records the stage as finished; its file is on the Hub while the stage runs.

**5. Plates.** Each notebook reads one analysis and draws the plates of the paper into
`figures/`:

```bash
for notebook in human_groups per_image fidelity serving_setup; do
  uv run jupyter execute --inplace notebooks/$notebook.ipynb
done
uv run python -c "
import sys, nbformat
for path in sys.argv[1:]:
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
        cell.metadata.pop('execution', None)
    nbformat.write(notebook, path)
" notebooks/*.ipynb
```

The notebooks are kept in git without outputs. Executing one writes the image of every
plate, the printed lines, the execution counts and the timing of each cell into the
`.ipynb`; the second command erases all of that and leaves the cells and the notebook
metadata as they are, so run it every time after the notebooks, also after running one
from Jupyter or an editor. The plates themselves are the files in `figures/`.

`fidelity` sets the models side by side in `figures/fidelity/`. The plates use Helvetica,
or Nimbus Sans where Helvetica is not installed, so a plate redrawn on another machine can
differ in its bytes. A plate drawn from a script instead of a notebook needs
`MPLBACKEND=Agg`: under the default backend of macOS the figure takes the resolution of
the screen, the framed plates come out a twentieth of a point apart, and their bytes
change.

## What every annotation records

Beside the four fields of the answer, every record holds `label_probs` and
`label_probs_sampled` (the five labels under the model and under the sampler of the run),
`label_mass` (the probability the five labels hold after the canonical start),
`label_context` (`prompt`, or `post_reasoning`), `raw_response`, `prompt_variant`, and
`generation`: model, backend, precision, reasoning flag, temperature, token counts,
timings and reasoning text.

## Results: four models and 1,000 images

The 24 personas on 1,000 images, one request per persona and image, with the label
probabilities in place of repeated agents (`outputs/analysis/per_image/report.md`).
Qwen3-VL-8B returned 23,971 valid answers of 24,000 and Gemma-4-E4B 23,986; the 29 and 14
requests without one (0.12% and 0.06%) could not be parsed after three attempts, below the
0.49% of the conference corpus. Gemma-4-31B and Qwen3.8-27B returned a valid answer to
all 24,000.

The numbers are read from the label probabilities of each answer. For three models the
generated label is the most probable one as often as those probabilities expect, within
half a point; Qwen3.8-27B falls short, at 91% against 96%, as it does with the nationality
personas. Read from its generated labels it gives 17% extreme labels in place of 13%, the
image explains 89% of its label variance in place of 91% and the persona 0.7% either way,
and its low-income persona rates 0.154 points below the high-income one in place of 0.137:
no finding below depends on the reading. The report sets both readings side by side.

- **The extremity bias depends on the serving setup.** The conference corpus gives 77%
  extreme labels (Negative or Positive), against 40% among the human ratings of the same
  50 images. The same model through transformers without reasoning gives 31% on 1,000
  images, below the 36% of the people who rated them, and Gemma-4-E4B 14%, with 49% of
  its labels on Neutral against 22% for people. Gemma-4-31B gives 53%, but not as a
  collapse towards both ends: 43% of its labels are Positive, against 25% for people,
  while its Negative and Neutral shares (9% and 20%) stay near theirs (11% and 22%).
  Qwen3.8-27B gives 13%, with 44% of its labels on Neutral, as Gemma-4-E4B does. Without
  reasoning Qwen3-VL-8B all but abandons Neutral (3%) and concentrates on Slightly
  negative (40%). The two models that hedge are the small Gemma and the large Qwen: how a
  model uses the scale follows neither its family nor its size.
- **The image explains the label, the persona does not.** The image explains 89% and 94%
  of the label variance in the two corpora on 50 images and 95%, 90%, 84% and 91% for
  Qwen3-VL-8B, Gemma-4-E4B, Gemma-4-31B and Qwen3.8-27B on 1,000; the persona 0.9% and
  0.8% on 50 images and 0.4%, 1.4%, 1.3% and 0.7% on 1,000. What the image loses in
  Gemma-4-31B goes to the interaction of image and persona, 14.6% of its variance against
  3.5% to 7.3% in the other runs: its personas disagree on particular images more than
  those of the other three models do, without one persona rating higher or lower
  throughout. Among the human raters
  the image explains 65% on the 50 images and 59% on the 1,000, and the rest is
  disagreement between the raters of an image. Two repeats of one request agree on the
  label in 82% of the pairs in the conference corpus, 99% in the Gemma-4-E4B corpus, and
  95% to 99% under the label probabilities on 1,000 images.
- **The persona contrasts stay small, and one model does not keep their direction.**
  Economic status has the largest effect in every run: a low-income persona rates 0.275
  scale points below a high-income one in the conference corpus, 0.179 in the Gemma-4-E4B
  corpus, and 0.142, 0.188, 0.204 and 0.137 for Qwen3-VL-8B, Gemma-4-E4B, Gemma-4-31B and
  Qwen3.8-27B on 1,000 images. The Empathetic persona rates 0.06 to 0.20 points above the
  Analytical one; in Gemma-4-31B that contrast is as large as economic status (0.198).
  Political orientation comes after personality in every run but one: for Qwen3-VL-8B on
  1,000 images the two contrasts are as large as each other (0.061 and 0.058, with
  overlapping intervals). The Progressive persona rates 0.04 to 0.10 points above the
  Conservative one in five of the six runs, and Gemma-4-31B reverses it (−0.119, from
  −0.163 to −0.075). Gender has no effect on 50 images; on 1,000 its
  contrast stays within 0.016 points of zero in three of the four models, excluding zero
  in the two small ones and not in Qwen3.8-27B (−0.002, from −0.007 to +0.004), and
  reaches 0.070 in Gemma-4-31B, whose female persona rates lower. Gemma-4-31B separates
  its personas more than the other three models on every contrast, while Qwen3.8-27B, of
  similar size, has no contrast larger than those of the two small models: the difference
  is not one of size. None reaches a third of the distance between two adjacent labels.
  Read on the share of extreme labels, the same contrasts reach 10 percentage points in
  Gemma-4-31B, where the low-income and the Progressive persona each give extreme labels
  that much less often than their counterparts, and stay at about 7 points or below in
  the other five runs.
- **At a matched budget, a persona brings no model closer to people.** With five answers
  per image the persona and no-persona conditions cannot be told apart in either corpus.
  With one answer per image on 1,000 images, the persona answers of Qwen3-VL-8B are
  slightly farther from the raters of each image (+0.011 nEMD, from +0.007 to +0.015),
  those of Gemma-4-31B farther by the widest margin (+0.021, from +0.016 to +0.027), and
  those of Gemma-4-E4B and Qwen3.8-27B at a distance that cannot be told apart from that
  of their no-persona answers (−0.000, from −0.004 to +0.003, and +0.004, from −0.000 to
  +0.008). These distances are those of one rater: on the 1,000 images one rater is 0.207
  nEMD from the other four raters of the same image (from 0.200 to 0.215), and one answer
  scored against those same four raters is 0.196 to 0.214 away with a persona and 0.192
  to 0.203 without one.
- **A persona takes labels away from Neutral, and adds extreme labels in one model.** On
  the same images, the 24 personas lower the share of Neutral labels of every model: from
  17% to 3% in Qwen3-VL-8B, from 56% to 49% in Gemma-4-E4B, from 47% to 20% in
  Gemma-4-31B and from 49% to 44% in Qwen3.8-27B. The share of extreme labels rises in
  Gemma-4-31B (+8.2 points, from +6.3 to +10.2), falls in Gemma-4-E4B (−5.7, from −7.0 to
  −4.4) and in Qwen3-VL-8B (−1.9, from −2.8 to −0.9), and does not move in Qwen3.8-27B
  read from its label probabilities (−0.6, from −1.7 to +0.4; −3.5 read from its
  generated labels). In the conference corpus the personas add 11 to 12 points to it.
- **Agreement with the raters' consensus depends on the resolution of the task, with or
  without a persona.** On the images to which at least three of the five raters give the
  same class (1,000 for the two binary tasks, 903 for three classes, 730 for the five
  labels), Macro F1 with one persona is 0.73 to 0.82 on the binary tasks, 0.56 to 0.68 on
  three classes and 0.45 to 0.48 on the five labels; without a persona it is 0.74 to
  0.83, 0.59 to 0.69 and 0.45 to 0.52. The quadratic kappa on the five labels stays
  between 0.68 and 0.79. A persona lowers Macro F1 on all four tasks in Qwen3-VL-8B (by
  0.016 to 0.130), raises it on the binary and three-class tasks in Gemma-4-E4B and
  Qwen3.8-27B (by 0.013 to 0.045), and raises it on the five labels in no model. Across
  the 24 personas of one model, Macro F1 on the task that sets the positive labels
  against the rest runs from 0.654 to 0.825 in Gemma-4-E4B and from 0.679 to 0.838 in
  Qwen3.8-27B: the persona that agrees best is the one whose shift offsets the tendency
  of its model, which assigns Neutral to about half of the images.

![Label mix of the agents and of the human raters](figures/per_image/fig_label_mix.png)

![Share of the label variance by source, with the measures of every run](figures/per_image/fig_variance_shares.png)

![Persona contrasts, per image](figures/per_image/fig_persona_contrasts.png)

The three plates are one column of the article wide and drawn at their printed size, so
that their text has one size. In the plate of the variance, the bar of each run splits
its label variance into the image, the repeats of one request, the interaction of image
and persona, and the persona, under the human raters of the same images; beside the bar
are the share of the persona, the effect size of the Kruskal-Wallis test over the 24
personas, the modal ratio and the sentiment variance, the measures the conference paper
reported.

The plates name the two earlier corpora by their model and by the citation their study
has in the manuscript: (da Silva et al., 2026b) is the conference corpus, Qwen3-VL-8B
under Ollama, and (da Silva et al., 2026c) the Gemma-4-E4B corpus, through transformers.
In the plate of the contrasts they are drawn in grey, as references on 50 images, under
the four runs on 1,000 images. Each of the four models has a colour and a marker shape
of its own (blue circle, vermilion square, green diamond, mauve triangle), because one
pair of the four colours is close for colour-blind readers, and an earlier corpus has
the shape of its model.

## Results: nationality personas against BR and non-BR annotators

Four models under three conditions, the Brazilian persona, the American persona and no
persona, on the 3,296 images; every number is in `outputs/analysis/human_groups/report.md`
and `outputs/analysis/fidelity/report.md`.

- **BR and non-BR annotators agree on sentiment.** On the 3,270 images both groups rated,
  the mean rating is +0.35 for BR and +0.37 for non-BR annotators, with 36% and 37%
  extreme labels; label by label the shares differ by at most 1.3 percentage points
  (Positive). Within image the gap is −0.025 scale points, from −0.054 to +0.006
  resampling images and from −0.148 to +0.104 resampling annotators, and a permutation
  test finds no more variation across images than rating noise produces (p = 0.255).
  Three subsets show a gap whose interval over images excludes zero: the 2,180 images
  with at least two ratings from each group (−0.075), the other 1,090 shared images, with
  one rating from one of the groups (+0.075), and the images of the negative band, with a
  mean rating of −0.6 or below (−0.079). The interval
  that resamples annotators includes zero for each of them, as it does for every
  stratum, and the sign changes between the two kinds of shared image, so these gaps are
  not read as differences between the two populations. As distributions the two groups
  are 0.006 apart in nEMD, so each stands in for the other with an accuracy of 0.994.
- **Sensitivity: a nationality persona changes the label mix, whichever it names.** The
  share of Neutral falls from 17% to 8% in Qwen3-VL-8B, from 55% to 47–48% in Gemma-4-E4B,
  from 48% to 25–27% in Gemma-4-31B and from 51% to 45–47% in Qwen3.8-27B. Extreme labels
  rise in all four models under the Brazilian persona and in three under the American
  one, which leaves Gemma-4-E4B at 20%; they rise most in Gemma-4-31B, from 46% to
  56–57%. The
  two personas differ on any label by at most 2.3 percentage points, while either differs
  from no persona by up to 22.
- **Accuracy: no persona is closer to its own group.** Every condition of every model has
  an accuracy between 0.86 and 0.96 for both groups, below the 0.994 of the other
  annotator group. In all four models the condition most accurate for BR annotators is
  also the most accurate for non-BR annotators: no persona for Qwen3-VL-8B, the Brazilian
  persona for Gemma-4-E4B and the American persona for Gemma-4-31B and Qwen3.8-27B. The
  accuracy of a persona for its own group minus that of the other persona is −0.000 and
  +0.000 for Qwen3-VL-8B, +0.008 and −0.008 for Gemma-4-E4B, −0.008 and +0.008 for
  Gemma-4-31B and −0.009 and +0.009 for Qwen3.8-27B, for BR and non-BR annotators: under a
  persona the models are 10 to 18 times farther from either group than the two groups are
  from each other, so a persona that moves towards one group moves towards the other.
  Against no persona both personas are more accurate in Gemma-4-E4B, Gemma-4-31B and
  Qwen3.8-27B, by 0.006 to 0.032, and less accurate in Qwen3-VL-8B, by about 0.02. Image
  by image, one answer against the other raters of a group scores 0.79 to 0.82, beside
  0.80 for one BR annotator and 0.79 for one non-BR annotator against the others.
- **Adaptability: the personas differ as little as the groups.** The gap in mean rating
  between the Brazilian and the American persona is −0.002 for Qwen3-VL-8B, +0.021 for
  Gemma-4-E4B, +0.033 for Gemma-4-31B and −0.039 for Qwen3.8-27B, beside −0.025 for the
  annotators, and the two prompts give the same expected rating on 96%, 91%, 89% and 79%
  of the images. With the annotators' interval over images the Qwen models reproduce
  their gap and the Gemma models amplify it with the opposite sign; with the interval
  that resamples annotators all four reproduce it. As distributions the two personas are
  0.003 to 0.012 apart in nEMD against 0.006 between the groups, a ratio A between 0.42
  and 1.95 that says little with a denominator this close to zero.

For Qwen3.8-27B the generated label is the most probable one under the label
probabilities in 88% to 93% of the answers, where the sampler expects 96% to 97%: the
model mostly answers with indented JSON, and the probabilities are scored after the
compact start. Read from its generated labels, its persona gap is −0.037 (from −0.050 to
−0.025) and every outcome is the same.

![BR and non-BR annotators on the same images](figures/human_groups/fig_group_labels.png)

![Label mix of the three conditions of every model](figures/fidelity/fig_fidelity_labels.png)

![Accuracy of the personas for each group, and the gap between them](figures/fidelity/fig_fidelity_sentiment.png)

![Within-image gap between BR and non-BR annotators](figures/human_groups/fig_sentiment_gap.png)

## Results: serving setup

On the 50 images of the conference version with the 24 personas
(`outputs/analysis/serving_setup/report.md`), Qwen3-VL-8B gives 72% extreme labels with
its reasoning checkpoint through transformers, five points below the 77% of the
conference corpus under Ollama (from −8 to −2, paired within image), and 40% to 48% under
every setting without reasoning; its reference, at 42%, is 36 points below the corpus
(from −45 to −25). With no persona transformers gives 48% without reasoning and 66% with
it, and the conference corpus 66% and 65% in its two no-persona runs. Of the settings
changed, reasoning alone brings the model to the extremity of the conference corpus.
Gemma-4-E4B reproduces its earlier corpus under the reference (22%, within one point);
reasoning adds ten points (32%, from +3 to +18), 4-bit weights remove thirteen (10%, from
−21 to −5) and the prompt without its example eleven (12%, from −18 to −4). The income
contrast survives every setting of both models, from −0.07 to −0.33 scale points, and the
persona never explains more than 2.4% of the label variance. On the share of extreme
labels, the settings move each model more than its personas do: reasoning moves
Qwen3-VL-8B by 30 points where its persona contrasts stay at about 7 or below, and
reasoning, 4-bit weights and the prompt without its example move Gemma-4-E4B by 10 to 13
points where its persona contrasts stay at about 5 or below.

![Label mix of each model under every setting of the serving-setup check](figures/serving_setup/fig_serving_setup.png)

The first row of each model is its earlier corpus, named by the same citation.

## Builds on

```bibtex
@inproceedings{urbcom26-neemias,
  title     = {Stable Behavior, Limited Variation: Persona Validity in LLM Agents for Urban Sentiment Perception},
  author    = {Neemias B da Silva and Rodrigo Minetto and Daniel Silver and Thiago H Silva},
  year      = {2026},
  booktitle = {Proc. of IEEE DCOSS-IoT-UrbCom},
  address   = {Reykjavik, Iceland},
  eprint    = {2604.28048},
  archivePrefix = {arXiv}
}

@inproceedings{silva2026persona,
  title     = {Persona Prompting in Multimodal Urban Perception: Descriptive Convergence and Interpretive Variation},
  author    = {Neemias Buceli da Silva and Matt Ratto and Myriam Delgado and Rodrigo Minetto and Daniel Silver and Thiago H. Silva},
  booktitle = {EMNLP26 Workshop on Pluralistic AI {\&} NLP: Diversity-aware, Sociotechnical, Responsible Alignment (PANDORA)},
  year      = {2026},
  eprint    = {2605.29064},
  archivePrefix = {arXiv}
}

@misc{dasilva2026populationfidelity,
  title  = {Population Fidelity: Evaluating Population Representativeness in LLMs},
  author = {Neemias B. da Silva and Martin Lukk and Ali Sutani and Abhishek Moturu and Harris Yang and Daniel Silver and Matt Ratto and Thiago H. Silva},
  year   = {2026},
  eprint = {2609.36253},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@article{PerceptSent,
  author  = {Lopes, Cesar Rafael and Minetto, Rodrigo and Delgado, Myriam Regattieri and Silva, Thiago H},
  journal = {IEEE Transactions on Affective Computing},
  title   = {{P}ercept{S}ent - Exploring Subjectivity in a Novel Dataset for Visual Sentiment Analysis},
  year    = {2023},
  volume  = {14},
  number  = {3},
  doi     = {10.1109/TAFFC.2022.3225238}
}
```

## License

[CC BY 4.0](LICENSE). The images are PerceptSent's, and their reuse follows the terms of
PerceptSent.

## Acknowledgments

Supported by the SocialNet project (FAPESP 2023/00148-0), CNPq (314603/2023-9,
441444/2023-7, 409669/2024-5, 444724/2024-9), and INCT TILD-IAR (CNPq 408490/2024-1).
