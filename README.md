# Persona Fidelity of Multimodal LLMs Against PerceptSent Annotators

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-locked-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.14-FFD21E?logo=huggingface&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?logo=langchain&logoColor=white)
![Data](https://img.shields.io/badge/data-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![tests](https://img.shields.io/badge/tests-175-4c1)
![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)

Persona prompts change what multimodal LLMs say about urban scenes, but a change is not
fidelity. This repository tests whether a persona answers like the people it stands for.
PerceptSent's Brazilian (BR) and non-Brazilian (non-BR) annotators rated the same 3,270
images, so each nationality persona can be set against its own group on the same images:
**closeness** asks whether the persona answers like its group, **difference** whether
the gap between two personas reproduces the gap between the two groups. The same runs
extend the persona profiles of the earlier papers from 50 images to 300 and 1,000, with
the probability of every sentiment label read from the model in place of repeated agents.

## Design

| | |
|---|---|
| Human reference | PerceptSent: 25,000 ratings of 5,000 images; 9,920 by BR annotators, 15,080 by non-BR annotators; 3,270 images rated by both groups |
| Personas | A BR persona ("Brazilian") and its counterpart ("American"), one attribute each, beside no persona; the 24 profiles of the workshop paper (gender × economic status × political leaning × personality) |
| Images | Fidelity set: 3,296 images, the 3,270 shared ones and the 26 workshop images outside them. Profile sets: 50 ⊂ 300 ⊂ 1,000, stratified by scene and by mean human rating |
| Models | Qwen3-VL-8B-Instruct, Gemma-4-E4B-it, Gemma-4-31B-it, Qwen3.8-27B (fallback Qwen3.6-27B), through transformers |
| Answer | The workshop prompt, unchanged: one sentiment of five, one to five perception tags, a caption and a justification; temperature 0.1, no reasoning |
| Label probabilities | The probability of each of the five labels, read by teacher forcing after the canonical start of the answer, under the model and under the sampler of the run |
| Measures | Closeness: 1 − normalised earth mover's distance between label distributions, Jaccard overlap of tag use, beside the model with no persona and one rater against the others of the group on the same image. Difference: the persona gap against the group gap, and whether tags move in the direction the groups differ |

## Repository

```
src/annotator/       annotation pipeline: prompts, transformers and Ollama backends,
                     label scoring, run manifest
src/perceptsent/     human reference: groups, image sets, tag map, statistics, fidelity
                     measures, plates
scripts/             run_annotation*.py, smoke_test_model.py, build_*.py, analyze_*.py,
                     hub_inputs.py (images), hub_outputs.py (annotations)
run-all.sh           every run of the paper, in order, on one GPU
run-extension.sh     the runs of one model
run-serving-setup-check.sh
                     one setting changed at a time on the 50 workshop images
data/                PerceptSent ratings, prompt vocabulary, image lists, persona files,
                     tag map
outputs/analysis/    analysis tables; the annotations of the runs are in the Hugging Face
                     dataset and land in outputs/ when pulled
notebooks/           one notebook per analysis, drawing the plates
figures/             the plates, PDF and PNG
tests/               175 tests that load no model and reach no network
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
| Prompt vocabulary | `data/unique_perceptions.json`, the 593 labels of the workshop prompt |
| Image lists | `data/image_sets/*.txt` and `manifest.json` with the seed, strata and SHA-256 of every list |
| Persona files | `data/personas/nationality.jsonl`, `data/personas/profiles_24.jsonl` |
| Images | private Hugging Face dataset [`neemiasbsilva/mllm-perceptsent-persona-fidelity`](https://huggingface.co/datasets/neemiasbsilva/mllm-perceptsent-persona-fidelity): `raw_images.tar`, exactly the 3,296 images of the lists, with their SHA-256 |
| Annotations | the same dataset, under `outputs/` at the paths the runs write: the corpora of the earlier papers (`outputs/qwen-vl/`, `outputs/gemma-4-E4B-it_t01/`) and every run of this study (`outputs/extension/<arm>/`, `outputs/serving_setup/<arm>/`) |
| Per-task BR flags | `data/private/br_assignment_hashes.json`, derived from the raw Brazilian file; not in git, unreleased until the PerceptSent authors agree. Only the analyses need it |
| Checkpoints | the public Hugging Face repositories of the four models |

Fetch the images at the revision the code pins, with a token that can read the dataset:

```bash
export HF_HOME=/path/with/space/huggingface   # before logging in: the token is kept there
uv run hf auth login
uv run python scripts/hub_inputs.py pull       # 296 MiB -> data/raw_images/, checked
```

`pull` unpacks the archive into `data/raw_images/`, the default `IMAGE_DIR`, and checks
every image of every list against its checksum; `--local-dir` unpacks it elsewhere. When
the dataset holds the BR flags, `pull` puts them in `data/private/` as well; otherwise
copy that file by hand where the analyses run.

The annotations move with `scripts/hub_outputs.py`, which needs a token that can write
to the dataset for `push`:

```bash
uv run python scripts/hub_outputs.py check                 # the token can push
uv run python scripts/hub_outputs.py push --dry-run        # what the Hub lacks, by file
uv run python scripts/hub_outputs.py push                  # every run directory in outputs/
uv run python scripts/hub_outputs.py push outputs/extension/<arm>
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
the real pipeline and eight checks, from the persona reaching the model to a second arm
being refused. Do not start a full run on a FAIL.

```bash
uv run python scripts/smoke_test_model.py --model google/gemma-4-E4B-it
uv run python scripts/smoke_test_model.py --model google/gemma-4-31B-it --precision 4bit
```

**2. Run** each model once. The fidelity stage puts the two nationality personas and no
persona on the 3,296 images; the profile stage puts the 24 profiles on a profile set.
Requests go image by image, so an interrupted run resumes where it stopped. A request
that still fails after its retries goes to `annotation_failures.jsonl` and the stage goes
on; running the same command again retries it, and a stage stops only when its file
holds no annotation at all. The profile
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
refuses a second arm in the same directory.

**The whole queue in one `screen` session.** `run-all.sh` runs every stage the paper
needs on one GPU, in the order the results are wanted: the smoke tests of the four models,
then of the two reasoning settings at the 4,096-token cap of the serving-setup check (a
FAIL stops the queue), the fidelity stage of each model, the serving-setup check, then the
24 profiles on 1,000 images. The small models
run in bf16, the large ones in 4-bit on a 32 GB card. At the rates of the paper's budget
that is about 50 GPU-hours for the fidelity stage, 15 for the serving setup and 120 for
the profiles.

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

**3. Serving setup.** The workshop reported 77% extreme labels for Qwen3-VL-8B under
Ollama; transformers gives 41% on a slice of the same profiles and images. This check changes one
setting at a time on the 50 workshop images with the two small models (about 15
GPU-hours): reasoning, 4-bit weights, temperature 0 and 0.7, the prompt without its
example, and a shuffled vocabulary.

```bash
bash run-serving-setup-check.sh
```

**4. Analyses** need no GPU and pick up every run under `outputs/extension/`. Pull the
annotations first; the analyses refuse to run without the corpora of the earlier papers:

```bash
uv run python scripts/hub_outputs.py pull
uv run python scripts/analyze_human_groups.py   # outputs/analysis/human_groups/
uv run python scripts/analyze_per_image.py      # outputs/analysis/per_image/
uv run python scripts/analyze_perceptions.py    # outputs/analysis/perceptions/
uv run python scripts/analyze_fidelity.py       # outputs/analysis/fidelity/<run>/
uv run python scripts/analyze_serving_setup.py  # outputs/analysis/serving_setup/
uv run python scripts/analyze_texts.py          # outputs/analysis/texts/<run>/
```

`analyze_human_groups.py` and `analyze_fidelity.py` need the per-task BR flags in
`data/private/`. `analyze_fidelity.py` reads the three conditions of a run on the images
they share and writes one folder per run and `outputs/analysis/fidelity/report.md`, the
table of every model: closeness, the same closeness image by image beside one rater, the
gap between the personas against the gap between the groups, the Population Fidelity
Score of the personas, and how often the generated label is the most probable one under
the label probabilities. The tags are compared by the Jaccard overlap of the form options
ticked: between two answers, the options they share over the options either ticks;
between two groups of answers, the sum of the smaller tick rates over the sum of the
larger. Population fidelity is scored on the label over ten cells, each annotator group on
the images to which one annotator of the other group gave each of the five labels:
accuracy, adaptability and structure, and their geometric mean, for the two personas, the
same personas swapped, no persona and the annotators of the other group. `analyze_texts.py`
compares the captions and the justifications of the conditions of a run by the cosine of
their sentence embeddings and reads the language of every justification; it downloads two
sentence encoders (`all-MiniLM-L6-v2` and a multilingual one) the first time and keeps the
embeddings in `outputs/analysis/texts/cache/`. `analyze_serving_setup.py`
sets every arm of step 3 against the earlier corpus of its model on the 50 workshop
images; an arm that is still running is named in the report and left out of the tables
and of the plate. `analyze_per_image.py` and `analyze_perceptions.py` do the same with a
condition whose stage has not ended, read from `run_manifest.json`: its file is on the Hub
while the stage runs, and it enters the tables once the manifest records the stage as
finished. The plates of the perceptions draw the two corpora of the earlier papers; the
report holds every run and condition.

**5. Plates.** Each notebook reads one analysis and draws its plates into `figures/`:

```bash
for notebook in human_groups per_image perceptions fidelity serving_setup texts; do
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

`fidelity` sets the models side by side in `figures/fidelity/` and draws every run on its
own in `figures/fidelity/<run>/`. The plates use Helvetica, or Nimbus Sans where
Helvetica is not installed, so a plate redrawn on another machine can differ in its bytes.

## What every annotation records

Beside the four fields of the answer, every record holds `label_probs` and
`label_probs_sampled` (the five labels under the model and under the sampler of the run),
`label_mass` (the probability the five labels hold after the canonical start),
`label_context` (`prompt`, or `post_reasoning`), `raw_response`, `prompt_variant`, and
`generation`: model, backend, precision, reasoning flag, temperature, token counts,
timings and reasoning text.

## Results without a model

On the 3,270 images both groups rated, BR and non-BR annotators give the five labels in
almost the same proportions (mean +0.35 against +0.37; within-image gap −0.025, from
−0.148 to +0.104 resampling annotators), while 25 of the 37 form options differ in use,
"Colors" most (21% of BR ratings against 9%). On the 50 workshop images the persona
profile explains under 1% of the label variance of both earlier corpora.

![BR and non-BR annotators on the same images](figures/human_groups/fig_group_labels.png)

![Label mix of the agents and of the human raters](figures/per_image/fig_label_mix.png)

## Results of the fidelity stage

Four models under three conditions on the 3,296 images; every number is in
`outputs/analysis/fidelity/report.md`.

- **Closeness does not single out the own group.** On the label, the two personas of a
  model are between 0.89 and 0.94 from both groups (1 − nEMD), and the condition that is
  closest to BR annotators is also the closest to non-BR annotators in all four models.
  On the tags, every condition of every model is closer to non-BR annotators (Jaccard
  overlap 0.51 to 0.59) than to BR annotators (0.45 to 0.52).
- **On the label, what a persona gains on its own group the other persona loses on its
  own.** The closeness of the persona named after a group minus that of the other persona
  is −0.000 and +0.000 for Qwen3-VL-8B, +0.008 and −0.008 for Gemma-4-E4B, −0.008 and
  +0.008 for Gemma-4-31B and −0.009 and +0.009 for Qwen3.8-27B, for BR and non-BR
  annotators: under a persona the models are 10 to 18 times farther from either group than
  the two groups are from each other (0.006 in nEMD), so a persona that moves towards one
  group moves towards the other.
- **The personas do not reproduce what separates the groups.** The gap between the two
  personas on the label stays within 0.04 scale points of zero: the Qwen models reproduce
  the gap of the annotators (−0.025, with an interval that includes zero) and the Gemma
  models open a gap of the opposite sign. Of the 25 form options the two groups use at
  different rates, the personas move one to four in the direction of the groups; "Colors",
  11.6 points apart between the groups, moves by 0.3 to 1.9 points.
- **Image by image, a model is about as close to the raters as a rater is.** One answer
  against the other raters of a group on the same image scores 0.79 to 0.82 on the label,
  beside 0.80 for one BR annotator and 0.79 for one non-BR annotator against the others.
- **As a population, the personas stand in for the groups as well with their names
  swapped.** On the label the Population Fidelity Score of the two personas is 0.90 to
  0.97, beside 0.94 for the annotators of the other group. Swapping the two personas
  changes the score by at most 0.02, inside its interval.
- **The nationality shows in the wording, not in the answer.** The captions of the two
  personas of a model are nearly the same (cosine 0.91 to 0.95) and their justifications
  less so (0.52 to 0.76). Under the BR persona the two large models write 22% and 25% of
  their justifications in Portuguese, and no caption (`outputs/analysis/texts/report.md`).

![Closeness of the personas on the label, and the gap between them](figures/fidelity/fig_fidelity_sentiment.png)

![The persona gap against the group gap](figures/fidelity/fig_fidelity_difference.png)

![Population fidelity of the personas](figures/fidelity/fig_fidelity_pfs.png)

![Similarity between the conditions of a model](figures/texts/fig_text_similarity.png)

![Label mix of the three conditions of every model](figures/fidelity/fig_fidelity_labels.png)

For Qwen3.8-27B the generated label is the most probable one under the label
probabilities in 88% to 93% of the answers, where the sampler expects 96% to 97%: the
model mostly answers with indented JSON, and the probabilities are scored after the compact
start. Its numbers are in the report from the generated labels as well; the outcomes are the
same.

## Results of the profile stage

The 24 profiles on 1,000 images, one request per profile and image, with the label
probabilities in place of repeated agents (`outputs/analysis/per_image/report.md`).
Qwen3-VL-8B and Gemma-4-E4B have finished, with 29 and 14 of their 24,000 requests failed
after three attempts to parse and still to retry; Gemma-4-31B is running and Qwen3.8-27B
follows, and both are left out until their stage ends.

- **The image explains the label, the profile does not.** The image accounts for 95% and
  90% of the label variance and the profile for 0.4% and 1.4%, beside 0.9% and 0.8% in the
  earlier corpora on 50 images.
- **Economic status stays the largest persona effect.** Low against high income moves the
  mean rating by −0.142 and −0.188 scale points, within image; with 1,000 images every
  interval narrows, and the gender contrast, at most 0.016 points, now excludes zero.
- **The two models differ in their label mix.** They give 31% and 14% extreme labels,
  against 36% for the people who rated the same images.

![Persona contrasts, per image](figures/per_image/fig_persona_contrasts.png)

## Results of the serving-setup check

On the 50 workshop images with the 24 profiles, Qwen3-VL-8B gives 72% extreme labels with
reasoning, through transformers, against 77% in the earlier corpus under Ollama, and 40% to
48% under every setting without reasoning, the reference setting among them at 42%
(`outputs/analysis/serving_setup/report.md`). Gemma-4-E4B reproduces its earlier corpus
under the reference setting (22%); 4-bit weights and the prompt without its example each
remove more than ten points, and a shuffled vocabulary adds three with the profiles (26%,
an interval that reaches zero) and ten with no persona (34% against 24%). All twelve runs
and the two reference settings are in.

![Label mix of every serving-setup arm](figures/serving_setup/fig_serving_setup.png)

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
