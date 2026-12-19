# Persona Sensitivity Is Not Persona Fidelity: Evaluating Multimodal LLMs for Urban Perception

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-locked-DE5FE9?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.14-FFD21E?logo=huggingface&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?logo=langchain&logoColor=white)
![Data](https://img.shields.io/badge/data-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![tests](https://img.shields.io/badge/tests-208-4c1)
![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)

Persona prompts change what multimodal LLMs say about urban scenes, but a change is not
fidelity. This repository holds the experiments of the journal extension of *Stable
Behavior, Limited Variation: Persona Validity in LLM Agents for Urban Sentiment
Perception*, on the sentiment label of PerceptSent.

![The three experimental components of the study and their evaluation criteria](figures/overview/fig_overview.png)

1. **Behavioral variation.** 24 factorial personas under four open multimodal LLMs
   (Qwen3-VL-8B, Gemma-4-E4B, Gemma-4-31B, Qwen3.8-27B) on 1,000 images.
2. **Reasoning-associated bias.** One setting of the serving configuration changed at a
   time, for two models on the 50 images of the conference version.
3. **Persona fidelity.** A Brazilian and an American persona against PerceptSent's
   Brazilian (BR) and non-Brazilian (non-BR) annotators, on the 3,270 images both groups
   rated.

## Main results

- **The image explains the label, the persona does not.** The image explains 84–95% of
  the label variance and the persona at most 1.4%. Economic status gives the largest
  contrast in every model, and with one answer per image no persona brings a model
  closer to the human raters than no persona does.
- **The extremity bias goes with reasoning.** Qwen3-VL-8B gives Negative or Positive in
  72% of its answers when it reasons and in 40–48% when it does not, against 40% among
  the human raters of the same 50 images. Reasoning moves it by about 30 percentage
  points, its largest persona contrast by about 7.
- **Sensitivity is not fidelity.** BR and non-BR annotators differ by 0.025 points on
  the five-point scale. A Brazilian and an American persona move the label distribution
  of every model away from no persona by up to 22 percentage points, but alike: they differ by at most 2.3
  points on any label, and neither is closer to the group it names.

![Share of the label variance by source, with the measures of every run](figures/per_image/fig_variance_shares.png)

![Label distribution of each model under every setting of the reasoning diagnostic](figures/serving_setup/fig_serving_setup.png)

![Accuracy of the personas for each group, and the gap between them](figures/fidelity/fig_fidelity_sentiment.png)

Every number is in the reports under `outputs/analysis/`.

## Reproduce

```bash
uv sync --locked --all-groups
uv run pytest                                 # 208 tests, no model, no network
uv run hf auth login                          # a token that reads the private dataset
uv run python scripts/hub_inputs.py pull      # the 3,296 images, checked
bash run-all.sh                               # every run, on one GPU (about 185 GPU-hours)
uv run python scripts/hub_outputs.py pull     # or fetch the annotations of every run
uv run python scripts/analyze_human_groups.py
uv run python scripts/analyze_per_image.py
uv run python scripts/analyze_fidelity.py
uv run python scripts/analyze_serving_setup.py
```

The ratings, image lists and persona files are in `data/`; the images and the
annotations are in the private Hugging Face dataset
[`neemiasbsilva/mllm-perceptsent-persona-fidelity`](https://huggingface.co/datasets/neemiasbsilva/mllm-perceptsent-persona-fidelity).
The notebooks in `notebooks/` draw the plates into `figures/` and are kept in git
without outputs.

## Citation

```bibtex
TODO
```

## License

[CC BY 4.0](LICENSE). The images are PerceptSent's, and their reuse follows the terms of
PerceptSent.

## Acknowledgments

Supported by the SocialNet project (FAPESP 2023/00148-0), CNPq (314603/2023-9,
441444/2023-7, 409669/2024-5, 444724/2024-9), and INCT TILD-IAR (CNPq 408490/2024-1).
