"""Label probabilities: the plan, the arithmetic and the backend glue.

No model weights are involved.  The backend test uses a small Markov "model"
whose next-token logits depend only on the last token, so the right answer can
be worked out by hand.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from annotator.nodes.hf_backend import HFVisionChat
from annotator.nodes.label_scoring import (
    ANSWER_PREFIX,
    LabelScoringError,
    build_label_plan,
    repeat_agreement,
    score_labels,
)
from annotator.state import SENTIMENT_LABELS

# A toy tokenizer shaped like the real ones: the prefix is two tokens, the plain
# labels are one token each, and the two "Slightly" labels share a first token.
PREFIX_TOKENS = [10, 11]
LABEL_TOKENS = {
    "Positive": [20],
    "SlightlyPositive": [30, 20],
    "Neutral": [21],
    "SlightlyNegative": [30, 22],
    "Negative": [22],
}


def toy_encode(text: str) -> list[int]:
    assert text.startswith(ANSWER_PREFIX)
    return PREFIX_TOKENS + LABEL_TOKENS[text[len(ANSWER_PREFIX):]]


def test_plan_needs_one_pass_when_slightly_labels_share_a_path():
    plan = build_label_plan(toy_encode, SENTIMENT_LABELS)
    assert plan.common == tuple(PREFIX_TOKENS)
    assert plan.n_passes == 1
    # The single path is a Slightly label without its last token.
    assert plan.paths == ((10, 11, 30),)
    assert plan.token_ids == (10, 11, 20, 21, 22, 30)


def test_plan_adds_a_pass_for_every_multi_token_branch():
    tokens = dict(LABEL_TOKENS, Negative=[40, 41], Neutral=[50, 51])

    def encode(text):
        return PREFIX_TOKENS + tokens[text[len(ANSWER_PREFIX):]]

    plan = build_label_plan(encode, SENTIMENT_LABELS)
    assert plan.n_passes == 3
    needed = {seq[:j] for seq in plan.sequences.values() for j in range(len(seq))}
    covered = {path[:j] for path in plan.paths for j in range(len(path) + 1)}
    assert needed <= covered


def test_plan_rejects_labels_that_cannot_be_told_apart():
    tokens = dict(LABEL_TOKENS, Negative=[30])  # a prefix of both Slightly labels

    def encode(text):
        return PREFIX_TOKENS + tokens[text[len(ANSWER_PREFIX):]]

    with pytest.raises(LabelScoringError):
        build_label_plan(encode, SENTIMENT_LABELS)


def _rows_from(table: dict[tuple[int, ...], dict[int, float]], plan):
    """Build a ``logprob_rows`` callable from next-token probabilities per prefix."""

    def rows(path):
        out = np.full((len(path) + 1, len(plan.token_ids)), -np.inf)
        for j in range(len(path) + 1):
            for column, token in enumerate(plan.token_ids):
                p = table.get(tuple(path[:j]), {}).get(token, 0.0)
                out[j, column] = math.log(p) if p > 0 else -np.inf
        return out

    return rows


def test_scores_multiply_over_all_tokens_and_renormalise():
    plan = build_label_plan(toy_encode, SENTIMENT_LABELS)
    table = {
        (): {10: 0.9},
        (10,): {11: 0.8},
        (10, 11): {20: 0.10, 21: 0.20, 22: 0.30, 30: 0.25},   # 0.15 goes elsewhere
        (10, 11, 30): {20: 0.6, 22: 0.4},
    }
    scores = score_labels(plan, _rows_from(table, plan))

    raw = {
        "Positive": 0.10, "Neutral": 0.20, "Negative": 0.30,
        "SlightlyPositive": 0.25 * 0.6, "SlightlyNegative": 0.25 * 0.4,
    }
    mass = sum(raw.values())
    assert scores["mass"] == pytest.approx(mass)
    assert mass == pytest.approx(0.85)
    for label, value in raw.items():
        assert scores["probs"][label] == pytest.approx(value / mass)
    assert sum(scores["probs"].values()) == pytest.approx(1.0)
    assert scores["prefix_logprob"] == pytest.approx(math.log(0.9 * 0.8))
    assert scores["n_passes"] == 1
    # The order of the labels is the order they were given in.
    assert list(scores["probs"]) == list(SENTIMENT_LABELS)


def test_first_token_shortcut_would_be_wrong():
    """The two Slightly labels share a first token; only full scoring splits them."""
    plan = build_label_plan(toy_encode, SENTIMENT_LABELS)
    table = {
        (): {10: 1.0}, (10,): {11: 1.0},
        (10, 11): {20: 0.1, 21: 0.1, 22: 0.1, 30: 0.7},
        (10, 11, 30): {20: 0.9, 22: 0.1},
    }
    probs = score_labels(plan, _rows_from(table, plan))["probs"]
    assert probs["SlightlyPositive"] == pytest.approx(0.63)
    assert probs["SlightlyNegative"] == pytest.approx(0.07)


def test_no_mass_on_any_label_is_an_error():
    plan = build_label_plan(toy_encode, SENTIMENT_LABELS)
    table = {(): {10: 1.0}, (10,): {11: 1.0}, (10, 11): {}, (10, 11, 30): {}}
    with pytest.raises(LabelScoringError):
        score_labels(plan, _rows_from(table, plan))


def test_repeat_agreement():
    assert repeat_agreement({"a": 1.0, "b": 0.0}) == pytest.approx(1.0)
    assert repeat_agreement({"a": 0.5, "b": 0.5}) == pytest.approx(0.5)


# ── Backend glue, with a Markov stand-in for the model ───────────────────────

VOCAB = 64


class MarkovModel:
    """Next-token logits depend only on the last token.  No weights."""

    def __init__(self, probabilities: dict[int, dict[int, float]], supports_keep=True,
                 top_k=None, top_p=None):
        self.table = torch.full((VOCAB, VOCAB), -30.0)
        for last, row in probabilities.items():
            rest = 1.0 - sum(row.values())
            others = [t for t in range(VOCAB) if t not in row]
            for token, p in row.items():
                self.table[last, token] = math.log(p)
            for token in others:
                self.table[last, token] = math.log(rest / len(others)) if rest > 0 else -30.0
        self.supports_keep = supports_keep
        self.generation_config = SimpleNamespace(top_k=top_k, top_p=top_p)
        self.calls: list[dict] = []

    def __call__(self, input_ids, attention_mask=None, **kwargs):
        if "logits_to_keep" in kwargs and not self.supports_keep:
            raise TypeError("forward() got an unexpected keyword argument 'logits_to_keep'")
        assert attention_mask.shape == input_ids.shape
        assert kwargs["mm_token_type_ids"].shape == input_ids.shape
        self.calls.append({"length": input_ids.shape[1], **{k: v for k, v in kwargs.items()
                                                           if k == "logits_to_keep"}})
        logits = self.table[input_ids[0]].unsqueeze(0)
        keep = kwargs.get("logits_to_keep")
        return SimpleNamespace(logits=logits[:, -keep:] if keep else logits)


PROBABILITIES = {
    7: {10: 0.9},                                  # last prompt token -> first prefix token
    10: {11: 0.8},
    11: {20: 0.10, 21: 0.20, 22: 0.30, 30: 0.25},
    30: {20: 0.6, 22: 0.4},
}


def _chat(temperature: float) -> HFVisionChat:
    chat = HFVisionChat("stub/model", temperature=temperature, label_probs=True)
    chat._label_plan = build_label_plan(toy_encode, SENTIMENT_LABELS)
    return chat


def _context() -> dict:
    ids = torch.tensor([[1, 2, 3, 7]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 0]]),
        "pixel_values": torch.zeros(1, 4, 8),
    }


@pytest.mark.parametrize("supports_keep", [True, False])
def test_backend_scores_match_the_markov_model(supports_keep):
    model = MarkovModel(PROBABILITIES, supports_keep=supports_keep)
    scores = _chat(temperature=1.0)._score_labels(model, _context())

    assert scores["mass"] == pytest.approx(0.85, rel=1e-4)
    assert scores["probs"]["Negative"] == pytest.approx(0.30 / 0.85, rel=1e-4)
    assert scores["probs"]["SlightlyPositive"] == pytest.approx(0.15 / 0.85, rel=1e-4)
    assert scores["prefix_logprob"] == pytest.approx(math.log(0.72), rel=1e-4)
    # One forward pass: the prompt (4 tokens) plus the single path (3 tokens).
    assert [call["length"] for call in model.calls] == [7]
    if supports_keep:
        assert model.calls[0]["logits_to_keep"] == 4
    # At temperature one with no top-k/top-p the sampler draws from the model.
    assert scores["sampled"]["probs"] == pytest.approx(scores["probs"], rel=1e-4)


def test_sampled_distribution_sharpens_each_step_separately():
    """At temperature T the sampler sharpens every token step over the vocabulary."""
    temperature = 0.5
    model = MarkovModel(PROBABILITIES)
    scores = _chat(temperature)._score_labels(model, _context())
    sampled = scores["sampled"]
    assert sampled["temperature"] == temperature

    def sharpen(row_of: int) -> torch.Tensor:
        return torch.softmax(model.table[row_of] / temperature, dim=-1)

    first, second = sharpen(11), sharpen(30)
    raw = {
        "Positive": float(first[20]), "Neutral": float(first[21]), "Negative": float(first[22]),
        "SlightlyPositive": float(first[30] * second[20]),
        "SlightlyNegative": float(first[30] * second[22]),
    }
    mass = sum(raw.values())
    assert sampled["mass"] == pytest.approx(mass, rel=1e-4)
    for label, value in raw.items():
        assert sampled["probs"][label] == pytest.approx(value / mass, rel=1e-4)
    # The model's own probabilities are untouched by the run temperature.
    assert scores["probs"]["Negative"] == pytest.approx(0.30 / 0.85, rel=1e-4)
    # No extra forward pass was needed for the second distribution.
    assert len(model.calls) == 1


def test_top_k_from_the_checkpoint_removes_unlikely_labels():
    model = MarkovModel(PROBABILITIES, top_k=2)   # keeps Negative and Slightly at step one
    sampled = _chat(temperature=1.0)._score_labels(model, _context())["sampled"]
    assert sampled["probs"]["Positive"] == 0.0
    assert sampled["probs"]["Neutral"] == 0.0
    assert sum(sampled["probs"].values()) == pytest.approx(1.0)


def test_greedy_runs_have_no_sampled_distribution():
    model = MarkovModel(PROBABILITIES)
    assert _chat(temperature=0.0)._score_labels(model, _context())["sampled"] is None
