"""Probability of each sentiment label for one request.

A sampled annotation gives one label.  With direct inference the model can also
say how likely each of the five labels was, which replaces the fifty repeated
agents per profile of the workshop design and measures extremity directly.

How the probabilities are read
------------------------------
The answer is a JSON object whose first field is the sentiment, so every valid
answer starts with ``{"sentiment": "`` followed by a label.  For each label the
model's probability of producing that exact text is scored by teacher forcing:
the tokens are appended to the prompt and the probability of each token given
the ones before it is read from the logits.

Two details make this exact instead of a first-token shortcut:

* ``SlightlyPositive`` and ``SlightlyNegative`` share their first tokens, so a
  label's probability is the product over **all** its tokens.
* The tokens shared by every label (the answer prefix) cancel when the five
  probabilities are renormalised.  Their probability is kept apart as
  ``prefix_logprob``: how natural the canonical start is for this model.

``mass`` is the probability the five labels hold together once the answer has
started in the canonical form.  A value far below one means the model wants to
write something else there, and the label probabilities should not be trusted.

The scoring needs one forward pass per *path*.  A path is a label's token
sequence; one pass yields the next-token distribution after every prefix of it.
Paths are chosen so that every needed prefix is covered by as few passes as
possible: one for the tokenizers checked so far, because the three plain labels
are single tokens and the two ``Slightly`` labels share a path.

This module is pure logic.  The backend supplies two callables, so the scoring
is tested without a model (``tests/test_label_scoring.py``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

ANSWER_PREFIX = '{"sentiment": "'
"""How a valid answer starts.  Matches the example in the published prompt."""


class LabelScoringError(RuntimeError):
    """The labels cannot be scored with this tokenizer or these logits."""


@dataclass(frozen=True)
class LabelPlan:
    """What to feed the model, worked out once per tokenizer.

    Attributes:
        labels:     The labels, in the order they were given.
        sequences:  Label → token ids of ``ANSWER_PREFIX + label``.
        common:     The leading tokens shared by every sequence.
        paths:      Token sequences to append to the prompt, one forward pass
                    each.  Together they cover every prefix whose next-token
                    distribution is needed.
        token_ids:  Every token id that appears in a sequence, sorted.  The
                    backend returns log-probabilities for these columns only.
    """

    labels: tuple[str, ...]
    sequences: dict[str, tuple[int, ...]]
    common: tuple[int, ...]
    paths: tuple[tuple[int, ...], ...]
    token_ids: tuple[int, ...]

    @property
    def n_passes(self) -> int:
        return len(self.paths)


def _common_prefix(sequences: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    shortest = min(len(seq) for seq in sequences)
    length = 0
    while length < shortest and len({seq[length] for seq in sequences}) == 1:
        length += 1
    return sequences[0][:length]


def build_label_plan(
    encode: Callable[[str], Sequence[int]],
    labels: Sequence[str],
    answer_prefix: str = ANSWER_PREFIX,
) -> LabelPlan:
    """Tokenise the labels and choose the forward passes.

    Args:
        encode:        Text → token ids, without special tokens.
        labels:        The label strings exactly as the model must write them.
        answer_prefix: The text that precedes the label in a valid answer.

    Raises:
        LabelScoringError: If two labels tokenise identically, or if one label's
            tokens are a prefix of another's.  In the second case the shorter
            label's probability would silently include the longer one.
    """
    sequences = {
        label: tuple(int(t) for t in encode(answer_prefix + label)) for label in labels
    }
    if any(len(seq) == 0 for seq in sequences.values()):
        raise LabelScoringError("the tokenizer returned no tokens for a label")

    items = list(sequences.items())
    for i, (label_a, seq_a) in enumerate(items):
        for label_b, seq_b in items[i + 1:]:
            short, long_ = sorted((seq_a, seq_b), key=len)
            if long_[: len(short)] == short:
                raise LabelScoringError(
                    f"labels '{label_a}' and '{label_b}' are not separable: one "
                    "token sequence is a prefix of the other"
                )

    common = _common_prefix(list(sequences.values()))

    # A pass that feeds seq[:-1] yields the distribution after seq[:j] for every
    # j < len(seq).  Take the longest sequences first and keep each one that
    # covers a prefix no earlier pass has covered.
    needed = {seq[:j] for seq in sequences.values() for j in range(len(seq))}
    covered: set[tuple[int, ...]] = set()
    paths: list[tuple[int, ...]] = []
    for seq in sorted(set(sequences.values()), key=lambda s: (-len(s), s)):
        prefixes = {seq[:j] for j in range(len(seq))}
        if prefixes - covered:
            paths.append(seq[:-1])
            covered |= prefixes
    if covered != needed:  # pragma: no cover - the loop above covers by construction
        raise LabelScoringError("internal error: label prefixes left uncovered")

    token_ids = tuple(sorted({t for seq in sequences.values() for t in seq}))
    return LabelPlan(
        labels=tuple(labels),
        sequences=sequences,
        common=common,
        paths=tuple(paths),
        token_ids=token_ids,
    )


def score_labels(
    plan: LabelPlan,
    logprob_rows: Callable[[tuple[int, ...]], np.ndarray],
) -> dict:
    """Score every label of *plan*.

    Args:
        plan:         From :func:`build_label_plan`.
        logprob_rows: Given the tokens appended to the prompt, returns an array
                      of shape ``(len(appended) + 1, len(plan.token_ids))``.  Row
                      ``j`` holds the log-probabilities, for the columns in
                      ``plan.token_ids``, of the token that follows the prompt
                      plus ``appended[:j]``.  The log-probabilities must be
                      normalised over the whole vocabulary.  Passing rows
                      computed at a sampling temperature gives the label
                      distribution that sampling at that temperature draws from.

    Returns:
        ``probs``          label → probability, summing to one
        ``mass``           probability of the five labels before renormalising
        ``prefix_logprob`` log-probability of the shared answer prefix
        ``n_passes``       forward passes used
    """
    column = {token: index for index, token in enumerate(plan.token_ids)}
    table: dict[tuple[int, ...], np.ndarray] = {}
    for path in plan.paths:
        rows = np.asarray(logprob_rows(path), dtype=np.float64)
        expected = (len(path) + 1, len(plan.token_ids))
        if rows.shape != expected:
            raise LabelScoringError(
                f"expected log-probabilities of shape {expected}, got {rows.shape}"
            )
        for j in range(len(path) + 1):
            table.setdefault(path[:j], rows[j])

    def _logprob(sequence: tuple[int, ...], start: int, stop: int) -> float:
        return math.fsum(
            float(table[sequence[:j]][column[sequence[j]]]) for j in range(start, stop)
        )

    n_common = len(plan.common)
    any_sequence = next(iter(plan.sequences.values()))
    prefix_logprob = _logprob(any_sequence, 0, n_common)

    conditional = {
        label: _logprob(seq, n_common, len(seq)) for label, seq in plan.sequences.items()
    }
    weights = {label: math.exp(value) for label, value in conditional.items()}
    mass = math.fsum(weights.values())
    if not math.isfinite(mass) or mass <= 0.0:
        raise LabelScoringError("the labels received no probability mass")

    return {
        "probs": {label: weights[label] / mass for label in plan.labels},
        "mass": mass,
        "prefix_logprob": prefix_logprob,
        "n_passes": plan.n_passes,
    }


def repeat_agreement(probs: dict[str, float]) -> float:
    """Chance that two independent samples from *probs* give the same label.

    Applied to the probabilities at the run's sampling temperature
    (``label_probs_sampled`` in the records), this is what the repeated agents
    of the workshop design estimated by sampling fifty times: the share of
    agent pairs of one profile that agree on an image.

    The sampled-temperature probabilities have to come from the backend.  They
    cannot be derived from the temperature-one probabilities, because sampling
    sharpens every token step over the whole vocabulary, and the two
    ``Slightly`` labels take more than one step.
    """
    values = np.asarray(list(probs.values()), dtype=np.float64)
    return float((values**2).sum())
