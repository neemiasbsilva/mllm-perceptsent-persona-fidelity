from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

ANSWER_PREFIX = '{"sentiment": "'


class LabelScoringError(RuntimeError):
    pass
@dataclass(frozen=True)
class LabelPlan:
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

    needed = {seq[:j] for seq in sequences.values() for j in range(len(seq))}
    covered: set[tuple[int, ...]] = set()
    paths: list[tuple[int, ...]] = []
    for seq in sorted(set(sequences.values()), key=lambda s: (-len(s), s)):
        prefixes = {seq[:j] for j in range(len(seq))}
        if prefixes - covered:
            paths.append(seq[:-1])
            covered |= prefixes
    if covered != needed:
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
    values = np.asarray(list(probs.values()), dtype=np.float64)
    return float((values**2).sum())
