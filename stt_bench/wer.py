"""Word error rate: per clip, over the whole corpus, and a bootstrap interval over clips.

The corpus WER is total errors over total reference words, not the mean of per-clip rates, so a
long clip weighs more than a short one. Alignment and counts come from jiwer (process_words in
jiwer/process.py); the tests cross-check them with a 30-line Levenshtein of their own.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import jiwer

from stt_bench.normalise import normalise

BOOTSTRAP_SEED = 1218
BOOTSTRAP_RESAMPLES = 1000


class EmptyReferenceError(ValueError):
    """A reference with no words after normalisation: its error rate is undefined."""


@dataclass(frozen=True)
class Counts:
    hits: int
    substitutions: int
    deletions: int
    insertions: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_words(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def wer(self) -> float:
        return self.errors / self.ref_words


def _prepare(references: Sequence[str], hypotheses: Sequence[str]) -> tuple[list[str], list[str]]:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in length")
    refs = [normalise(r) for r in references]
    if not refs or any(not r for r in refs):
        raise EmptyReferenceError("a reference has no words after normalisation")
    return refs, [normalise(h) for h in hypotheses]


def counts(references: Sequence[str], hypotheses: Sequence[str]) -> Counts:
    """Pooled counts of (reference, hypothesis) pairs; an empty hypothesis is all deletions."""
    refs, hyps = _prepare(references, hypotheses)
    out = jiwer.process_words(refs, hyps)
    return Counts(out.hits, out.substitutions, out.deletions, out.insertions)


def clip_counts(reference: str, hypothesis: str) -> Counts:
    return counts([reference], [hypothesis])


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    return counts(references, hypotheses).wer


def pooled_wer(clips: Sequence[Counts]) -> float:
    return sum(c.errors for c in clips) / sum(c.ref_words for c in clips)


def _draws(n: int, resamples: int, seed: int):
    """The resample draws: clip indices with replacement. They depend only on n, resamples and
    seed, so every model size of a run (same fifty clips) gets the same draws."""
    rng = random.Random(seed)
    for _ in range(resamples):
        yield [rng.randrange(n) for _ in range(n)]


def _percentile_bounds(values: list[float], resamples: int) -> tuple[float, float]:
    """Indices int(0.025 * resamples) and int(0.975 * resamples) - 1 of the sorted values
    (0-based; 25 and 974 for one thousand resamples)."""
    values.sort()
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def bootstrap_interval(
    clips: Sequence[Counts],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95 % percentile interval of the pooled WER over clips resampled with replacement.

    Sorted resample values; lower bound = rank 2.5 %, upper bound = rank 97.5 % (indices
    int(0.025 * resamples) and int(0.975 * resamples) - 1 of the sorted list).
    """
    if not clips:
        raise ValueError("no clips")
    values = [pooled_wer([clips[i] for i in idx]) for idx in _draws(len(clips), resamples, seed)]
    return _percentile_bounds(values, resamples)


def paired_difference(
    a: Sequence[Counts],
    b: Sequence[Counts],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Pooled WER of `a` minus pooled WER of `b` on the same clips (same order), and its 95 %
    interval: each resample draws one set of clip indices and uses it for both sides, with the
    same draws as `bootstrap_interval`."""
    if not a or len(a) != len(b):
        raise ValueError("the paired difference needs the same clips on both sides")
    values = [
        pooled_wer([a[i] for i in idx]) - pooled_wer([b[i] for i in idx])
        for idx in _draws(len(a), resamples, seed)
    ]
    lo, hi = _percentile_bounds(values, resamples)
    return pooled_wer(a) - pooled_wer(b), lo, hi
