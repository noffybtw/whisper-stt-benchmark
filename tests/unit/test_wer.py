from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stt_bench import normalise, wer
from tests.helpers import levenshtein, reference_wer

VOCAB = ["a", "b", "c", "d", "e", "f"]
sentences = st.lists(st.sampled_from(VOCAB), min_size=1, max_size=12).map(" ".join)
any_text = st.lists(st.sampled_from(VOCAB), max_size=14).map(" ".join)


def test_levenshtein_reference_known_values():
    assert levenshtein(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert levenshtein(["a", "b", "c"], []) == 3
    assert levenshtein([], ["a", "b"]) == 2
    assert levenshtein(["a", "b", "c", "d"], ["b", "c", "d", "e"]) == 2


@pytest.mark.parametrize(
    ("ref", "hyp", "sub", "dele", "ins"),
    [
        ("a b c d", "a b c d", 0, 0, 0),
        ("a b c d", "a x c d", 1, 0, 0),
        ("a b c d", "a c d", 0, 1, 0),
        ("a b c d", "a b x c d", 0, 0, 1),
        ("a b c d", "", 0, 4, 0),
        ("a b", "x y z", 2, 0, 1),
    ],
)
def test_counts_of_each_error_kind(ref, hyp, sub, dele, ins):
    c = wer.clip_counts(ref, hyp)
    assert (c.substitutions, c.deletions, c.insertions) == (sub, dele, ins)
    assert c.errors == sub + dele + ins
    assert c.ref_words == len(ref.split())


@settings(max_examples=200, deadline=None)
@given(text=sentences)
def test_identical_texts_give_zero(text):
    assert wer.clip_counts(text, text).wer == 0.0


@settings(max_examples=200, deadline=None)
@given(ref=sentences, hyp=any_text)
def test_wer_is_never_negative_and_equals_the_reference_implementation(ref, hyp):
    got = wer.clip_counts(ref, hyp).wer
    assert got >= 0.0
    assert got == pytest.approx(reference_wer(ref, hyp))


@settings(max_examples=100, deadline=None)
@given(pairs=st.lists(st.tuples(sentences, any_text), min_size=1, max_size=6))
def test_corpus_wer_is_total_errors_over_total_words(pairs):
    refs, hyps = [p[0] for p in pairs], [p[1] for p in pairs]
    errors = sum(levenshtein(normalise.words(r), normalise.words(h)) for r, h in pairs)
    total = sum(len(normalise.words(r)) for r in refs)
    assert wer.corpus_wer(refs, hyps) == pytest.approx(errors / total)


def test_corpus_wer_weights_long_clips_more_than_short_ones():
    refs = ["a b", "c d e f g h i j"]
    hyps = ["x y", "c d e f g h i j"]
    assert wer.corpus_wer(refs, hyps) == pytest.approx(2 / 10)
    mean_of_rates = (1.0 + 0.0) / 2
    assert wer.corpus_wer(refs, hyps) != pytest.approx(mean_of_rates)


def test_normalisation_is_applied_before_counting():
    assert wer.clip_counts("Don't stop, now!", "don't stop now").wer == 0.0


def test_an_empty_reference_is_refused():
    with pytest.raises(wer.EmptyReferenceError):
        wer.clip_counts("  ...  ", "anything")
    with pytest.raises(ValueError):
        wer.counts(["a"], ["a", "b"])


def test_pooled_wer_of_clip_counts_matches_corpus_wer():
    refs = ["a b c", "d e", "f g h i"]
    hyps = ["a x c", "d e e", ""]
    clips = [wer.clip_counts(r, h) for r, h in zip(refs, hyps, strict=True)]
    assert wer.pooled_wer(clips) == pytest.approx(wer.corpus_wer(refs, hyps))


CLIPS = [
    wer.Counts(hits=h, substitutions=s, deletions=d, insertions=i)
    for h, s, d, i in [
        (9, 1, 0, 0),
        (8, 1, 1, 0),
        (10, 0, 0, 0),
        (6, 2, 2, 1),
        (9, 0, 1, 1),
        (7, 3, 0, 0),
        (12, 0, 0, 0),
        (5, 1, 1, 1),
        (10, 0, 0, 2),
        (8, 2, 0, 0),
    ]
]


def test_bootstrap_interval_is_pinned_for_the_fixed_seed():
    assert (wer.BOOTSTRAP_SEED, wer.BOOTSTRAP_RESAMPLES) == (1218, 1000)
    lo, hi = wer.bootstrap_interval(CLIPS)
    assert (round(lo, 4), round(hi, 4)) == (0.1154, 0.3021)


def test_bootstrap_depends_on_the_seed_and_brackets_the_estimate():
    lo, hi = wer.bootstrap_interval(CLIPS)
    other = wer.bootstrap_interval(CLIPS, seed=wer.BOOTSTRAP_SEED + 1)
    assert other != (lo, hi)
    assert 0.0 <= lo <= wer.pooled_wer(CLIPS) <= hi


def test_bootstrap_of_identical_clips_is_a_point():
    same = [wer.Counts(9, 1, 0, 0)] * 5
    assert wer.bootstrap_interval(same) == (0.1, 0.1)


def test_bootstrap_of_nothing_is_refused():
    with pytest.raises(ValueError):
        wer.bootstrap_interval([])


def test_the_draws_depend_only_on_the_clip_count_so_every_size_gets_the_same_ones():
    a = list(wer._draws(50, 20, wer.BOOTSTRAP_SEED))
    b = list(wer._draws(50, 20, wer.BOOTSTRAP_SEED))
    assert a == b and all(len(idx) == 50 and max(idx) < 50 for idx in a)
    assert len({tuple(idx) for idx in a}) == 20  # with replacement, a fresh draw each time
    assert any(len(set(idx)) < 50 for idx in a)


def test_the_paired_difference_against_a_perfect_size_is_the_interval_of_the_other():
    perfect = [
        wer.Counts(hits=c.ref_words, substitutions=0, deletions=0, insertions=0) for c in CLIPS
    ]
    point, lo, hi = wer.paired_difference(CLIPS, perfect)
    assert point == wer.pooled_wer(CLIPS)
    assert (lo, hi) == wer.bootstrap_interval(CLIPS)  # same draws, same 0-based indices 25 and 974


PAIRED_PIN = (-0.1725, 0.1515)


def test_the_paired_difference_is_pinned_and_antisymmetric():
    other = CLIPS[1:] + CLIPS[:1]
    point, lo, hi = wer.paired_difference(CLIPS, other)
    assert point == 0.0  # same clips in another order: same pooled rate
    assert lo < 0.0 < hi
    assert (round(lo, 4), round(hi, 4)) == PAIRED_PIN
    back = wer.paired_difference(other, CLIPS)
    assert (back[1], back[2]) == (-hi, -lo)


def test_the_paired_difference_needs_the_same_clip_count():
    with pytest.raises(ValueError, match="same clips"):
        wer.paired_difference(CLIPS, CLIPS[:-1])
    with pytest.raises(ValueError, match="same clips"):
        wer.paired_difference([], [])
