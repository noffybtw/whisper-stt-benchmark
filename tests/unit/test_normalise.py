from __future__ import annotations

import pytest

from stt_bench.normalise import count_digit_tokens, normalise, words


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello, World!", "hello world"),
        ("HE HOPED THERE WOULD BE STEW", "he hoped there would be stew"),
        ("don't  stop\tnow\n", "don't stop now"),
        ("it’s Tom‘s", "it's tom's"),
        ("'quoted' words", "quoted words"),
        ("the boys' hats", "the boys hats"),
        ("well-known high—level", "well known high level"),
        ('ends. starts? yes; no: ok (fine) "quote"', "ends starts yes no ok fine quote"),
        ("price $5 and 50% off", "price 5 and 50 off"),
        ("   ", ""),
    ],
)
def test_normalise_cases(raw, expected):
    assert normalise(raw) == expected


def test_normalise_is_idempotent():
    once = normalise("It's a well-known \"fact\", isn't it?")
    assert normalise(once) == once


def test_digits_are_not_spelled_out_and_are_counted():
    assert normalise("I have 42 apples") == "i have 42 apples"
    assert count_digit_tokens("I have 42 apples and 3rd pear") == 2
    assert count_digit_tokens("no digits here") == 0


def test_words_splits_on_single_spaces():
    assert words("A  b-c") == ["a", "b", "c"]
