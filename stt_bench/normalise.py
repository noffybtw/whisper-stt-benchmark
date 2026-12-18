"""Text normalisation applied to references and hypotheses before the word error rate.

Lowercase, one apostrophe form, punctuation and symbols removed except an apostrophe between two
word characters, hyphens and dashes to spaces, spaces collapsed. Digits are NOT spelled out: a
hypothesis that writes "42" against a reference that says "forty two" counts as errors, and
`count_digit_tokens` tells how often that could have happened.
"""

from __future__ import annotations

import re
import unicodedata

APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'"})
DASHES = "-‐‑‒–—―"
SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().translate(APOSTROPHES)
    out = []
    for i, ch in enumerate(text):
        if ch in DASHES:
            out.append(" ")
        elif ch == "'":
            inner = 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
            out.append("'" if inner else "")
        elif unicodedata.category(ch)[0] in "PS":
            continue
        else:
            out.append(ch)
    return SPACES.sub(" ", "".join(out)).strip()


def words(text: str) -> list[str]:
    return normalise(text).split()


def count_digit_tokens(text: str) -> int:
    """Number of normalised tokens that contain a digit."""
    return sum(1 for w in words(text) if any(ch.isdigit() for ch in w))
