"""A scripted engine for tests and CI: answers from a table keyed by the file stem (the clip id)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


class FakeEngine:
    name = "fake"

    def __init__(self, answers: Mapping[str, str], default: str = "") -> None:
        self.answers = dict(answers)
        self.default = default
        self.loaded = False
        self.calls: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, audio_path: str) -> str:
        stem = Path(audio_path).stem
        self.calls.append(stem)
        return self.answers.get(stem, self.default)
