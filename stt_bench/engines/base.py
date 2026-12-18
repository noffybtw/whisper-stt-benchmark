from __future__ import annotations

from typing import Protocol


class Engine(Protocol):
    """One speech-to-text engine: `load` once, then `transcribe` one audio file at a time."""

    name: str

    def load(self) -> None: ...

    def transcribe(self, audio_path: str) -> str: ...
