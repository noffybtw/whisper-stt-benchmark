"""faster-whisper on CPU, int8, beam size five, English, no voice-activity filter.

Signature read from faster_whisper/transcribe.py 1.2.1 (WhisperModel.__init__ line 621,
WhisperModel.transcribe line 747): `transcribe` returns (lazy segment generator, info), so the
generator is consumed here, inside the caller's timer.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

COMPUTE_TYPE = "int8"
CPU_THREADS = 4
TRANSCRIBE_KWARGS: dict[str, Any] = {"language": "en", "beam_size": 5, "vad_filter": False}


def _default_factory(model_dir: str, **kwargs: Any) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_dir, **kwargs)


class FasterWhisperEngine:
    name = "faster-whisper"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        cpu_threads: int = CPU_THREADS,
        compute_type: str = COMPUTE_TYPE,
        model_factory: Callable[..., Any] = _default_factory,
    ) -> None:
        self.model_dir = str(model_dir)
        self.cpu_threads = cpu_threads
        self.compute_type = compute_type
        self._factory = model_factory
        self._model: Any = None

    def load(self) -> None:
        self._model = self._factory(
            self.model_dir,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
        )

    def transcribe(self, audio_path: str) -> str:
        if self._model is None:
            raise RuntimeError("load() has not been called")
        segments, _info = self._model.transcribe(str(audio_path), **TRANSCRIBE_KWARGS)
        return " ".join(seg.text.strip() for seg in segments).strip()
