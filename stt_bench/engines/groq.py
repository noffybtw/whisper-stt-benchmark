"""Groq speech-to-text adapter. NOT RUN: this module was never called against the live API.

Shape read from the Groq documentation page console.groq.com/docs/speech-to-text on 2026-12-18:
POST https://api.groq.com/openai/v1/audio/transcriptions, multipart form with `file`, `model`,
`language` and `response_format`, an `Authorization: Bearer` header, answer `{"text": "..."}`.
The tests use httpx.MockTransport only. The CLI does not offer this engine, no key is read from
the environment here, and no result table of this repository has a Groq row.
"""

from __future__ import annotations

from pathlib import Path

import httpx

URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class GroqError(RuntimeError):
    """The request failed or the answer does not have the documented shape."""


class GroqEngine:
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        client: httpx.Client | None = None,
        url: str = URL,
        timeout: float = 60.0,
    ) -> None:
        self._key = api_key
        self.model = model
        self.url = url
        self.timeout = timeout
        self._client = client

    def load(self) -> None:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)

    def transcribe(self, audio_path: str) -> str:
        self.load()
        assert self._client is not None
        path = Path(audio_path)
        files = {"file": (path.name, path.read_bytes(), "audio/flac")}
        data = {"model": self.model, "language": "en", "response_format": "json"}
        try:
            resp = self._client.post(
                self.url,
                files=files,
                data=data,
                headers={"Authorization": f"Bearer {self._key}"},
            )
        except httpx.HTTPError as exc:
            raise GroqError(f"request failed: {type(exc).__name__}") from exc
        if resp.status_code != 200:
            raise GroqError(f"HTTP status {resp.status_code}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise GroqError("answer is not JSON") from exc
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise GroqError('answer has no string field "text"')
        return text.strip()
