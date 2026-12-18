from __future__ import annotations

import importlib.metadata
import inspect
from pathlib import Path

import httpx
import pytest

from stt_bench.engines import faster_whisper as fw
from stt_bench.engines.fake import FakeEngine
from stt_bench.engines.groq import URL, GroqEngine, GroqError

ROOT = Path(__file__).resolve().parents[2]
BEARER = "fake-bearer-value"  # a placeholder, not a credential


class Seg:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self, path, **kwargs):
        self.path, self.kwargs, self.calls, self.consumed = path, kwargs, [], 0

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))

        def gen():
            for text in (" Hello ", "world. "):
                self.consumed += 1
                yield Seg(text)

        return gen(), object()


def test_faster_whisper_engine_loads_cpu_int8_with_four_threads():
    made = []

    def factory(path, **kwargs):
        made.append(FakeModel(path, **kwargs))
        return made[-1]

    engine = fw.FasterWhisperEngine("/models/x", model_factory=factory)
    engine.load()
    assert made[0].path == "/models/x"
    assert made[0].kwargs == {"device": "cpu", "compute_type": "int8", "cpu_threads": 4}


def test_faster_whisper_engine_transcribes_english_beam_five_no_vad_and_drains_the_generator():
    model = FakeModel("p")
    engine = fw.FasterWhisperEngine("p", model_factory=lambda *_a, **_k: model)
    engine.load()
    assert engine.transcribe("/a/b.flac") == "Hello world."
    assert model.consumed == 2  # the lazy generator was consumed inside transcribe
    assert model.calls == [("/a/b.flac", {"language": "en", "beam_size": 5, "vad_filter": False})]


def test_faster_whisper_engine_needs_load_first():
    with pytest.raises(RuntimeError):
        fw.FasterWhisperEngine("p", model_factory=FakeModel).transcribe("x.flac")


def test_the_arguments_exist_in_the_installed_faster_whisper_signature():
    from faster_whisper import WhisperModel

    transcribe = inspect.signature(WhisperModel.transcribe).parameters
    init = inspect.signature(WhisperModel.__init__).parameters
    assert set(fw.TRANSCRIBE_KWARGS) <= set(transcribe)
    assert {"device", "compute_type", "cpu_threads"} <= set(init)


def test_the_av_pin_is_in_pyproject_and_the_installed_av_is_inside_it():
    text = (ROOT / "pyproject.toml").read_text()
    assert '"av>=16,<19"' in text and "metadata_errors" in text
    major = int(importlib.metadata.version("av").split(".")[0])
    assert 16 <= major < 19
    print(
        "av",
        importlib.metadata.version("av"),
        "faster-whisper",
        importlib.metadata.version("faster-whisper"),
    )


def test_fake_engine_answers_by_file_stem_and_records_calls():
    engine = FakeEngine({"a": "alpha"}, default="?")
    engine.load()
    assert engine.loaded
    assert engine.transcribe("/x/a.flac") == "alpha"
    assert engine.transcribe("/x/b.flac") == "?"
    assert engine.calls == ["a", "b"]


def groq(handler, **kw):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqEngine(BEARER, "whisper-large-v3-turbo", client=client, **kw)


def test_groq_adapter_posts_the_documented_multipart_and_reads_text(tmp_path):
    audio = tmp_path / "clip.flac"
    audio.write_bytes(b"fLaC-bytes")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["type"] = request.headers["content-type"]
        seen["body"] = request.content
        # Mocked answer shape {"text": ...}: origin: official docs, not captured. Read on 2026-12-18
        # from https://console.groq.com/docs/speech-to-text (response_format=json); never called.
        return httpx.Response(200, json={"text": " hello there "})

    assert groq(handler).transcribe(str(audio)) == "hello there"
    assert seen["url"] == URL == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert seen["auth"] == f"Bearer {BEARER}"
    assert seen["type"].startswith("multipart/form-data")
    for name, value in (
        ("model", "whisper-large-v3-turbo"),
        ("language", "en"),
        ("response_format", "json"),
    ):
        assert f'name="{name}"\r\n\r\n{value}\r\n'.encode() in seen["body"]
    assert b'name="file"; filename="clip.flac"' in seen["body"]
    assert b"fLaC-bytes" in seen["body"]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401, json={"error": "bad key"}),
        httpx.Response(500, text="boom"),
        httpx.Response(429, json={"text": "an answer that must not be used"}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"words": []}),
        httpx.Response(200, json={"text": 5}),
        httpx.Response(200, json=["text"]),
    ],
    ids=["401", "500", "429-with-text", "not-json", "no-text", "text-not-string", "list"],
)
def test_groq_adapter_refuses_bad_answers_without_leaking_the_key(tmp_path, response):
    audio = tmp_path / "clip.flac"
    audio.write_bytes(b"x")
    with pytest.raises(GroqError) as err:
        groq(lambda _r: response).transcribe(str(audio))
    assert BEARER not in str(err.value)


def test_groq_adapter_turns_a_transport_error_into_groq_error(tmp_path):
    audio = tmp_path / "clip.flac"
    audio.write_bytes(b"x")

    def handler(_request):
        raise httpx.ConnectError("no route")

    with pytest.raises(GroqError, match="ConnectError"):
        groq(handler).transcribe(str(audio))


def test_groq_is_marked_not_run_and_is_not_reachable_from_the_cli():
    from stt_bench import cli, worker

    assert "NOT RUN" in (inspect.getdoc(GroqEngine) or "") + (
        inspect.getmodule(GroqEngine).__doc__ or ""
    )
    assert "groq" not in inspect.getsource(cli).lower()
    assert "groq" not in inspect.getsource(worker).lower()
