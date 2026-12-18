"""Demo: tiny.en over the ten sample clips, read from the corpus that `fetch` extracted.

The repository holds no audio: data/sample/references.txt names the ten clips (id and reference
line), and the FLAC files come from the extracted LibriSpeech test-clean (`demo --corpus DIR`).
Without --model-dir the model is downloaded from Hugging Face on the reader's machine, at the
pinned revision (about 75 MB). The first sample clip is also the untimed warm-up.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from stt_bench import corpus, flac, perf
from stt_bench.pick import DATA, read_sample_references
from stt_bench.report import SizeResult, render
from stt_bench.runner import Clip, RunError, Spawn, run_size, spawn_subprocess, write_jsonl

SIZE = "tiny.en"
REPO = "Systran/faster-whisper-tiny.en"
REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]


def download_model() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))


NEED_CORPUS = (
    "the demo reads its clips from the extracted corpus: run "
    "`python -m stt_bench fetch --dest DIR` first, then `python -m stt_bench demo --corpus DIR`"
)


def sample_clips(data: Path = DATA, corpus_dir: Path | None = None) -> list[Clip]:
    """The ten sample clips of data/sample/references.txt, as files of the extracted corpus."""
    refs = read_sample_references(data / "sample" / "references.txt")
    if corpus_dir is None:
        raise RunError(NEED_CORPUS)
    try:
        utts = corpus.load(corpus_dir)
    except corpus.CorpusError as exc:
        raise RunError(f"{exc}; {NEED_CORPUS}") from exc
    clips = []
    for uid, text in refs.items():
        if uid not in utts:
            raise RunError(f"sample clip {uid} is not in the corpus under {corpus_dir}")
        if utts[uid].text != text:
            raise RunError(f"reference of sample clip {uid} differs from the corpus")
        clips.append(Clip(uid, utts[uid].path, text, flac.duration(utts[uid].path)))
    if not clips:
        raise RunError("no sample clips")
    return clips


def run_demo(
    out: Path,
    model_dir: Path | None = None,
    spawn: Spawn = spawn_subprocess,
    download: Callable[[], Path] = download_model,
    data: Path = DATA,
    say: Callable[[str], None] = print,
    corpus_dir: Path | None = None,
) -> str:
    out = Path(out)
    clips = sample_clips(data, corpus_dir)
    if model_dir is None:
        say(f"downloading {REPO} from Hugging Face (revision {REVISION[:8]}) ...")
        model_dir = download()
    say(f"transcribing {len(clips)} sample clips with {SIZE} ...")
    warmup = (clips[0].id, clips[0].path)
    rows, perf_obj = run_size(SIZE, clips, Path(model_dir), warmup, spawn)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{SIZE}.jsonl", rows)
    (out / f"perf-{SIZE}.json").write_text(json.dumps(perf_obj, indent=1) + "\n", encoding="utf-8")
    env = perf.environment()
    (out / "env.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
    table = render([SizeResult(SIZE, rows, perf_obj)], env)
    (out / "table.md").write_text(table, encoding="utf-8")
    return table
