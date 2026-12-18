from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from stt_bench import cli, corpus, demo
from stt_bench.cli import main
from stt_bench.pick import read_sample_references
from tests.helpers import fake_spawn, flac_bytes, make_corpus, make_run
from tests.unit.test_runner import TimedHost

ROOT = Path(__file__).resolve().parents[2]


def test_help_lists_the_five_commands(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    for name in ("fetch", "pick", "run", "report", "demo"):
        assert name in out


def test_an_unknown_command_is_a_usage_error_with_exit_2():
    with pytest.raises(SystemExit) as stop:
        main(["transcribe"])
    assert stop.value.code == 2


def test_run_with_a_missing_corpus_is_one_error_line_and_exit_2(tmp_path, capsys):
    code = main(
        [
            "run",
            "--corpus",
            str(tmp_path / "nope"),
            "--models-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("stt_bench:") and "Traceback" not in err


def test_run_refuses_an_unknown_size(tmp_path, capsys):
    code = main(
        [
            "run",
            "--corpus",
            str(tmp_path),
            "--models-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--sizes",
            "tiny.en,huge",
        ]
    )
    assert code == 2 and "sizes must be" in capsys.readouterr().err


def test_python_dash_m_runs_the_report_of_a_fake_run(tmp_path):
    run, clips_file, refs_file = make_run(tmp_path)
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "stt_bench",
            "report",
            str(run),
            "--clips",
            str(clips_file),
            "--refs",
            str(refs_file),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert done.returncode == 0 and "| tiny.en |" in done.stdout


def sample_corpus(root: Path) -> Path:
    """A LibriSpeech-shaped tree that holds the ten sample ids of data/sample/references.txt
    (tiny FLAC headers of 3.0 s, the committed reference lines)."""
    refs = read_sample_references(ROOT / "data" / "sample" / "references.txt")
    base = root / "LibriSpeech" / "test-clean"
    for uid, text in refs.items():
        spk, chap, _n = uid.split("-")
        d = base / spk / chap
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{uid}.flac").write_bytes(flac_bytes(3.0, tail=uid.encode()))
        with (d / f"{spk}-{chap}.trans.txt").open("a") as fh:
            fh.write(f"{uid} {text}\n")
    return root


def test_the_demo_runs_over_the_ten_sample_clips_of_the_corpus_with_a_fake_spawn(tmp_path):
    root = sample_corpus(tmp_path / "corpus")
    clips = demo.sample_clips(corpus_dir=root)
    assert len(clips) == 10 and all(c.duration == 3.0 for c in clips)
    assert all(root in c.path.parents for c in clips)
    answers = {c.id: c.reference.lower() for c in clips}
    messages: list[str] = []
    model = tmp_path / "model"
    model.mkdir()
    table = demo.run_demo(
        tmp_path / "out",
        model_dir=model,
        spawn=fake_spawn(answers),
        say=messages.append,
        corpus_dir=root,
    )
    assert "| tiny.en | " in table and "0.00" in table
    assert (tmp_path / "out" / "table.md").read_text() == table
    assert not any("downloading" in m for m in messages)


def test_the_demo_downloads_only_when_no_model_dir_is_given(tmp_path):
    root = sample_corpus(tmp_path / "corpus")
    asked = []
    model = tmp_path / "m"
    model.mkdir()
    messages: list[str] = []
    demo.run_demo(
        tmp_path / "out",
        spawn=fake_spawn({}),
        download=lambda: asked.append(1) or model,
        say=messages.append,
        corpus_dir=root,
    )
    assert asked == [1] and any("Hugging Face" in m for m in messages)


@pytest.mark.parametrize(
    "corpus_arg", [[], ["--corpus", "nope-not-extracted"]], ids=["none", "missing"]
)
def test_the_demo_without_the_extracted_corpus_is_one_error_line_and_exit_2(
    tmp_path, capsys, corpus_arg
):
    args = ["demo", "--out", str(tmp_path / "out"), *corpus_arg]
    if corpus_arg:
        args[-1] = str(tmp_path / corpus_arg[-1])
    assert main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("stt_bench:") and err.count("\n") == 1 and "Traceback" not in err
    assert "fetch --dest DIR" in err and "demo --corpus DIR" in err
    assert not (tmp_path / "out").exists()


def test_a_flac_copy_in_data_sample_is_ignored_the_corpus_file_is_used(tmp_path):
    data = tmp_path / "data"
    (data / "sample").mkdir(parents=True)
    root = tmp_path / "corpus" / "LibriSpeech" / "test-clean" / "7" / "8"
    root.mkdir(parents=True)
    (root / "7-8-0001.flac").write_bytes(flac_bytes(3.0))
    (root / "7-8.trans.txt").write_text("7-8-0001 HELLO THERE\n")
    (data / "sample" / "references.txt").write_text("7-8-0001 HELLO THERE\n")
    (data / "sample" / "7-8-0001.flac").write_bytes(flac_bytes(2.0))  # a stray local copy
    (clip,) = demo.sample_clips(data, tmp_path / "corpus")
    assert clip.path == root / "7-8-0001.flac" and clip.duration == 3.0
    (data / "sample" / "references.txt").write_text("7-8-0002 HELLO THERE\n")
    with pytest.raises(demo.RunError, match="not in the corpus"):
        demo.sample_clips(data, tmp_path / "corpus")
    (data / "sample" / "references.txt").write_text("7-8-0001 HELLO HERE\n")
    with pytest.raises(demo.RunError, match="differs from the corpus"):
        demo.sample_clips(data, tmp_path / "corpus")


def test_the_demo_without_corpus_is_refused_even_when_the_working_directory_holds_one(
    tmp_path, monkeypatch, capsys
):
    here = sample_corpus(tmp_path / "here")
    assert len(demo.sample_clips(corpus_dir=here)) == 10  # the layout in the cwd is valid
    model = tmp_path / "model"
    model.mkdir()
    started: list[object] = []
    real = cli.run_demo

    def watched(*args, **kwargs):
        def spawn(job):
            started.append(job)
            return fake_spawn({})(job)

        return real(
            *args, spawn=spawn, download=lambda: started.append("download") or model, **kwargs
        )

    monkeypatch.setattr(cli, "run_demo", watched)
    monkeypatch.chdir(here)
    assert main(["demo", "--model-dir", str(model), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("stt_bench:") and err.count("\n") == 1 and "Traceback" not in err
    assert "fetch --dest DIR" in err and "demo --corpus DIR" in err
    assert started == [] and not (tmp_path / "out").exists()  # nothing was transcribed


def run_command(tmp_path: Path) -> list[str]:
    """`run` over two clips of a tiny fake corpus, one size, with the data lists written by hand."""
    root = tmp_path / "corpus"
    make_corpus(root, speakers=3, per_speaker=3)
    utts = corpus.load(root)
    ids = ["100-1-0000", "101-1-0001"]
    data = tmp_path / "data"
    data.mkdir()
    (data / "clips.txt").write_text("".join(f"{i}\n" for i in ids))
    (data / "references.jsonl").write_text(
        "".join(f'{{"id": "{i}", "reference": "{utts[i].text}"}}\n' for i in ids)
    )
    (data / "warmup.txt").write_text("102-1-0002\n")
    (tmp_path / "models" / "faster-whisper-tiny.en").mkdir(parents=True)
    return [
        "run",
        "--corpus",
        str(root),
        "--models-dir",
        str(tmp_path / "models"),
        "--out",
        str(tmp_path / "out"),
        "--data",
        str(data),
        "--sizes",
        "tiny.en",
    ]


def inject_host(monkeypatch, host):
    """The real run_all, with the fake host: a load by fake time, a clock only sleep moves."""
    real = cli.run_all
    monkeypatch.setattr(
        cli,
        "run_all",
        lambda *args, **kwargs: real(
            *args,
            spawn=host.spawn(5.0),
            loadavg=host.loadavg,
            cpu_count=lambda: 6,
            sleep=host.sleep,
            clock=host.clock,
            **kwargs,
        ),
    )


def test_run_wait_calm_builds_the_calm_rule_and_waits_on_the_fake_clock(tmp_path, monkeypatch):
    host = TimedHost([(0.0, 60.0)])  # busy for the first 60 fake seconds
    inject_host(monkeypatch, host)
    assert main([*run_command(tmp_path), "--wait-calm"]) == 0
    env = json.loads((tmp_path / "out" / "env.json").read_text())
    assert env["calm_rule"] == {
        "load_1m": 1.5,
        "load_5m": 2.0,
        "every_s": 30.0,
        "budget_per_size_s": 3600.0,
    }
    record = env["per_size"]["tiny.en"]
    assert (record["calm_reached"], record["waited_s"]) == (True, 60.0)
    assert record["load_before"]["loadavg"] == [0.5, 0.75, 1.0]  # read after the wait, once calm
    assert host.slept == [30.0, 30.0]


def test_run_without_wait_calm_waits_for_nothing_and_still_records_the_load(tmp_path, monkeypatch):
    host = TimedHost([(0.0, 60.0)])  # the same busy host
    inject_host(monkeypatch, host)
    assert main(run_command(tmp_path)) == 0
    env = json.loads((tmp_path / "out" / "env.json").read_text())
    assert env["calm_rule"] is None
    record = env["per_size"]["tiny.en"]
    assert "calm_reached" not in record and "waited_s" not in record
    assert record["load_before"]["loadavg"] == [5.0, 4.0, 3.0]  # started at once, busy host
    assert host.slept == []
