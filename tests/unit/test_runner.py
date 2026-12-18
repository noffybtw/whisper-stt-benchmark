from __future__ import annotations

import json

import pytest

from stt_bench import runner
from stt_bench.engines.fake import FakeEngine
from stt_bench.worker import run_job
from tests.helpers import HYPS, IDS, REFS, StepClock, clips_for, fake_spawn, make_run


def test_the_worker_loads_warms_up_untimed_then_times_each_clip():
    engine = FakeEngine(HYPS)
    clock = StepClock(0.5)
    job = {
        "warmup": "/x/warm.flac",
        "clips": [{"id": i, "path": f"/x/{i}.flac"} for i in IDS],
    }
    out = run_job(job, engine, clock=clock, rss=lambda: 42.0)
    assert engine.loaded and engine.calls[0] == "warm"
    assert engine.calls[1:] == IDS
    assert out["load_s"] == 0.5
    assert [c["transcribe_s"] for c in out["clips"]] == [0.5] * len(
        IDS
    )  # warm-up costs no clock tick
    assert out["peak_rss_mib"] == 42.0
    assert clock.now == 0.5 * (2 + 2 * len(IDS))


def test_the_warmup_clip_is_never_one_of_the_measured_clips():
    out = fake_spawn()(
        {
            "engine": "fake",
            "warmup": "/x/99-1-0000.flac",
            "model_dir": "m",
            "clips": [{"id": i, "path": f"/x/{i}.flac"} for i in IDS],
        }
    )
    assert out["calls"][0] == "99-1-0000" and "99-1-0000" not in out["calls"][1:]


def test_run_all_writes_rows_perf_and_env_for_every_size(tmp_path):
    run, _clips, _refs = make_run(tmp_path)
    names = sorted(p.name for p in run.iterdir())
    assert names == [
        "base.en.jsonl",
        "env.json",
        "perf-base.en.json",
        "perf-tiny.en.json",
        "tiny.en.jsonl",
    ]
    rows = [json.loads(x) for x in (run / "tiny.en.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == IDS
    assert [r["reference"] for r in rows] == REFS
    assert set(rows[0]) == {"id", "reference", "hypothesis", "duration_s", "wer"}
    perf = json.loads((run / "perf-tiny.en.json").read_text())
    assert perf["engine"] == "faster-whisper" and perf["compute_type"] == "int8"
    assert perf["beam_size"] == 5 and perf["cpu_threads"] == 4 and perf["vad_filter"] is False
    assert perf["clips"] == len(IDS) and perf["warmup_clip"] == "99-1-0000"
    assert perf["peak_rss_mib"] == 100.0
    assert [c["id"] for c in perf["per_clip"]] == IDS
    env = json.loads((run / "env.json").read_text())
    assert env["date_utc"] == "2026-12-18" and "cpu_model" in env


def test_run_all_never_overwrites_a_measurement(tmp_path):
    run, _c, _r = make_run(tmp_path)
    with pytest.raises(runner.RunError, match="not empty"):
        runner.run_all(clips_for(), None, ["tiny.en"], tmp_path / "models", run, spawn=fake_spawn())


def test_run_all_refuses_a_missing_model_directory(tmp_path):
    (tmp_path / "models").mkdir()
    with pytest.raises(runner.RunError, match="no model directory"):
        runner.run_all(
            clips_for(),
            None,
            ["tiny.en"],
            tmp_path / "models",
            tmp_path / "run",
            spawn=fake_spawn(),
        )
    assert not (tmp_path / "run").exists()


def test_a_worker_that_answers_for_other_clips_is_refused():
    result = {
        "load_s": 0.1,
        "clips": [{"id": "x", "hypothesis": "a", "transcribe_s": 1.0}],
        "peak_rss_mib": 1.0,
    }
    with pytest.raises(runner.RunError):
        runner.build_outputs("tiny.en", clips_for()[:1], result, None, None)


def test_the_revision_file_is_read_as_eight_characters(tmp_path):
    (tmp_path / "REVISION").write_text("0d3d19a32d3338f10357c0889762bd8d64bbdeba\n")
    assert runner.read_revision(tmp_path) == "0d3d19a3"
    assert runner.read_revision(tmp_path / "none") is None


def test_the_real_subprocess_worker_runs_in_a_fresh_interpreter_and_reports_peak_rss(tmp_path):
    job = {
        "engine": "fake",
        "fake_answers": {"a": "alpha", "b": "beta"},
        "warmup": None,
        "clips": [{"id": "a", "path": "/x/a.flac"}, {"id": "b", "path": "/x/b.flac"}],
    }
    out = runner.spawn_subprocess(job)
    assert [c["hypothesis"] for c in out["clips"]] == ["alpha", "beta"]
    assert 10 < out["peak_rss_mib"] < 1000  # MiB of a whole interpreter: not KiB, not bytes
    assert out["load_s"] >= 0


def test_a_failing_worker_is_one_error_line_not_a_traceback():
    with pytest.raises(runner.RunError, match="worker failed"):
        runner.spawn_subprocess({"engine": "nonsense", "clips": []})


def test_the_worker_starts_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the package must be found through the PYTHONPATH the runner sets
    job = {
        "engine": "fake",
        "fake_answers": {"a": "alpha"},
        "warmup": None,
        "clips": [{"id": "a", "path": "/x/a.flac"}],
    }
    assert runner.spawn_subprocess(job)["clips"][0]["hypothesis"] == "alpha"


def test_env_json_holds_the_load_and_cpu_count_before_and_after_each_size(tmp_path):
    run, _clips, _refs = make_run(tmp_path)
    env = json.loads((run / "env.json").read_text())
    assert env["calm_rule"] is None
    assert list(env["per_size"]) == ["tiny.en", "base.en"]
    tiny, base = env["per_size"]["tiny.en"], env["per_size"]["base.en"]
    assert tiny["load_before"] == {"loadavg": [0.5, 0.75, 1.0], "cpu_count": 6}
    assert tiny["load_after"] == {"loadavg": [0.75, 1.0, 1.25], "cpu_count": 6}
    assert base["load_before"]["loadavg"] == [1.0, 1.25, 1.5]
    assert base["load_after"]["loadavg"] == [1.25, 1.5, 1.75]
    assert "calm_reached" not in tiny and "waited_s" not in tiny  # no calm rule: nothing to record


def test_the_load_snapshot_reads_getloadavg_and_cpu_count():
    snap = runner.load_snapshot(lambda: (1.234, 2.0, 3.456), lambda: 6)
    assert snap == {"loadavg": [1.23, 2.0, 3.46], "cpu_count": 6}
    real = runner.load_snapshot()
    assert len(real["loadavg"]) == 3 and real["cpu_count"] >= 1


class Host:
    """A load average that follows a script, a clock that only `sleep` moves."""

    def __init__(self, loads):
        self.loads, self.now, self.slept = list(loads), 0.0, []

    def loadavg(self):
        return self.loads.pop(0) if len(self.loads) > 1 else self.loads[0]

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def clock(self):
        return self.now


def test_wait_for_calm_checks_every_30_s_until_both_averages_are_under_the_limits():
    rule = runner.CalmRule()
    assert (rule.load_1m, rule.load_5m, rule.every_s, rule.budget_per_size_s) == (
        1.5,
        2.0,
        30.0,
        3600.0,
    )
    host = Host([(3.0, 3.0, 3.0), (1.4, 2.0, 2.0), (1.6, 1.9, 2.0), (1.49, 1.99, 5.0)])
    assert runner.wait_for_calm(rule, 3600.0, host.loadavg, host.sleep, host.clock) == (True, 90.0)
    assert host.slept == [30.0, 30.0, 30.0]  # 5-min 2.0 and 1-min 1.6 are not under the limits


def test_wait_for_calm_gives_up_at_the_deadline_and_says_so():
    rule = runner.CalmRule(every_s=30.0, budget_per_size_s=100.0)
    host = Host([(4.0, 4.0, 4.0)])
    assert runner.wait_for_calm(rule, 100.0, host.loadavg, host.sleep, host.clock) == (False, 100.0)
    assert host.slept == [30.0, 30.0, 30.0, 10.0]


class TimedHost:
    """A load average that depends on the fake time (busy inside the given [from, to) windows) and a
    clock that only `sleep` and a running size move: nothing here waits in real time."""

    def __init__(self, busy):
        self.busy, self.now, self.slept = busy, 0.0, []

    def loadavg(self):
        high = any(start <= self.now < end for start, end in self.busy)
        return (5.0, 4.0, 3.0) if high else (0.5, 0.75, 1.0)

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def clock(self):
        return self.now

    def spawn(self, seconds):
        """A fake worker; the size takes `seconds` of the fake time."""
        inner = fake_spawn()

        def run(job):
            self.now += seconds
            return inner(job)

        return run


def run_calm(tmp_path, host, sizes, budget_per_size_s, said=None):
    for size in sizes:
        (tmp_path / "models" / f"faster-whisper-{size}").mkdir(parents=True)
    runner.run_all(
        clips_for(),
        None,
        sizes,
        tmp_path / "models",
        tmp_path / "run",
        spawn=host.spawn(100.0),
        progress=said.append if said is not None else (lambda _m: None),
        calm=runner.CalmRule(budget_per_size_s=budget_per_size_s),
        loadavg=host.loadavg,
        cpu_count=lambda: 6,
        sleep=host.sleep,
        clock=host.clock,
    )
    return json.loads((tmp_path / "run" / "env.json").read_text())


def test_the_calm_budget_is_per_size_every_size_gets_the_whole_of_it(tmp_path):
    # busy 0-30 s (tiny.en waits, then calm), busy 130-320 s: base.en starts at 130 s and gives up
    # after its own 60 s; small.en starts at 290 s, still busy, and waits 30 s for its own budget
    host = TimedHost([(0.0, 30.0), (130.0, 320.0)])
    said: list[str] = []
    env = run_calm(tmp_path, host, ["tiny.en", "base.en", "small.en"], 60.0, said)
    assert env["calm_rule"] == {
        "load_1m": 1.5,
        "load_5m": 2.0,
        "every_s": 30.0,
        "budget_per_size_s": 60.0,
    }
    tiny, base, small = (env["per_size"][s] for s in ("tiny.en", "base.en", "small.en"))
    assert (tiny["calm_reached"], tiny["waited_s"]) == (True, 30.0)
    assert (base["calm_reached"], base["waited_s"]) == (
        False,
        60.0,
    )  # the whole budget, not the rest
    assert (small["calm_reached"], small["waited_s"]) == (
        True,
        30.0,
    )  # base.en's wait is not charged
    assert tiny["load_before"]["loadavg"] == [0.5, 0.75, 1.0]
    assert base["load_before"]["loadavg"] == [5.0, 4.0, 3.0]  # the load it started at is recorded
    assert host.slept == [30.0, 30.0, 30.0, 30.0]
    assert [m for m in said if "anyway" in m] == [
        "the host did not calm down within the budget; running base.en anyway"
    ]


def test_a_size_that_starts_calm_waits_for_nothing_and_a_busy_host_costs_each_size_one_budget(
    tmp_path,
):
    calm_host = TimedHost([])
    env = run_calm(tmp_path / "a", calm_host, ["tiny.en", "base.en"], 60.0)
    assert [env["per_size"][s]["waited_s"] for s in ("tiny.en", "base.en")] == [0.0, 0.0]
    assert calm_host.slept == []
    busy_host = TimedHost([(0.0, 10000.0)])
    env = run_calm(tmp_path / "b", busy_host, ["tiny.en", "base.en"], 60.0)
    for size in ("tiny.en", "base.en"):
        record = env["per_size"][size]
        assert (record["calm_reached"], record["waited_s"]) == (False, 60.0)
        assert record["load_before"]["loadavg"] == [5.0, 4.0, 3.0]
    assert busy_host.slept == [30.0, 30.0, 30.0, 30.0]


def test_load_before_is_read_before_the_size_starts_and_load_after_when_it_has_ended(tmp_path):
    events: list[str] = []
    reads = iter(range(1, 100))

    def loadavg():
        n = next(reads)  # a different value on every call
        events.append(f"load {n}")
        return (float(n), float(n) + 0.5, float(n) + 0.25)

    inner = fake_spawn()

    def spawn(job):
        events.append("size starts")
        out = inner(job)  # the engine fake answers every clip here
        events.append(f"size ran {len(out['calls'])} clips")
        return out

    for size in ("tiny.en", "base.en"):
        (tmp_path / "models" / f"faster-whisper-{size}").mkdir(parents=True)
    runner.run_all(
        clips_for(),
        None,
        ["tiny.en", "base.en"],
        tmp_path / "models",
        tmp_path / "run",
        spawn=spawn,
        loadavg=loadavg,
        cpu_count=lambda: 6,
    )
    ran = f"size ran {len(IDS)} clips"
    assert events == [
        "load 1",
        "size starts",
        ran,
        "load 2",
        "load 3",
        "size starts",
        ran,
        "load 4",
    ]
    per_size = json.loads((tmp_path / "run" / "env.json").read_text())["per_size"]
    assert per_size["tiny.en"]["load_before"]["loadavg"] == [1.0, 1.5, 1.25]
    assert per_size["tiny.en"]["load_after"]["loadavg"] == [2.0, 2.5, 2.25]
    assert per_size["base.en"]["load_before"]["loadavg"] == [3.0, 3.5, 3.25]
    assert per_size["base.en"]["load_after"]["loadavg"] == [4.0, 4.5, 4.25]
