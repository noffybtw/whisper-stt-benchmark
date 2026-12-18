# whisper-stt-benchmark - word error rate, speed and memory of faster-whisper sizes on fixed LibriSpeech clips, every run reproducible

## What it does
Someone who wants speech-to-text on a plain CPU needs to know what each model size costs: how many words it gets wrong, how long it takes, how much memory it needs. This repo transcribes a fixed list of public LibriSpeech test-clean utterances with `tiny.en`, `base.en` and `small.en` (faster-whisper, int8, CPU), normalises the text, and writes a table plus the raw transcripts. The clip list comes from a documented seeded rule that a command recomputes from the corpus, so anyone can re-run the whole thing and compare.

## Architecture
```mermaid
flowchart LR
  A[LibriSpeech test-clean: fetch with md5 check] --> P[pick: fixed clip ids by a seeded rule]
  P --> RUN[run: one fresh process per model size]
  RUN --> E1[faster-whisper: tiny.en / base.en / small.en, int8 CPU]
  RUN -.-> E2[Groq adapter: not run, mocked HTTP tests only]
  E1 --> NORM[text normaliser]
  NORM --> WER[WER per clip, corpus WER via jiwer, bootstrap interval]
  RUN --> PERF[load time, transcribe time, real-time factor, peak RSS]
  WER --> REP[report: id check first, then the table]
  PERF --> REP
  REP --> OUT[results table + raw transcripts]
```
`fetch` verifies the published md5 of the archive before it extracts anything, and only into a new empty directory. `pick` produces `data/clips.txt` (fifty ids), the ids and reference lines of ten demo clips and one warm-up clip; `pick --check` recomputes them from the corpus. The repository holds no audio: the demo and the measurement read the FLAC files from the corpus that `fetch` extracted. `run` starts one worker process per model size, so the peak memory of one size does not carry over to the next; the worker loads the model, transcribes one warm-up clip that is not timed, then times every clip. `report` refuses a run whose ids or references do not match the fixed list. No LLM and no network is used by the measurement; the Groq adapter exists as code with tests on mocked HTTP and was never called (adapter, not run).

## Key decisions
| Decision | Options considered | Why this one | Trade-off |
|---|---|---|---|
| WER from jiwer, cross-checked by a thirty-line Levenshtein of my own in the tests | write only my own; trust jiwer alone | jiwer is the usual reference; the test replays hundreds of random pairs against the small implementation, so a change in either shows | two implementations to keep in step |
| int8 on CPU, beam size five, no voice-activity filter | float16 (needs a GPU), greedy decoding, the filter on | runs on any laptop and a CI-class host; the filter would drop clip edges and mix a second model into the score | numbers describe this setting only |
| Three sizes: tiny.en, base.en, small.en | also medium and large | they are the three smallest English-only sizes and show the accuracy-cost curve on a plain CPU | larger models are not covered |
| Fifty clips picked by a seeded hash rule, spread over all forty speakers | the first fifty; random with a seed | no random-number generator to change between Python versions; one command recomputes the list | fifty clips is a small sample, the interval shows how small |
| Fresh process per size, peak RSS from the OS | one process for all sizes | peak RSS never decreases inside a process, so only a fresh one gives a per-size figure | model load is paid again for every size |
| Digits are not spelled out | add a number normaliser | LibriSpeech references have no digits, so a digit in a hypothesis is the model's choice; the report counts such tokens | those tokens count as errors |
| Groq adapter shipped but not run | run it with the key from the gateway | the tier of that key is unknown; no row without a run | the adapter shape comes from the docs page only |
| No audio in the repository; the demo reads its ten clips from the extracted corpus | ten FLAC copies in `data/sample/` | the portfolio's publishing gate accepts no audio files, and `fetch` already verifies the corpus by its md5 | the demo needs the corpus download first |
| `av` pinned below version nineteen | latest `av` | faster-whisper 1.2.1 passes an argument that PyAV nineteen removed, so every decode fails | the pin must be lifted when faster-whisper releases the fix |

Longer notes: [docs/DECISIONS.md](docs/DECISIONS.md). Data and model licences: [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md).

## Results
The local measurement is not in this commit: the raw files, the table and the numbers come with the results commit and are listed in docs/RESULTS.md.

## How quality is checked
- Tests: normaliser cases, WER against a Levenshtein of my own (property tests with hypothesis: identical texts give zero, the rate is never negative, it equals the reference implementation, the corpus rate is total errors over total words), a pinned bootstrap interval for the fixed seed, fetch with a tiny fake archive (wrong md5, non-empty target, a member that escapes the directory), the clip rule, FLAC headers, the faster-whisper engine against a fake model and against the installed signature, the Groq adapter on `httpx.MockTransport`, the real subprocess worker with a fake engine, the report on a fake run, and the CLI exit codes. Also the load record and the calm-host wait of the runner, the paired difference on shared bootstrap draws, and the refusal of a size whose corpus rate is above one hundred percent. Run with `pytest -q`; the count and the date are in docs/RESULTS.md (added with the results commit).
- Bad samples (tests/bad_samples/README.md): one substituted word in a ten-word reference gives exactly one tenth; an empty hypothesis gives a rate of exactly one for that clip and the clip stays in the corpus total; references, ids or rows shifted by one clip are refused by the id check and `report` exits with code two instead of averaging them. Their pass count is in docs/RESULTS.md (added with the results commit).
- Eval: the local measurement above, fifty clips, three sizes, one run each.
- Cost and latency: no paid call anywhere; speed and memory are measured, see Results.
- CI: GitHub Actions, one offline job (ruff, format check, pytest, check_results); engines are faked, no model is downloaded, sockets are blocked by pytest-socket.

## Failure modes and limits
- English read speech only: LibriSpeech is audiobook reading by volunteers. The numbers say nothing about conversation, noise, accents under bad microphones, or any language other than English.
- The audio is clean. A model that does well here can still do badly on a phone call.
- One run per size on one shared host, so the speed and memory columns are one observation each, with no spread between runs. `run --wait-calm` waits before each size for a calm host, for at most sixty minutes per size and not per run (limits in docs/DECISIONS.md), and env.json records the load average and the CPU count before and after each size; the load of the measurement is in docs/RESULTS.md (added with the results commit). A size that still starts above the limits after its waiting time is recorded as such (`calm_reached` false in env.json, with the load) and named here. The word error interval comes from resampling the clips of that single run, not from repeating the run.
- Fifty clips is a small sample; the interval is wide and differences smaller than it should not be read as a ranking.
- Digits are not normalised: a model that writes a numeral where the reference spells the word is counted wrong. The table counts the digit tokens in the hypotheses and the errors in the clips that hold one; the cost in the measurement is in docs/RESULTS.md (added with the results commit).
- CPU of this host class, int8, beam size five, four threads: other hardware or settings give other speed and memory figures. The real-time factor is transcription time over audio duration (below one = faster than real time) and includes decoding the FLAC file.
- Peak RSS is the peak of a whole fresh Python process (interpreter, libraries, model, audio), not of the model alone.
- The Groq adapter is mocked only, never run against the live API: its request shape was read from the Groq documentation page on 2026-12-18 and nothing was sent. There is no Groq row anywhere.
- `faster-whisper` 1.2.1 needs `av` below version nineteen (see decisions); with a newer `av` the decode fails. Only `av` 16.1.0 ran inside the pin (`av>=16,<19`); versions seventeen and eighteen are allowed by it but were not tried.
- The id check cannot see a hypothesis column that was shifted by one clip together with a recomputed per-clip rate: such a file looks like a valid run (docs/DECISIONS.md). `report` also refuses a size whose corpus rate is above one hundred percent, which catches a gross shift, not every shift.
- The demo downloads `tiny.en` from Hugging Face on your machine; that download was not run in this build (no network there): the tests use an injected downloader, and the demo itself ran once with a local model directory and the extracted corpus. The measurement uses model directories prepared before.
- Tests and the measurement ran on Linux with Python 3.12 only.

## Run it
From a fresh clone. The repository holds no audio, so the corpus comes first: `fetch` downloads LibriSpeech test-clean from openslr.org (about three hundred and forty-six megabytes) and checks its md5 before it extracts anything into a new directory. The demo then transcribes ten of its clips (ids and reference lines in data/sample/references.txt) with `tiny.en`; it downloads the model (about seventy-five megabytes) from Hugging Face on your machine. Both steps need the network once:
```bash
pip install -e .
python -m stt_bench fetch --dest ../librispeech   # the corpus download is about 346 MB
python -m stt_bench demo --corpus ../librispeech
```
Without `--corpus`, or with a directory that holds no extracted corpus, `demo` stops with one error line and exit code two. `--model-dir DIR` uses a model directory you already have and needs no download; `fetch --tarball FILE` uses a local copy of the archive and checks the md5 the same way.
The full measurement needs the corpus and the three model directories (`faster-whisper-tiny.en`, `faster-whisper-base.en`, `faster-whisper-small.en` from the Systran repositories, revisions in docs/ATTRIBUTION.md) in one folder:
```bash
python -m stt_bench pick --check --corpus ../librispeech
python -m stt_bench run --corpus ../librispeech --models-dir ../models --out results/my-run --wait-calm
python -m stt_bench report results/my-run
```
`--wait-calm` makes `run` wait before each size until the host load is low, for at most sixty minutes per size (limits in docs/DECISIONS.md); with or without it, env.json records the load before and after each size. Exit codes: zero when done, one when `pick --check` finds a difference, two for bad input, a refusal or a failed run (one line on stderr, no traceback).

## Stack
- faster-whisper - the speech-to-text engine (CTranslate2 models, int8 on CPU)
- av - PyAV, decodes the FLAC files for faster-whisper (pinned below version nineteen)
- jiwer - word error rate and error counts
- httpx - the Groq adapter's HTTP client (mocked only)
- huggingface-hub - the demo's model download at a pinned revision
- hashlib, tarfile, resource, statistics, random - Python standard library: the pick rule, the archive, peak RSS, the median, the bootstrap
- pytest, pytest-socket, hypothesis, ruff - dev only (tests offline by force, the property tests, lint and format)

## How this was built
Designed and reviewed by Yaroslav Kostyk; code written with Claude Code agents under review (see commit trailers).

## License
MIT
