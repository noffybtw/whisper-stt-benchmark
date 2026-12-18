# Decisions

Longer notes behind the README decision table, and the places where this repo differs from the shared
portfolio conventions.

## Why WER from jiwer, and a second implementation in the tests
The corpus word error rate is total errors (substitutions + deletions + insertions) over total reference
words, not the mean of per-clip rates: a long clip carries more words and so more weight. `jiwer` 4.0.0
(`process_words` in `jiwer/process.py`) gives the alignment counts; `stt_bench/wer.py` wraps it and adds the
per-clip counts and the bootstrap. A thirty-line word-level Levenshtein lives in `tests/helpers.py` and the
property tests (hypothesis) check that the two agree on random sentences, that identical texts give zero and
that the rate is never negative. The reason for two: a metric library is the first thing to trust and the
first thing that can silently change in a new release; the small implementation cannot share its bug.

An empty hypothesis is not a special case: it aligns as all deletions and gives a rate of exactly one for that
clip. An empty reference has no defined rate and is refused.

## Normalisation
Lowercase, one apostrophe form, punctuation and symbols removed except an apostrophe between two characters,
dashes and hyphens to spaces, spaces collapsed. Digits are not spelled out: LibriSpeech references contain no
digits, so a numeral in a hypothesis is a choice of the model that the metric counts as an error. A number
normaliser would need its own rules (years, ordinals, "oh") and its own tests; instead the report counts the
hypothesis tokens that contain a digit, so the reader sees how far that choice can move the figure.

## Bootstrap interval
One thousand resamples of the clips (with replacement), seed fixed in `stt_bench/wer.py`, percentile interval:
indices 25 and 974 of the sorted values (0-based), that is the 26th smallest and the 26th largest value. The
draws depend only on the seed and the number of clips, so a run uses the same resample draws for every size:
the same fifty clips, drawn the same way. It describes the sampling of the fifty clips, not the
variation between runs: there is one run per size.

Because the draws are shared, the difference between two sizes can be paired: on each draw the pooled rate of
one size minus the pooled rate of the largest size of the run, on the same clips, and the interval from the
same two indices. `report` prints it as its third table (`stt_bench/report.py`, `paired`), and docs/RESULTS.md
has a row for each difference and bound. Overlapping per-size intervals do not mean that the paired
difference includes zero; the paired interval is the one to read for a ranking.

## Why int8 on CPU, beam size five, no voice-activity filter
The measurement has to run on a plain machine and in the same way for the reader. int8 is the usual CPU
setting of faster-whisper; float16 needs a GPU. Beam size five is the library's default; the voice-activity
filter is switched off so that every clip is decoded as a whole and no second model enters the score. The
thread count is fixed at four so that the figure does not depend on how many cores the host has. One warm-up
transcription (a clip that is not among the fifty) runs before the timing starts.

## Why these three sizes
`tiny.en`, `base.en` and `small.en` are the three smallest English-only models. They run on six cores in a
time that makes a fifty-clip run practical and still show a visible change in error rate and memory. Larger
models and the multilingual ones are outside the scope; the README says so.

## The load of the host, and waiting for a calm one
Speed on a shared host moves with the other load on it. So `run_all` records `os.getloadavg()` (one, five and fifteen minutes) and
`os.cpu_count()` right before and right after each size in `env.json` (`per_size.<size>.load_before`,
`load_after`), and `report` prints the one- and five-minute figures next to the speed columns. With
`run --wait-calm` it also waits before each size until the one-minute load average is below 1.5 and the
five-minute one below 2.0, checking every 30 seconds, with at most 60 minutes of waiting per size (every size gets
the whole budget; a budget shared by the whole run would be spent on the first size, and the later sizes would
then start at whatever load the run itself had left behind); if the host has not calmed down by then that size
runs anyway and `env.json` says so (`calm_reached: false`, the seconds waited and, in `load_before`, the load it
started at), and the README names the size. The limits are for a host with six cores and four decoding threads: they leave
the run most of the machine, not all of it. The load average counts runnable processes, including the run's
own, so the figure after a size is always higher than the figure before it.

## Why a fresh process per size
Peak resident memory (`ru_maxrss`) never goes down inside a process. A single process running three sizes would
report the largest one for all of them. `run` therefore starts `stt_bench.worker` once per size. The figure is
the peak of the whole process: interpreter, libraries, model and audio.

## The clip rule
The list has to be reproducible without trusting a random-number generator across Python versions, and it has
to be changeable when a clip must be dropped. So the rule is a hash order: speakers and utterances are sorted
by `sha256(seed | purpose | name)`, and the list is taken round robin over speakers (first utterance of every
speaker, then the second of every speaker that has one). With forty speakers in test-clean, fifty clips cover
every speaker, ten of them twice. Duration range two to twenty seconds for the measured clips. Three lists
come from three purposes so that they cannot overlap: the measured clips, ten short sample clips for the demo
(only their ids and reference lines are committed; the demo reads the audio from the corpus) and one warm-up
clip. `data/excluded.txt` lists ids that must not be used; an excluded id is replaced by the
next eligible id of the same sequence, and `pick --check` reads the file so the check still passes. The file
exists only if a clip had to be replaced (README says how many).

## Why `fetch` is strict
The archive is third-party data until its md5 matches the value published on openslr.org. The md5 is checked
before anything is written; the target must be a new or empty directory outside the repository; every archive
member passes tarfile's `data` filter before extraction starts, so a member that points outside the directory
fails the whole extraction before the first file exists. A copy that was downloaded by other means is accepted
with `--tarball` and goes through the same checks.

## The id check, and what it cannot see
`report` refuses a run when the rows are not exactly the fixed clips in the fixed order, when a row's reference
is not the committed reference of that id, when a stored per-clip rate does not match its texts, or when the
perf totals do not match the per-clip times. Shifting ids, references or rows by one clip is caught. A
hypothesis column that was shifted together with a recomputed rate looks like a valid run; only repeating the
transcription would show it, and the raw files are small enough to do that. As a tell for the gross case,
`report` also refuses a size whose corpus word error rate is above one hundred percent: on clean read speech
that many errors means the hypotheses do not belong to their clips. A shift between clips with similar texts stays below that and
is not caught.

## `av` pinned below version nineteen
faster-whisper 1.2.1 calls `av.open(..., metadata_errors="ignore")` in `faster_whisper/audio.py`. PyAV 19.0
removed that argument, so with PyAV 19.1.0 every decode fails with `TypeError: open() got an unexpected keyword
argument 'metadata_errors'` (seen in a smoke run on 2026-12-18). The main branch of faster-whisper guards the
call for versions below nineteen, but no release with that fix existed on 2026-12-18. `pyproject.toml` pins
`av>=16,<19`; with both wheels at hand the resolver takes 16.1.0, which passed the smoke run. A test checks the
pin text and that the installed `av` is inside it. When faster-whisper releases the fix the pin can go.

## Why the Groq adapter is not run
The key for that service exists on the author's gateway, but its plan and limits are unknown, and the plan of
this repository is local engines only. The adapter (`stt_bench/engines/groq.py`) follows the request shape on
the service's speech-to-text documentation page (read on 2026-12-18): multipart `file`, `model`, `language`,
`response_format`, answer `{"text": ...}`. Its tests use `httpx.MockTransport` only. It is not reachable from
the CLI, no key is read from the environment, and no table of this repository has a Groq row. If it is run
later, the run gets its own rows and its own date.

## Deviations from the shared conventions
- The package is flat (`stt_bench/` at the top, as in the other recent repos) and not under `src/`.
- No `providers/` and no budget file: no LLM is called. The live-call budget block says zero.
- The demo is not one offline command: it reads its ten clips from the corpus that `fetch` downloads (the
  repository holds no audio, because the portfolio's publishing gate accepts no audio files), and it downloads
  `tiny.en` from Hugging Face (use `--model-dir` for a local copy). CI never runs it; the tests use a fake
  engine and a tiny fake corpus.
- The raw results of the measurement are in `results/20261218-rerun/`; the rows of `docs/RESULTS.md` are
  written from those files by a script, and one test regenerates the table, the README block and the rows
  from the raw files.
