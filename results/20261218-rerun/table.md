host: AMD EPYC Processor (with IBPB), 6 cores, 12 GB RAM; faster-whisper 1.2.1, ctranslate2 4.9.4, av 16.1.0, jiwer 4.0.0, numpy 2.5.5
engine: faster-whisper int8 on CPU, beam size 5, 4 threads, language en, no voice-activity filter; one run per model, 50 clips

| model | reference words | WER % | 95% interval % | substitutions | deletions | insertions | empty hypotheses | digit tokens in hypotheses | errors in clips with a digit token |
|---|---|---|---|---|---|---|---|---|---|
| tiny.en | 893 | 5.26 | 3.21 to 7.66 | 36 | 3 | 8 | 0 | 5 | 8 |
| base.en | 893 | 5.04 | 3.03 to 7.52 | 33 | 5 | 7 | 0 | 5 | 8 |
| small.en | 893 | 4.26 | 2.42 to 6.38 | 29 | 5 | 4 | 0 | 5 | 8 |

| model | load s | transcribe s | audio s | real-time factor, total | real-time factor, median | peak RSS MiB | host load 1 / 5 min, before | host load 1 / 5 min, after |
|---|---|---|---|---|---|---|---|---|
| tiny.en | 1.318 | 176.387 | 333.130 | 0.5295 | 0.5585 | 261.4 | 0.98 / 1.98 | 4.29 / 3.04 |
| base.en | 1.293 | 330.272 | 333.130 | 0.9914 | 0.8592 | 442.6 | 0.75 / 1.95 | 3.13 / 3.06 |
| small.en | 3.555 | 859.472 | 333.130 | 2.5800 | 2.8679 | 654.7 | 1.15 / 1.96 | 4.09 / 3.90 |

| pair, same clips | WER difference, points | 95% interval, points |
|---|---|---|
| tiny.en - small.en | 1.01 | 0.00 to 2.22 |
| base.en - small.en | 0.78 | -0.13 to 1.95 |
