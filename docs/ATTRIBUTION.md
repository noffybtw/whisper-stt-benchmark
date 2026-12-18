# Attribution

## Audio and reference transcripts: LibriSpeech

- Corpus: LibriSpeech ASR corpus, subset `test-clean` (archive `test-clean.tar.gz`, md5 `32fa31d27d2e1cad72775fee3f4849a9`, published in `md5sum.txt` on openslr.org).
- Paper: V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "Librispeech: an ASR corpus based on public domain audio books", ICASSP 2015.
- Source: https://www.openslr.org/12
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Origin of the audio: the LibriVox project (https://librivox.org), recordings of public-domain audiobooks read by volunteers.
- What this repository holds from it: no audio. `data/sample/references.txt` holds the ids and reference lines of the ten demo clips (the demo reads their audio from the extracted corpus); `data/references.jsonl` holds the reference lines of the fifty measured clips; the raw transcripts under `results/` repeat those reference lines next to the model output. The full corpus is not in the repository: `python -m stt_bench fetch` downloads it into a directory outside the repository.
- Changes: none to the audio; the reference lines are unchanged apart from being stored as JSON lines.

## Models: Systran faster-whisper

The models are the CTranslate2 conversions published by Systran on Hugging Face, converted from the OpenAI Whisper models. Both the conversions and the original models are under the MIT licence. They are not stored in this repository; the measurement loads them from directories you prepare, and the demo downloads `tiny.en`.

| Model | Repository | Revision |
|---|---|---|
| tiny.en | https://huggingface.co/Systran/faster-whisper-tiny.en | 0d3d19a32d3338f10357c0889762bd8d64bbdeba |
| base.en | https://huggingface.co/Systran/faster-whisper-base.en | 3d3d5dee26484f91867d81cb899cfcf72b96be6c |
| small.en | https://huggingface.co/Systran/faster-whisper-small.en | d1d751a5f8271d482d14ca55d9e2deeebbae577f |

Original models: OpenAI Whisper, https://github.com/openai/whisper (MIT).
Engine: faster-whisper, https://github.com/SYSTRAN/faster-whisper (MIT).
