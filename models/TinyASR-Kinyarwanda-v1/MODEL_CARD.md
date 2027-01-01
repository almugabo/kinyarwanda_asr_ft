---
license: apache-2.0
language:
- rw
base_model: TelegramMessenger/TinyASR
base_model_relation: finetune
datasets:
- almugabo/kinyarwanda_asr_clean_v1
pipeline_tag: automatic-speech-recognition
library_name: tinyasr
tags:
- tinyasr
- kinyarwanda
- speech-recognition
- punctuation
- on-device
- cpu
- int4
model-index:
- name: TinyASR-Kinyarwanda-v1
  results:
  - task:
      type: automatic-speech-recognition
      name: Speech recognition
    dataset:
      type: almugabo/kinyarwanda_asr_clean_v1
      name: Kinyarwanda ASR clean v1, Digital Umuganda test (balanced over domains)
      split: test
    metrics:
    - type: wer
      value: 8.12
      name: WER (normalized, %)
    - type: cer
      value: 2.21
      name: CER (normalized, %)
    - type: wer
      value: 15.09
      name: WER (with punctuation and casing, %)
  - task:
      type: automatic-speech-recognition
      name: Speech recognition
    dataset:
      type: almugabo/kinyarwanda_asr_clean_v1
      name: Kinyarwanda ASR clean v1, Common Voice test (2,000 clips)
      split: test
    metrics:
    - type: wer
      value: 24.83
      name: WER (normalized, %)
    - type: cer
      value: 9.74
      name: CER (normalized, %)
    - type: wer
      value: 29.95
      name: WER (with punctuation and casing, %)
---

# TinyASR-Kinyarwanda-v1

A small, fast speech recognition model for **Kinyarwanda** that writes **punctuated, capitalized text**
with word timestamps. It runs on a CPU: the model file is **37 MB**, it needs about **150–220 MB of RAM**,
and it transcribes about **30× faster than real time on one CPU core**. No GPU is needed.

It is Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (the Romanian–Albanian
`ro-sq` pack: a 66.5 M-parameter Zapformer encoder with a TDT transducer decoder, stored in INT4) fine-tuned
on 1,390 hours of Kinyarwanda speech from
[kinyarwanda_asr_clean_v1](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1).

Example (a children's story read over background music, 1.3 min, transcribed in 2.6 s on one core):

> Abana ngiye kubasomera inkuru yitwa telefone ya Manzi, iki gitabo cyatunganyijwe n'inzu y'ibitabo yitwa
> Cakitas Pabulisasi, [...] Manzi yahoraga yitegereza uko ababyeyi be bakoresha telefone, [...]

(The names of the publisher, the author and the illustrator are spelled phonetically.)

## Important: the language code is `sq`

The base model has two language slots, Romanian (`ro`) and Albanian (`sq`). Kinyarwanda was trained into the
**`sq` slot**, because its tokenizer splits Kinyarwanda words into the fewest pieces. **Always pass
`language="sq"`** (command line: `--language sq`). The output is Kinyarwanda, not Albanian.

Without a language, the runtime chooses between the two slots itself. That gave the same accuracy on
Digital Umuganda but was slower (16–20× instead of 27–31× real time on one core) and slightly less accurate
on Common Voice (28.2% vs 27.2% WER norm on 200 clips).

## Usage

The model runs with the [`tinyasr`](https://pypi.org/project/tinyasr/) Python package, an independent
binding to the TinyASR engine (wheels for Linux x86-64 and macOS arm64, Python 3.12+; tested with 0.2.0).
It reads MP3, WAV, FLAC, OGG, M4A and video files, finds the speech with the bundled Silero VAD, and handles
recordings of any length.

```bash
pip install --only-binary=:all: tinyasr
hf download almugabo/TinyASR-Kinyarwanda-v1 TinyASR-Kinyarwanda-v1.tzf.gz silero_vad.onnx.gz --local-dir TinyASR-Kinyarwanda-v1
```

### Python

```python
from tinyasr import Model

model = Model("TinyASR-Kinyarwanda-v1/TinyASR-Kinyarwanda-v1.tzf.gz",
              vad="TinyASR-Kinyarwanda-v1/silero_vad.onnx.gz", offline=True, threads=4)
result = model.transcribe("audio.mp3", language="sq")
print(result.text)
for word in result.words:
    print(f"{word.start:.2f} {word.end:.2f} {word.text}")
```

Reuse the `Model` object for more files; loading takes about 0.3 s.

### Command line

```bash
tinyasr transcribe audio.mp3 --model TinyASR-Kinyarwanda-v1/TinyASR-Kinyarwanda-v1.tzf.gz \
  --vad TinyASR-Kinyarwanda-v1/silero_vad.onnx.gz --offline --language sq --threads 4
```

Add `--json` for the word timestamps.

### Live streaming

`model.stream(language="sq")` (Python) and `tinyasr stream ... --language sq` (command line) take raw 16 kHz
mono 16-bit PCM as it arrives and return a live draft plus final words; see the
[package documentation](https://pypi.org/project/tinyasr/). On 50 clips per test set, streaming was as
accurate as whole-file transcription on Digital Umuganda (6.3% vs 6.4% WER norm) and about 2 points worse on
Common Voice (25.6% vs 23.4%).

### Other platforms

The `.tzf.gz` file is a standard TinyASR runtime model. The upstream engine
([github.com/dkaraush/tinyasr](https://github.com/dkaraush/tinyasr), Rust with a C API and WebAssembly)
also runs on Android, iOS and in the browser; load this file in place of a stock language pack and select
the `sq` language. Only the Python package was tested with this model.

## Results

All test clips are from speakers and recordings never used in training. Scored on CPU with the runtime
above (`language="sq"`, default decoding).

| Test set | Clips | WER norm | CER norm | WER raw | Punct. F1 |
|---|---|---|---|---|---|
| Digital Umuganda, balanced over 5 domains | 1,342 (7.3 h) | **8.1%** | 2.2% | 15.1% | 0.70 |
| Common Voice 28.0 test, random sample | 2,000 (3.2 h) | **24.8%** | 9.7% | 30.0% | 0.85 |

- **WER norm / CER norm**: word and character error rate after lower-casing and removing punctuation
  (are the words right).
- **WER raw**: the text as written; a wrong comma or capital counts as an error.
- **Punct. F1**: punctuation marks after words that were recognized correctly. The training data is itself
  inconsistent here: in the Digital Umuganda subset, the same kind of sentence is sometimes punctuated and
  sometimes not.
- **Common Voice sentences**: 1,068 of the 2,000 Common Voice test sentences also occur in the training text,
  read by other speakers (Common Voice reuses sentences; no test speaker is in training). On the 932 sentences
  not in the training text, WER norm is 25.6%.
- On Common Voice, 60 of the 2,000 clips lose more than 30% of their words, and 8 produce no text.

## Hardware and speed

Measured with the Python package on an AMD Ryzen 9 7900, pinned to 1, 2 or 4 cores, on 100 test clips per
set (2–30 s each). "× real time" is audio duration divided by processing time: 30× means one hour of audio
in 2 minutes.

| CPU cores | Digital Umuganda clips | Common Voice clips | Peak RAM |
|---|---|---|---|
| 1 | 27× real time | 32× | 150 MB |
| 2 | 42× | 48× | 195 MB |
| 4 | 60× | 68× | 220 MB |

Load time is 0.3 s. Disk: 37 MB for the model, 2 MB for the VAD. The engine has SIMD kernels for x86-64
(AVX2, AVX-512 VNNI) and ARM (NEON, dotprod, i8mm); slower or older CPUs will be slower than these numbers.

## Files

| File | |
|---|---|
| `TinyASR-Kinyarwanda-v1.tzf.gz` | the runtime model (INT4), what you need for transcription |
| `silero_vad.onnx.gz` | Silero VAD v6.3, the voice activity model the runtime needs (MIT, see `LICENSE-SILERO`) |
| `checkpoints/float32/` | the float32 weights (`model.safetensors`), `config.json`, `tokens.json` and the unchanged tokenizer, in the same layout as the base model's checkpoints, for further fine-tuning with the upstream [training scripts](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/train) |

The float32 checkpoint is the model before the final INT4-aware training. Exporting it directly to INT4,
without that step, gives a slightly less accurate model (7.7% vs 7.4% WER norm on 100 DU clips).

## Training

| | |
|---|---|
| Base model | `TelegramMessenger/TinyASR`, float32 checkpoint `ro-sq` (Zapformer v10 encoder, TDT transducer, 66.5 M parameters) |
| Data | `train` split of kinyarwanda_asr_clean_v1, clips of 1–30 s: 475,254 clips, 1,390 h (Digital Umuganda 948 h, Common Voice 442 h) |
| Tokenizer | unchanged (`sq` slot, 1,024 pieces): 4.4 pieces per Kinyarwanda word |
| Labels | `;` replaced by `,`; quotation marks and brackets removed (`"` is TinyASR's end-of-utterance token) |
| Schedule | 6,000 steps on a 116 h subset, then 54,000 steps on the full data (about 3 passes), batches of 300 s of audio; upstream recipe `zapformer_c6`, learning-rate scale 0.3 |
| Augmentation | speed 0.9× / 1.1× on half the clips, SpecAugment |
| Export | average of the last 4 checkpoints, 1,500 INT4-aware training steps, export to INT4 |
| Hardware | one RTX 4090 (24 GB), about 5½ h in total |

The dataset's `heldout` split (Common Voice speakers who also appear in its test or dev split) was not used.

## Limitations

- **Domain.** Most of the training audio is read or prompted speech: Digital Umuganda speakers describing
  images (health, education, government, financial services, agriculture) and Common Voice speakers reading
  sentences. On radio, phone calls, drama and fast conversation the error rate is clearly higher.
- **Names and loanwords** are often spelled phonetically, and word boundaries are sometimes wrong.
- **No quotation marks or brackets** in the output (they were removed from the training labels).
- **Short read sentences** (Common Voice) are the weak side: a few clips lose most of their words.
- Please do not use it in high-stakes settings (e.g. decisions about people) without a human checking it.

## Licence and credits

The model weights are released under the same licence as the base model's weights,
[Apache 2.0](https://huggingface.co/TelegramMessenger/TinyASR). The `tinyasr` Python package is a separate
project under GPL-3.0-or-later. Silero VAD is MIT-licensed (`LICENSE-SILERO`).

Base model: [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) by Telegram (TelegramMessenger,
[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)). Python package:
[tinyasr-python](https://github.com/yshalsager/tinyasr-python).

Training data: [kinyarwanda_asr_clean_v1](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1)
(CC BY 4.0), built from

- **Digital Umuganda** ASR Track B (CC BY 4.0), released for a
  [Kaggle competition](https://www.kaggle.com/competitions/kinyarwanda-automatic-speech-recognition-track-b),
  via [`badrex/kinyarwanda-speech-1000h`](https://huggingface.co/datasets/badrex/kinyarwanda-speech-1000h);
- **Mozilla Common Voice 28.0, Kinyarwanda** (CC0). Common Voice's condition of use applies to work with its
  data: do not try to identify the speakers.
