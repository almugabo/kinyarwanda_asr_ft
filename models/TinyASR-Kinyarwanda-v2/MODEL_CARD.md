---
license: apache-2.0
language:
- rw
base_model: almugabo/TinyASR-Kinyarwanda-v1
base_model_relation: finetune
datasets:
- almugabo/kinyarwanda_asr_clean_v1
- almugabo/kinyarwanda-cpt-v1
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
- zapformer
- tdt
model-index:
- name: TinyASR-Kinyarwanda-v2
  results:
  - task:
      type: automatic-speech-recognition
      name: Speech recognition
    dataset:
      type: almugabo/kinyarwanda_asr_clean_v1
      name: Kinyarwanda ASR clean v1, Digital Umuganda test (balanced over domains, 1,342 clips)
      split: test
    metrics:
    - type: wer
      value: 7.76
      name: WER (normalized, %)
    - type: cer
      value: 2.10
      name: CER (normalized, %)
    - type: wer
      value: 14.71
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
      value: 22.84
      name: WER (normalized, %)
    - type: cer
      value: 8.91
      name: CER (normalized, %)
    - type: wer
      value: 27.82
      name: WER (with punctuation and casing, %)
---

# TinyASR-Kinyarwanda-v2

A small, fast, CPU-only speech recognition model for **Kinyarwanda** that outputs **punctuated, capitalized text** with word timestamps. The INT4 runtime file is **35.8 MB** (`34.1 MiB`), uses **`144–217 MB` of peak RAM**, loads in **`~0.3 s`**, and transcribes **`20–55×` faster than real time on CPU**. No GPU required.

**What's new in `v2`?**
1. **A native Kinyarwanda vocabulary (no more borrowed Albanian pieces).**
   In `v1`, Kinyarwanda words were broken into pieces using an Albanian tokenizer — averaging **4.38 pieces per word**. In `v2`, we trained a **1,024-piece Kinyarwanda tokenizer** directly on [`almugabo/kinyarwanda-cpt-v1`](https://huggingface.co/datasets/almugabo/kinyarwanda-cpt-v1) plus our training transcripts.
   * Words now take **40–46% fewer pieces** (`4.38 → 2.36` on Digital Umuganda, `4.33 → 2.54` on Common Voice).
   * Because the model's decoder only looks back **6 tokens**, it now sees roughly **twice as much word context** (`~2.4 words` instead of `~1.4 words`) when predicting what comes next.
2. **A clean, single-language `rw` model (`1.0 MB` smaller & simpler to use).**
   `v1` inherited a 2,080-token table with an unused Romanian slot (`ro`) alongside Albanian (`sq`). `v2` drops the unused Romanian tokens (`2,080 → 1,056` tokens, removing ~1M dead parameters). Just pass **`language="rw"`** — or omit the language flag completely, since Kinyarwanda is the only language in the file!
3. **Built directly on `v1`'s trained "ears" (warm-start, then 3 passes + 4-bit tuning).**
   Instead of starting from scratch with random weights, we kept `v1`'s Kinyarwanda-trained audio encoder intact (`~95%` of the runtime model). For each new Kinyarwanda token (like `▁Rwanda`), we gave it a smart starting point by averaging the vectors `v1` had already learned for its smaller pieces (`▁R`, `w`, `and`, `a`). We then fine-tuned the whole model across all 1,390 hours of audio **3 times (`54,000` steps)**, followed by **1,500 short compression-aware steps** so it stays accurate when packed down to 4-bit integers (`INT4`).

---

## Results (`v1` vs. `v2` vs. Reference GPU LLM)

Evaluated on CPU with the real Rust `tinyasr` runtime (Silero VAD v6.3 + beam search), on the exact same test clips and `metrics.py` as `v1`:
- **DU** = `du_test_balanced` (1,342 clips, Digital Umuganda)
- **CV** = `cv_test` (2,000 clips, Mozilla Common Voice)
- **CV Unseen** = the 932 CV test sentences that do *not* appear in the training text (no test speaker is in training)

| Model | Size | Vocab | DU WER norm | DU raw | DU CER | DU Punct F1 | CV WER norm | CV raw | CV CER | CV Punct F1 | CV Unseen (932) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` 3-pass (`sq`, 54k+QAT) | 36.8 MB | 2,080 | 0.0812 | 0.1509 | 0.0221 | **0.699** | 0.2483 | 0.2995 | 0.0974 | 0.852 | 0.2556 |
| **`v2` 3-pass (`rw`, 54k+QAT)** | **35.8 MB** | **1,056** | **0.0776** | **0.1471** | **0.0210** | 0.694 | **0.2284** | **0.2782** | **0.0891** | **0.864** | **0.2380** |
| *(Ref) Gemma 4 E2B (GPU)* | ~GBs | — | *0.086* | *0.158* | *0.024* | — | *0.205* | *0.249* | — | — | *0.225* |

**How to read these metrics:**
- **WER norm** (*Word Error Rate*, **lower is better**): the share of words that are wrong (substitutions + deletions + insertions, divided by reference word count), ignoring punctuation and capitalization.
- **WER raw** (**lower is better**): same as WER norm, but punctuation and capitalization must also match the reference.
- **CER** (*Character Error Rate*, **lower is better**): the share of characters that are wrong, ignoring punctuation and capitalization — helpful for Kinyarwanda, where a single-letter prefix/suffix mistake makes an entire long word count as wrong in WER.
- **Punct F1** (*Punctuation F1 score*, **higher is better**): balances precision and recall on punctuation marks placed after correctly recognized words (`1.0` = exact match).
- **CV Unseen (932)** (**lower is better**): WER norm on the 932 Common Voice test sentences that do *not* appear in the training text.

### Key Gains vs. `v1` 3-pass (Exact Same 54k Steps & Same Training Audio)
- **Digital Umuganda WER norm:** `0.0812 →` **`0.0776`** (`−0.36` pts; **`0.84` pts ahead of Gemma 4 E2B**)
- **Common Voice WER norm:** `0.2483 →` **`0.2284`** (**`−1.99` pts / `−8.0%` relative error**)
- **Common Voice raw WER:** `0.2995 →` **`0.2782`** (**`−2.13` pts**)
- **Common Voice CER:** `0.0974 →` **`0.0891`** (`−0.83` pts)
- **Common Voice unseen (932):** `0.2556 →` **`0.2380`** (`−1.76` pts; now **1.30 pts** from Gemma 4 E2B)
- **Common Voice Punctuation F1:** `0.852 →` **`0.864`** (`+1.2` pts)

### Sample Side-by-Side Predictions (`v1` 3-pass vs. `v2` 3-pass)
- **CV (`cv_20337719`):** `REF`: *"Gatarayiha yavuze ko iyo ubwiza bwiyongereye, igiciro ku isoko mpuzamahanga nacyo kirazamuka."*
  - `v1`: *"**Gatarayi** yavuze ko **iy'ubwiza** bwiyongereye igiciro ku isoko mpuzamahanga **naco** kirazamuka."*
  - `v2`: *"**Gatarayiha** yavuze ko **iyo ubwiza** bwiyongereye igiciro ku isoko mpuzamahanga **nacyo** kirazamuka."*
- **CV (`cv_20950423`):** `REF`: *"Iperereza ryemeje ko ubwo burozi bufite inkomoko mu Burusiya."*
  - `v1`: *"Iperereza **ryongeraho** uburozi bufite inkomoko mu Burusiya."*
  - `v2`: *"Iperereza **ryemeje ko ubwo** burozi bufite inkomoko mu Burusiya."*
- **CV (`cv_26873378`):** `REF`: *"Nta meza yari afite ku meza."*
  - `v1`: *"**Ntameza** yari afite kumeza."*
  - `v2`: *"**Nta meza** yari afite kumeza."*

### Audio Examples

*Five clips distinct from the text comparisons above — 2 from Digital Umuganda (CC BY 4.0) and 3 from **unseen** Common Voice test sentences (CC0) — transcribed by the shipped INT4 `TinyASR-Kinyarwanda-v2.tzf.gz` model on CPU:*

| # | Audio | Human Transcription | TinyASR-Kinyarwanda-v2 |
|---:|---|---|---|
| 1 | <audio controls><source src="https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/examples/du_1_road.mp3" type="audio/mpeg"></audio> | Umuhanda ufite ibyerekezo bigiye bitandukanye urimo ibinyabiziga bizwi nk'amapikipiki, impande y'uwo muhanda hari amazu agiye atandukanye ndetse n'abanyamaguru bari kuwugendamo. | Umuhanda ufite ibyerekezo bigiye bitandukanye urimo ibinyabiziga bizwi nk'amapikipiki, impande y'uwo muhanda hari amazu agiye atandukanye ndetse n'abanyamaguru bari kuwugendamo. |
| 2 | <audio controls><source src="https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/examples/du_2_dental.mp3" type="audio/mpeg"></audio> | Gusukura amenyo ni ingenzi kuko birinda indwara ndetse n'udukoko dukunda gufata mu menyo, umugabo afashe urudodo rwabugenewe mu gusukura amenyo. | Gusukura amenyo ni ingenzi kuko birinda indwara ndetse n'udukoko dukunda gufata mu menyo, umugabo afashe urudodo rwabugenewe mu gusukura amenyo. |
| 3 | <audio controls><source src="https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/examples/cv_1_unseen.mp3" type="audio/mpeg"></audio> | Iyo nyandiko ifatwa nk'urubanza rwaciwe kandi igakurikizwa mu nzira zose zemewe n'amategeko. | Iyo nyandiko ifatwa nk'urubanza rwaciwe kandi igakurikizwa mu nzira zose zemewe n'amategeko. |
| 4 | <audio controls><source src="https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/examples/cv_2_unseen.mp3" type="audio/mpeg"></audio> | Ntabwo nzi neza, ariko ndatekereza ko nzi aho njya. | Ntabwo nzi neza, ariko ndatekereza ko nzi aho njya. |
| 5 | <audio controls><source src="https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/examples/cv_3_unseen.mp3" type="audio/mpeg"></audio> | Bafite ubuhanga buhambaye mu guhiga no kuroba ndetse no mu myubakire. | Bafite ubuhanga buhambaye mu guhinga no kuroba ndetse no mu myubakire. |

*(Examples 1–4 are exact matches including punctuation and casing; example 5 shows a realistic single-letter error, `guhinga` instead of `guhiga`.)*

---

## Quick Start

### Python (`tinyasr` package)

```bash
pip install tinyasr huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from tinyasr import Model

model_path = hf_hub_download("almugabo/TinyASR-Kinyarwanda-v2", "TinyASR-Kinyarwanda-v2.tzf.gz")
vad_path   = hf_hub_download("almugabo/TinyASR-Kinyarwanda-v2", "silero_vad.onnx.gz")

model = Model(model_path, vad=vad_path, offline=True, threads=4)
result = model.transcribe("audio.mp3", language="rw")  # language="rw" is optional (only language)
print(result.text)
```

### Command Line

```bash
tinyasr transcribe audio.mp3 \
  --model TinyASR-Kinyarwanda-v2.tzf.gz \
  --vad silero_vad.onnx.gz \
  --offline --language rw --threads 4
```

### Streaming (note: pass `threads=1`)

```python
import soundfile as sf
from tinyasr import Model, Commit

model = Model(model_path, vad=vad_path, offline=True, threads=1)
audio, sr = sf.read("audio_16k_mono.wav", dtype="int16")
assert sr == 16000
pcm = audio.tobytes()

words = []
with model.stream(language="rw") as stream:
    for i in range(0, len(pcm), 5120):
        words += [w for e in stream.push(pcm[i:i+5120]) if isinstance(e, Commit) for w in e.words]
    words += [w for e in stream.finish() if isinstance(e, Commit) for w in e.words]
print(" ".join(w.text for w in words))
```

*(Tested with `threads=1`; `model.transcribe()` is faster for batch files and supports `threads=1..4`.)*

---

## Architecture & What We Built in `v2`

### End-to-End Inference Pipeline

![TinyASR-Kinyarwanda-v2 end-to-end inference pipeline](https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/assets/pipeline.svg)

### Vocabulary Redesign (`v1` vs. `v2`)

In `v1`, Kinyarwanda shared a `2,080`-token multilingual table inherited from Telegram's `ro-sq` pack, leaving the Romanian block unused and splitting Kinyarwanda with Albanian BPE pieces (`4.38 pcs/word`). In `v2`, we trained a clean ASCII-normalized **1,024-piece native Kinyarwanda SentencePiece BPE** model (`911` multi-char Kinyarwanda subwords, `102` single-char, `9` user-defined punctuation symbols, `1` `<unk>`, **0 wasted slots on web junk/emojis**):

```text
v1 (2,080 tokens):  [ 0..31 shared ] [ 32..1055 Romanian (unused) ] [ 1056..2079 Albanian "sq" (~4.38 pcs/word) ]
v2 (1,056 tokens):  [ 0..31 shared ] [ 32..1055 Native Kinyarwanda "rw" (~2.36–2.57 pcs/word) ]
```

#### Tokenizer Benchmark (Held-Out Text, Never Seen During Tokenizer Training)

| Held-Out Dataset | `v1` (`sq`) pcs/word | **`v2` (`rw`) pcs/word** | Reduction | `v1` 6-tok Context | **`v2` 6-tok Context** | `<unk>` |
|---|---:|---:|---:|---:|---:|---:|
| `du_test_balanced` (1,342 lines) | 4.379 | **2.363** | **−46.0%** | 1.37 words | **2.54 words** | 0 |
| `cv_test` (2,000 lines) | 4.326 | **2.539** | **−41.3%** | 1.39 words | **2.36 words** | 4 |
| `kinyarwanda-cpt-v1` val (3,000 lines) | 4.281 | **2.570** | **−40.0%** | 1.40 words | **2.33 words** | 0 |

Example: `"Murakoze cyane ku bufasha bwanyu mu iterambere ry'igihugu."`
- **`v1 sq` (36 pieces):** `▁M | ur | ak | oz | e | ▁c | y | ane | ▁ku | ▁b | uf | ash | a | ▁b | w | an | y | u | ▁m | u | ▁it | er | am | b | e | re | ▁r | y | ' | ig | i | h | u | g | u | .`
- **`v2 rw` (17 pieces):** `▁Mu | ra | koze | ▁cyane | ▁ku | ▁bu | fasha | ▁bw | an | yu | ▁mu | ▁i | terambere | ▁ry | ' | igihugu | .`

### Surgical Warm-Start (`v1` → `v2`)

![Vocabulary redesign and surgical warm-start from v1 to v2](https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2/resolve/main/assets/warmstart.svg)

- **Why this works so well:** all `60.51M` acoustic encoder parameters keep their YODAS v3 + Kinyarwanda `v1` knowledge, while the resized `rw` embeddings start calibrated to `v1`'s exact norm scale (validation loss plunged from `0.9774 → 0.0971` within the first 500 steps!).
- **Parameter count:** `64,430,689` full checkpoint (`574` tensors) / **`63,347,233` runtime `TZF7`** (`570` tensors, after stripping training-only `simple_am_proj` and `simple_lm_proj`).

---

## Hardware & Speed

Measured on the packaged release files with the PyPI `tinyasr` package on an AMD Ryzen 9 7900, pinned to 1, 2, or 4 cores (first 100 clips per test set; load time **`0.28–0.34 s`**):

| CPU Cores | Digital Umuganda | Common Voice | Peak RAM |
|---:|---:|---:|---:|
| 1 | 20.2× real time | 29.7× real time | **144 MB** |
| 2 | 28.5× real time | 35.7× real time | **176 MB** |
| 4 | 45.0× real time | 55.4× real time | **217 MB** |

*(Note: CPU speed is nearly identical to `v1` because ~95% of runtime compute sits in the unchanged Zapformer encoder, and `v1` already masked out the unused `ro` tokens during inference.)*

### Streaming Check (25 clips per set, `threads=1`, 160 ms chunks)

| Test Set | Streaming WER norm (raw) | Offline WER norm (raw) |
|---|---:|---:|
| Digital Umuganda (`n=25`) | **0.0866** (0.1535) | 0.0851 (0.1413) |
| Common Voice (`n=25`) | **0.1806** (0.2336) | 0.1759 (0.2290) |

`auto` language check (`language` omitted, `n=25` DU): **`0.0851` WER norm**, identical speed (`8.1 s` vs. `8.2 s`).

---

## Files

| File | Size | Description |
|---|---:|---|
| `TinyASR-Kinyarwanda-v2.tzf.gz` | 35.8 MB | Shipped INT4 runtime model (`TZF7`, `lang.0 = "rw"`, `1,056` tokens) |
| `silero_vad.onnx.gz` | 1.9 MB | Silero VAD v6.3 (MIT, see `LICENSE-SILERO`) |
| `checkpoints/float32/model.safetensors` | 257.8 MB | Pre-QAT float32 averaged weights (`574` tensors, `64.43M` params) for further fine-tuning |
| `checkpoints/float32/config.json` | 1.4 KB | Exact `TZF7` runtime and text config |
| `checkpoints/float32/tokens.json` | ~11 KB | Exact `1,056` token strings |
| `checkpoints/float32/tokenizer/rw/` | — | Native Kinyarwanda SentencePiece BPE model (`tokenizer.model`, `tokenizer.vocab`) |
| `examples/` | 452 KB | Five compact 16 kHz mono MP3 audio examples rendered in this card |

---

## Training Summary

| Setting | Value |
|---|---|
| Starting point | Warm-started from `almugabo/TinyASR-Kinyarwanda-v1` (`exp/full_3pass/avg.pt`) |
| Tokenizer corpus | `1,000,000` clean sentences from `almugabo/kinyarwanda-cpt-v1` (`train`) + `475,252` ASR training transcripts (`full_du` + `full_cv`); validation/test strictly excluded |
| Tokenizer config | SentencePiece BPE, `1,024` pieces, ASCII-folded (`NFKD`, drop combining marks), `split_digits=True`, `byte_fallback=False`, `character_coverage=1.0`, `normalization_rule_name=identity` |
| ASR training data | `kinyarwanda_asr_clean_v1` `train` split (`475,254` clips, `1,390 h`: DU `948 h`, CV `442 h`, `1–30 s`), **`0` dropped, `0` `<unk>`** |
| Label cleaning | `;` → `,`; curly apostrophes → `'`; French accents folded to ASCII; quotes and brackets removed (`"` is TinyASR's `<eou>` token) |
| Recipe | Upstream `zapformer_c6` (`V5_LANGS=rw`, `V5_OWN_PIECES=rw`), `max-duration=300 s`, `lr-scale=0.30`, `V9_SPEED=0.9,1.1:0.5`, `SpecAugment` |
| Schedule | 3 passes (`1,000 → 19,000 → 37,000 → 55,000` steps), each extending from the previous pre-cooldown checkpoint (`16,500`, `34,500`), cooldown `2,500` steps |
| Export | Average last 4 checkpoints (`53,500–55,000`) → `1,500` INT4-aware QAT steps (decoder/joiner frozen, `lr-scale=0.105`) → `TZF7` INT4 export + `gzip -9` |
| Hardware & time | Single RTX 4090 (24 GB), ~5 h 15 m total across 3 passes + QAT + eval |

---

## Limitations

- **Domain:** trained on read/prompted speech (Digital Umuganda image descriptions and Common Voice sentences). Error rates are higher on fast spontaneous conversation, radio, phone calls, and drama.
- **Muffled / low-bandwidth audio:** on the 932 unseen Common Voice sentences, normal-bandwidth clips (`≥0.5%` energy above 4 kHz) already achieve **19.5% WER norm**, while muffled clips (`<0.5%` energy above 4 kHz, 55% of unseen CV) are at **27.3% WER norm**.
- **Code-switching & foreign names:** heavy English phrases and unfamiliar proper nouns remain the biggest source of errors on Common Voice.
- **ASCII-only output:** French accents (`é`, `è`, `ç`, `ë`) are folded to plain ASCII; quotation marks and brackets are not emitted.
- **Streaming vs. batch:** streaming with `model.stream()` runs ~2–4× real time on 1 CPU core (due to per-chunk partial decoding on 160 ms chunks); use `model.transcribe()` for 20–55× real-time batch transcription.
- Do not use in high-stakes settings without human review.

---

## License & Credits

- Model weights: **Apache 2.0** (same license as `TelegramMessenger/TinyASR` and `almugabo/TinyASR-Kinyarwanda-v1`).
- Silero VAD: **MIT** (`LICENSE-SILERO`).
- `tinyasr` Python package: separate project under GPL-3.0-or-later.
- Base architecture & runtime: [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) ([`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr)).
- Tokenizer corpus: [`almugabo/kinyarwanda-cpt-v1`](https://huggingface.co/datasets/almugabo/kinyarwanda-cpt-v1) (combining `mbazaNLP/kinyarwanda_monolingual_v01.0` and `HuggingFaceFW/finetranslations` `kin_Latn`, ODC-By 1.0).
- ASR training data: [`almugabo/kinyarwanda_asr_clean_v1`](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1) (CC BY 4.0 — Digital Umuganda ASR Track B via `badrex/kinyarwanda-speech-1000h`, and Mozilla Common Voice 28.0 Kinyarwanda, CC0).
