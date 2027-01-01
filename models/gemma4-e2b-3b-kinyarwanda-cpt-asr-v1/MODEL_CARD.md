---
license: gemma
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
language:
- rw
base_model: almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1
base_model_relation: finetune
datasets:
- almugabo/kinyarwanda_asr_clean_v1
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- gemma4
- kinyarwanda
- speech-recognition
- punctuation
- vocab-reduction
- cpt
model-index:
- name: gemma4-e2b-3b-kinyarwanda-cpt-asr-v1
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
      value: 8.65
      name: WER (normalized, %)
    - type: cer
      value: 2.43
      name: CER (normalized, %)
    - type: wer
      value: 15.78
      name: WER (with punctuation and casing, %)
  - task:
      type: automatic-speech-recognition
      name: Speech recognition
    dataset:
      type: almugabo/kinyarwanda_asr_clean_v1
      name: Kinyarwanda ASR clean v1, Digital Umuganda 600-clip test
      split: test
    metrics:
    - type: wer
      value: 7.57
      name: WER (normalized, %)
    - type: cer
      value: 2.03
      name: CER (normalized, %)
    - type: wer
      value: 14.70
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
      value: 20.52
      name: WER (normalized, %)
    - type: cer
      value: 8.35
      name: CER (normalized, %)
    - type: wer
      value: 24.86
      name: WER (with punctuation and casing, %)
---

# Gemma 4 E2B (3B Compacted + CPT) Kinyarwanda ASR

A **punctuated, capitalized Kinyarwanda speech recognition model** built by fully fine-tuning
[**`almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1`**](https://huggingface.co/almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1)
(**3.04B total / ~1.99B effective text parameters**, **64k Kinyarwanda-adapted vocabulary**) on **1,393 hours** of Kinyarwanda speech from
[`almugabo/kinyarwanda_asr_clean_v1`](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1).

Compared to our earlier model [**`almugabo/gemma-4-E2B-kinyarwanda-asr`**](https://huggingface.co/almugabo/gemma-4-E2B-kinyarwanda-asr)
(same training recipe, started from `google/gemma-4-E2B-it`, 5.12B / 262k vocab), starting from the compacted Kinyarwanda-CPT base model is simultaneously:

- **More accurate on every test set:** **−14.7% relative WER** on unseen-speaker Common Voice (`24.1% → 20.5%`), **−7.1%** on Digital Umuganda balanced (`9.3% → 8.7%`), and **−8.6%** on Digital Umuganda 600 (`8.3% → 7.6%`).
- **40.6% smaller on disk:** **`6.05 GB`** BF16 vs `10.25 GB` (`3.04B` vs `5.12B` parameters).
- **1.3–1.5× faster at decoding:** **196–286× real time** (batched GPU, RTX 4090) thanks to the 64k vocabulary (**−41.1%** fewer tokens per word).
- **4-bit beats the previous full BF16 model:** Even Unsloth 4-bit (`8.8%` DU / `21.3%` CV) beats full BF16 `gemma-4-E2B-kinyarwanda-asr` (`9.3%` DU / `24.1%` CV) on all three test sets.

Input: up to 30 s of 16 kHz mono audio. Output: punctuated, capitalized Kinyarwanda text.

## Usage

### Transformers (bf16, GPU or CPU)

Tested with `transformers` 5.18 (any version with Gemma 4 support should work). For a computer without a GPU, use `device_map="cpu"`.

```python
import librosa
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")

audio, _ = librosa.load("clip.mp3", sr=16000, mono=True, duration=30)
messages = [{"role": "user", "content": [
    {"type": "audio", "audio": audio},
    {"type": "text", "text": "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."},
]}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)
out = model.generate(**inputs, max_new_tokens=32 + 8 * int(len(audio) / 16000))
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

- **Use this exact prompt.** It is the only one the model was trained with.
- **Decoding (`generation_config.json`):** greedy (`do_sample=False`), `repetition_penalty=1.05`, and **`eos_token_id=[1, 16]`** (`<eos>` and `<turn|>`). Keeping `generation_config.json` intact is important so generation stops cleanly at `<turn|>`.
- **Batching:** pass a list of conversations and set `processor_kwargs={"padding": True}` with `AutoProcessor.from_pretrained(model_id, padding_side="left")`.
- **Longer recordings:** the audio encoder takes at most 30 s. Split at pauses (e.g., with [Silero VAD](https://github.com/snakers4/silero-vad)) into 15–28 s chunks and transcribe in batches.

### Unsloth (4-bit, NVIDIA GPU)

4-bit uses even less GPU memory and still beats the previous full BF16 model on all three test sets. Use [Unsloth](https://github.com/unslothai/unsloth) (tested with `2026.12.9`) so per-layer embeddings and key decoder layers remain in BF16.

```python
from unsloth import FastModel  # import before transformers
import librosa

model, processor = FastModel.from_pretrained("almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1", load_in_4bit=True)
FastModel.for_inference(model)
processor.tokenizer.padding_side = "left"

prompt = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."
audios = [librosa.load(f, sr=16000, mono=True, duration=30)[0] for f in ["clip1.mp3", "clip2.mp3"]]
messages = [[{"role": "user", "content": [{"type": "audio", "audio": a}, {"type": "text", "text": prompt}]}]
            for a in audios]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"padding": True},
).to(model.device)
out = model.generate(
    **inputs,
    max_new_tokens=32 + 8 * int(max(len(a) for a in audios) / 16000),
    do_sample=False,
    repetition_penalty=1.05,
)
for text in processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True):
    print(text.strip())
```

---

## Results

All test clips are from speakers and recordings never used in training. Evaluation uses [`almugabo/kinyarwanda_asr_clean_v1`](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1) (built from Digital Umuganda Track B and Mozilla Common Voice 28.0 Kinyarwanda).

![Kinyarwanda ASR comparison chart](assets/asr_comparison.png)

| Test set | Clips | WER norm | CER norm | WER raw | Punct. F1 | Loops | 4-bit WER norm | Batched GPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Digital Umuganda, balanced (5 domains) | 1,342 | **8.65%** | **2.43%** | 15.78% | 0.68 | 0 | 8.76% | **196× RT** (`RTF 0.0051`) |
| Digital Umuganda, 600-clip set | 599 | **7.57%** | **2.03%** | 14.70% | 0.68 | 0 | 7.68% | **204× RT** (`RTF 0.0049`) |
| Common Voice 28.0 test, random sample | 2,000 | **20.52%** | **8.35%** | 24.86% | 0.88 | 0 | 21.25% | **286× RT** (`RTF 0.0035`) |

- **WER norm / CER norm:** word and character error rate after lower-casing and removing punctuation.
- **WER raw:** exact text as written (casing and punctuation count as errors).
- **Punct. F1:** punctuation marks after correctly recognized words. *(Training data contains inconsistent punctuation, especially in Digital Umuganda.)*

### Comparison vs `almugabo/gemma-4-E2B-kinyarwanda-asr` (Same Recipe, Different Base)

| Test set | Model | Params (BF16 size) | WER norm | CER norm | WER raw | Punct. F1 | Loops | Speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DU balanced** (1,342) | `gemma-4-E2B-kinyarwanda-asr` (`ft_v1`) | 5.12B (10.25 GB) | 9.31% | 2.53% | 16.46% | 0.6748 | 0 | 132× RT |
| | **`gemma4-e2b-3b-kinyarwanda-cpt-asr-v1`** | **3.04B (6.05 GB)** | **8.65%** *(−0.66)* | **2.43%** | **15.78%** | **0.6807** | **0** | **196× RT** |
| **DU 600** (599) | `gemma-4-E2B-kinyarwanda-asr` (`ft_v1`) | 5.12B (10.25 GB) | 8.28% | 2.23% | 15.37% | **0.6817** | 0 | 135× RT |
| | **`gemma4-e2b-3b-kinyarwanda-cpt-asr-v1`** | **3.04B (6.05 GB)** | **7.57%** *(−0.71)* | **2.03%** | **14.70%** | 0.6773 | **0** | **204× RT** |
| **CV test** (2,000) | `gemma-4-E2B-kinyarwanda-asr` (`ft_v1`) | 5.12B (10.25 GB) | 24.05% | 9.37% | 28.32% | **0.8796** | 0 | 217× RT |
| | **`gemma4-e2b-3b-kinyarwanda-cpt-asr-v1`** | **3.04B (6.05 GB)** | **20.52%** *(−3.53)* | **8.35%** | **24.86%** | 0.8792 | **0** | **286× RT** |

*(Controlled-recipe note: two variables differ between the two models — starting from `google/gemma-4-E2B-it` vs `google/gemma-4-E2B` + 1 epoch Kinyarwanda CPT, and the `262k` vs `64k` Kinyarwanda-adapted vocabulary.)*

### Breakdowns

Digital Umuganda (balanced set, BF16) by domain (`WER norm`, vs `ft_v1` in parentheses):

| Agriculture | Education | Financial services | Government services | Health |
|---:|---:|---:|---:|---:|
| **9.9%** *(11.8%)* | **7.6%** *(8.1%)* | 12.2% *(11.6%)* | **7.9%** *(8.6%)* | **5.2%** *(5.9%)* |

By reported speaker gender (`WER norm`):
- **Digital Umuganda:** women **10.3%** *(vs 10.4%)*, men **7.7%** *(vs 8.7%)*.
- **Common Voice:** women **14.2%** *(vs 18.0%)*, men **17.5%** *(vs 20.7%)*.

---

## Training

| | |
|---|---|
| **Base model** | [**`almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1`**](https://huggingface.co/almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1) (`3.04B` total / `1.99B` effective text, `64k` `▁` Metaspace vocab, derived from `google/gemma-4-E2B` + 273.2M tokens Kinyarwanda CPT) |
| Data | `train` split of `almugabo/kinyarwanda_asr_clean_v1`, clips ≤ 30 s: 476,450 clips, 1,393 h (Digital Umuganda 949 h, Common Voice 444 h) |
| Trained | 35 text decoder layers, 12 audio encoder layers, and the audio → text projection: **2.18B parameters** |
| Frozen | Compacted `embed_tokens` (98.3M, tied w/ `lm_head`), PLE table (573.4M), vision encoder (168.5M): **0.84B parameters** |
| Schedule | 1 epoch, 29,779 steps of 16 clips (`4 × 4` grad accum); lr `1e-5`, cosine decay, 2% warm-up |
| Optimizer | 8-bit AdamW (`torchao`) with BF16 stochastic rounding, weight decay `0.01` |
| Loss | Cross-entropy on transcript tokens only *(prompt and transcript tokenized separately so `<\|turn>model\n` matches inference boundaries exactly)* |
| Augmentation | Per clip: speed 0.9×/1.1× (p 0.3), gain −8 to +6 dB (p 0.5), synthetic coloured noise at 5–20 dB SNR (p 0.4), telephone band 300–3400 Hz (p 0.1) |
| Checkpoint | Best of 30 by loss on 398 Digital Umuganda dev clips (`splits/dev.json`) |
| Hardware | One RTX 4090 (24 GB), **19 h 11 min**; **peak VRAM 14.5 GiB** |

The dataset's `heldout` split (Common Voice speakers appearing in test/dev) was **not** used.

> **Important implementation note for `64k` Metaspace chat formatting:** Because this tokenizer can merge `\n` after `<|turn>model` with the first word of a transcript during full-sequence tokenization, the training collator tokenizes the prompt (`add_generation_prompt=True`, ending at `[<|turn>, model, \n]`) and the transcript (`+ <turn|>\n`) separately. That guarantees exact alignment with inference, and `generation_config.json` sets `"eos_token_id": [1, 16]` so decoding stops cleanly at `<turn|>`.

## Limitations

- **Domain:** Training audio is mostly read/prompted speech (Digital Umuganda image descriptions and Common Voice sentences). Error rates on spontaneous conversation, radio broadcasts, drama, or noisy phone calls are higher.
- **Names and loanwords:** Foreign names, French, and English terms are often transcribed phonetically.
- **Non-speech:** Use voice activity detection (VAD) to skip music and silence.
- **Task scope:** Trained and evaluated strictly for Kinyarwanda transcription with the prompt above. General chat, translation, and vision abilities were not evaluated.
- Do not deploy in high-stakes decisions without human review.

## Licence and credits

Distributed under the **Gemma Terms of Use** (`license: gemma`, [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)).

- Base model: [**`almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1`**](https://huggingface.co/almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1), derived from **`google/gemma-4-E2B`** by Google DeepMind.
- Training data: [`almugabo/kinyarwanda_asr_clean_v1`](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1) (CC BY 4.0), built from **Digital Umuganda ASR Track B** (CC BY 4.0, via [`badrex/kinyarwanda-speech-1000h`](https://huggingface.co/datasets/badrex/kinyarwanda-speech-1000h)) and **Mozilla Common Voice 28.0, Kinyarwanda** (CC0 — do not attempt to identify speakers).
- Fine-tuning & evaluation stack: Hugging Face `transformers`, `unsloth`, and `torchao`.
