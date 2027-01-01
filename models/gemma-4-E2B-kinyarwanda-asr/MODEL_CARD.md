---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
language:
- rw
base_model: google/gemma-4-E2B-it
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
model-index:
- name: gemma-4-E2B-kinyarwanda-asr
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
      value: 9.31
      name: WER (normalized, %)
    - type: cer
      value: 2.53
      name: CER (normalized, %)
    - type: wer
      value: 16.46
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
      value: 24.05
      name: WER (normalized, %)
    - type: cer
      value: 9.37
      name: CER (normalized, %)
    - type: wer
      value: 28.32
      name: WER (with punctuation and casing, %)
---

# Gemma 4 E2B Kinyarwanda ASR

This is an exploratory speech recognition model for **Kinyarwanda** that writes **punctuated, capitalized text**. It is
Google's [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) (instruction-tuned, 5.1 B
parameters with embeddings, ~2 B effective) with its text decoder and audio encoder fully fine-tuned on
1,393 hours of Kinyarwanda speech from
[kinyarwanda_asr_clean_v1](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1).

Input: up to 30 s of 16 kHz mono audio. Output: the transcript, for example:

> Abana ngiye kubasomera inkuru yitwa telefone ya Manzi, iki gitabo cyatunganijwe n'inzu y'ibitabo
> yitwa kakitasu pabirishasi, ni inkuru yanditswe na nyirashyaka asiteri, [...] Manzi yahoraga
> yitegereza uko ababyeyi bakoresha telefone.

(The first 30 s of a children's story read over background music. The names of the publisher, the
author and the illustrator are written phonetically and in lower case.)

## Usage

### Transformers (bf16, GPU or CPU)

Tested with `transformers` 5.18 (any version with Gemma 4 support should work). For a computer without
a GPU, use `device_map="cpu"` (see [Hardware and speed](#hardware-and-speed)).

```python
import librosa
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "almugabo/gemma-4-E2B-kinyarwanda-asr"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")

audio, _ = librosa.load("clip.mp3", sr=16000, mono=True, duration=30)
messages = [{"role": "user", "content": [
    {"type": "audio", "audio": audio},
    {"type": "text", "text": "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."},
]}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32 + 8 * int(len(audio) / 16000))
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

- **Use this exact prompt.** It is the only one the model was trained with.
- **Decoding**: greedy with repetition penalty 1.05 (the defaults in `generation_config.json`; all
  results below use them). `max_new_tokens` of 32 + 8 per second of audio stops a rare runaway output
  early.
- **Batching**: pass a list of conversations and set `processor_kwargs={"padding": True}` with
  `AutoProcessor.from_pretrained(model_id, padding_side="left")`.
- **Longer recordings**: the audio encoder takes at most 30 s. Cut the recording at pauses, for example
  with [Silero VAD](https://github.com/snakers4/silero-vad), into chunks of 15–28 s, and transcribe
  them in batches. Cutting mid-word or mid-sentence costs accuracy at the edges.

### Unsloth (4-bit, NVIDIA GPU)

4-bit needs less GPU memory and is only slightly less accurate (see Results). Use
[Unsloth](https://github.com/unslothai/unsloth) for it (`pip install unsloth`; tested with 2026.12.9).
Quantizing Gemma 4 E2B with plain bitsandbytes (`BitsAndBytesConfig(load_in_4bit=True)`) gives garbage
output, because its per-layer embeddings and some decoder layers must stay in bf16. Unsloth keeps them
in bf16 and quantizes the rest when loading.

```python
from unsloth import FastModel  # import before transformers
import librosa

model, processor = FastModel.from_pretrained("almugabo/gemma-4-E2B-kinyarwanda-asr", load_in_4bit=True)
FastModel.for_inference(model)
processor.tokenizer.padding_side = "left"

prompt = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."
audios = [librosa.load(f, sr=16000, mono=True, duration=30)[0] for f in ["clip1.mp3", "clip2.mp3"]]
messages = [[{"role": "user", "content": [{"type": "audio", "audio": a}, {"type": "text", "text": prompt}]}]
            for a in audios]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
out = model.generate(**inputs, max_new_tokens=32 + 8 * int(max(len(a) for a in audios) / 16000),
                     do_sample=False, repetition_penalty=1.05)
for text in processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True):
    print(text.strip())
```

This example is batched, with two clips as one batch. The same code works with the transformers model
above.

## Results

All test clips are from speakers and recordings never used in training.

The training dataset has two subsets: the Digital Umuganda voice dataset, which was released during a [Kaggle competition](https://www.kaggle.com/competitions/kinyarwanda-automatic-speech-recognition-track-b) and the Mozilla Common Voice dataset.

Information on the dataset can be found here [kinyarwanda_asr_clean_v1](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1)


| Test set | Clips | WER norm | CER norm | WER raw | Punct. F1 | 4-bit WER norm |
|---|---|---|---|---|---|---|
| Digital Umuganda, balanced over 5 domains | 1,342 | **9.3%** | 2.5% | 16.5% | 0.67 | 9.6% |
| Digital Umuganda, 600-clip set | 599 | **8.3%** | 2.2% | 15.4% | 0.68 | 8.6% |
| Common Voice 28.0 test, random sample | 2,000 | **24.1%** | 9.4% | 28.3% | 0.88 | 25.2% |

- **WER norm / CER norm**: word and character error rate after lower-casing and removing punctuation
  (are the words right).
- **WER raw**: the text as written; a wrong comma or capital counts as an error.
- **Punct. F1**: punctuation marks after words that were recognized correctly. We noticed that the training data has inconsistent punctuation (e.g. in the Digital Umuganda subset, the same kind of sentence is sometimes punctuated and sometimes not).

Digital Umuganda (balanced set) by domain:

| Agriculture | Education | Financial services | Government services | Health |
|---|---|---|---|---|
| 11.8% | 8.1% | 11.6% | 8.6% | 5.9% |

The error rate is higher for women than for men on Digital Umuganda (10.4% vs 8.7% WER norm) and
lower on Common Voice (18.0% vs 20.7%, counting only clips where the speaker gave their gender).


## Hardware and speed

Measured on one machine (AMD Ryzen 9 7900, 12 cores; RTX 4090; 124 GB RAM) with the code examples
above, on test clips of 2–30 s. "× real time" is audio duration divided by processing time: 10× means
one hour of audio in 6 minutes.

| Setup | GPU memory (peak) | RAM (peak) | One 30 s clip | Batch of 1 | Batch of 8 |
|---|---|---|---|---|---|
| GPU, transformers bf16 | 9.6 GiB (batch 1), 10.4 GiB (batch 8) | 11 GiB | 2.5 s | 10–11× | 50–54× |
| GPU, Unsloth 4-bit | 7.1 GiB (batch 1), 7.7 GiB (batch 8) | 11 GiB | 3.9 s | 14–22× | 54–93× |
| **CPU only**, transformers bf16 | – | 7 GiB | 19 s | – | 3.3–3.5× (batch 4) |
| CPU only, transformers float32 | – | 30 GiB | 46 s | – | 1.3–1.4× (batch 4) |

Minimum requirements:

- **NVIDIA GPU**: 12 GB for bf16 (e.g. RTX 3060 12 GB, RTX 4070) or 8 GB for 4-bit with Unsloth. Unsloth
  saves less memory than usual for 4-bit, probably because the 4.7 GB of per-layer embeddings stay in
  bf16. The full evaluation ran at about 130–220× real time in bf16 with batches of up to 32 clips.
- **No GPU**: load in **bf16** with `device_map="cpu"`. That needs about 8 GB of free RAM (16 GB in the
  computer) and a CPU with several cores. On the 12-core test machine one hour of audio takes about
  18 minutes. That CPU supports bf16 instructions (AVX-512 BF16). Older CPUs without them (most Intel
  desktop CPUs, AMD before Zen 4) were not tested and will be slower, possibly much slower; float32
  avoids that problem but needs 30 GB of RAM and was 2.5× slower here.
- Unsloth 4-bit (bitsandbytes) does not run on CPU or Apple Silicon. On a Mac, use transformers in bf16
  with `device_map="mps"` (not tested).
- Disk: 10.2 GB for the weights.

Accuracy does not depend on the hardware: on the same 16 clips per test set, CPU (bf16 and float32)
and GPU gave WER norm within about 2 points of each other, which is normal variation for so few clips
(batching and number format change a few words).

## Training

| | |
|---|---|
| Base model | `google/gemma-4-E2B-it` (loaded from Unsloth's copy, `unsloth/gemma-4-E2B-it`) |
| Data | `train` split of kinyarwanda_asr_clean_v1, clips ≤ 30 s: 476,450 clips, 1,393 h (Digital Umuganda 949 h, Common Voice 444 h) |
| Trained | the 35 text decoder layers, the audio encoder and the audio → text projection: 2.18 B parameters |
| Frozen | token embeddings (shared with the output layer), per-layer embeddings, vision encoder: 2.92 B parameters |
| Schedule | 1 epoch, 29,779 steps of 16 clips; learning rate 1e-5, cosine decay, 2% warm-up |
| Optimizer | 8-bit AdamW (torchao) with bf16 stochastic rounding, weight decay 0.01 |
| Loss | cross-entropy on the transcript tokens only |
| Augmentation | per clip: speed 0.9×/1.1× (p 0.3), gain −8 to +6 dB (p 0.5), synthetic coloured noise at 5–20 dB SNR (p 0.4), telephone band 300–3400 Hz (p 0.1) |
| Checkpoint | the best of 30 by loss on 398 Digital Umuganda dev clips (the final one) |
| Hardware | one RTX 4090 (24 GB), 20 h; peak memory 16.7 GiB |

The dataset's `heldout` split (Common Voice speakers who also appear in its test or dev split) was not
used.

## Limitations

- **Domain.** Most of the training audio is read or prompted speech: Digital Umuganda speakers
  describing images (health, education, government, financial services, agriculture) and Common Voice
  speakers reading sentences. On radio programmes, phone calls, drama and fast conversation the error
  rate is clearly higher (no reference transcripts yet to measure it).
- **Names and loanwords.** Names, and French and English words, are often written phonetically
  ("ekogorafi", "bibisi" for BBC).
- **Long chunks.** In a few 20–28 s chunks with a change of speaker or topic near the end, the last
  sentence was left out (2–3 of 316 chunks in our tests). Shorter chunks may help.
- **Non-speech.** Use voice activity detection to skip music and silence. A model trained on image
  descriptions can still produce a description-like sentence for a very short or unclear sound.
- **Other abilities.** The model was trained and tested only for Kinyarwanda transcription with the
  prompt above. Chat, translation, image understanding and other languages were not evaluated and are
  probably weaker than in the base model.
- Please do not use it in high-stakes settings (e.g. decisions about people) without a human checking it.

## Licence and credits

The model is released under the same licence as Gemma 4: [Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).

Training data: [kinyarwanda_asr_clean_v1](https://huggingface.co/datasets/almugabo/kinyarwanda_asr_clean_v1)
(CC BY 4.0), built from

- **Digital Umuganda** ASR Track B (CC BY 4.0), via
  [`badrex/kinyarwanda-speech-1000h`](https://huggingface.co/datasets/badrex/kinyarwanda-speech-1000h);
- **Mozilla Common Voice 28.0, Kinyarwanda** (CC0). Common Voice's condition of use applies to work
  with its data: do not try to identify the speakers.

Base model by Google DeepMind; fine-tuning with Hugging Face transformers, Unsloth and torchao.
