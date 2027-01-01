# Kinyarwanda ASR – iteration 05: full fine-tune of Gemma 4 E2B

Iterations 02–04 trained **LoRA adapters** (about 1–2% extra weights on top of a frozen model). This
iteration trains **the model's own weights**: the text decoder, the audio encoder and the link between
them, 2.2 B parameters. It uses the whole training split of the cleaned dataset
**kinyarwanda_asr_clean_v1** (iteration 04; on Hugging Face as `almugabo/kinyarwanda_asr_clean_v1`).

The prompt and chat format are the same as before, so the model is a drop-in replacement in the kinyasr
app (`../04_kinyarwanda_asr_app`). Point the app at the model folder; there is no adapter to merge.

## Run it

```bash
cd models/gemma-4-E2B-kinyarwanda-asr
nohup bash run_full_ft.sh > logs/run_full_ft.log 2>&1 &
```

Follow progress:

```bash
tail -n +1 -f logs/run_full_ft.log | stdbuf -oL tr "\r" "\n" | grep --line-buffered -E "STEP|'loss'|eval_|WER|Error"
```

If anything stops it (crash, reboot), run the same `nohup` command again. Training resumes from the last
checkpoint (saved every 1,000 steps, so at most about 35 min is lost), and finished evaluations are skipped.

Options, set as environment variables in front of the command:

| Variable | Default | |
|---|---|---|
| `RUN` | `ft_v1` | run name: `runs/<RUN>/`, `results/<RUN>/` |
| `NOISE_DIR` | (none) | folder of music/noise audio for augmentation, e.g. MUSAN (https://www.openslr.org/17/) |
| `EXTRA` | (none) | more `train_full_ft.py` arguments, e.g. `EXTRA="--lr 2e-5"` |
| `PY` | iteration 02's venv | Python of a venv with `requirements.txt` installed |
| `KIN_RELEASE` | a local copy of the dataset (default: Hub) | folder of a local copy of the dataset |
| `KIN_DATASET` | `almugabo/kinyarwanda_asr_clean_v1` | Hugging Face dataset, used when there is no local copy |
| `KIN_HF_CACHE` | `<release>/../hf_cache_release` | Arrow cache `datasets` builds from the Parquet files (75 GB) |

## What it does

| Step | Script | Time (estimate) |
|---|---|---|
| 1. Full fine-tune, 1 epoch over 476k clips | `train_full_ft.py` | **≈ 15–20 h** |
| 2. Test-set evaluation, bf16 and 4-bit | `evaluate.py` | ≈ 30 min |
| 3. Results table next to the earlier models | `compare.py` | seconds |

How the training estimate was made: a 35-step smoke test on 2,000 random training clips ran at
1.6–2.5 s per step (16 clips per step, RTX 4090). One epoch is 476,450 clips ÷ 16 ≈ 29,800 steps, so
≈ 2 s × 29,800 ≈ 16.5 h. On top of that come 30 dev evaluations (25 s each) and 30 checkpoint saves
(14 GB each). The speed depends on the mix of long DU clips (20 s on average) and short CV clips (5 s),
so the real figure may be a few hours off either way. The log shows the remaining time after a few
hundred steps.

Disk, in this folder: 2 checkpoints × 14 GB + the final model 9.6 GB ≈ 40 GB (1.9 TB free). The dataset
cache takes about 75 GB.

## Training setup (`train_full_ft.py`)

| | Model v1 (iteration 04, LoRA) | This iteration (full fine-tune) |
|---|---|---|
| Trained weights | LoRA rank 64 on the text decoder and audio encoder | the weights themselves: 35 text decoder layers, audio encoder, audio → text projection (2.18 B) |
| Frozen | the whole base model | token embeddings (and the output layer, which shares them), per-layer embeddings, vision encoder (2.92 B) |
| Data | `train` split, Common Voice capped at 3 h per speaker (365k clips, 1,210 h) | the whole `train` split (476k clips, 1,393 h) |
| Learning rate | 1e-4, cosine, 2% warm-up | **1e-5**, cosine, 2% warm-up |
| Optimizer | AdamW | 8-bit AdamW (torchao) with bf16 stochastic rounding |
| Batch | 4 × 4 accumulation = 16 clips | same |
| Augmentation, prompt, clip length ≤ 30 s, dev sets, best-checkpoint rule | | same |
| Output | LoRA adapter + merged model | full model in bf16 (`runs/<RUN>/model`, 9.6 GB) |

Why these choices:

- **Learning rate 1e-5.** When all the weights change, the usual rate is about 10 times lower than for
  LoRA. If the dev loss is still falling steeply at the end, try `EXTRA="--lr 2e-5"` in a new `RUN`.
- **Frozen embeddings.** Every token the model writes already has an embedding. The two embedding tables
  hold 2.75 B parameters, more than everything that is trained. Training them on ~2.5 M words of
  transcripts would mostly cost memory and risk overfitting rare tokens.
- **No per-speaker cap.** "Full dataset" here means the whole training split. The cap is still available
  (`EXTRA="--cv-hours-per-speaker 3"`), which makes the data the same as model v1's for a like-for-like
  comparison.
- **`heldout` is not used.** It holds the Common Voice clips of speakers who are also in CV test/dev.
  Training on it would put test speakers in training and make `cv_test` look better than it is.

### How it fits on one 24 GB GPU

Training all 5.1 B parameters with standard AdamW would need about 80 GB. Peak use here is **16 GiB**:

| | GPU memory |
|---|---|
| Weights on the GPU in bf16 (everything except the two parts below) | 4.8 GiB |
| Per-layer embeddings (4.7 GB) and vision encoder (0.3 GB): kept in **CPU memory**. The per-layer embedding is only a table lookup: the rows of the batch's tokens are looked up on the CPU and copied to the GPU (a few MB per step). | 0 |
| Gradients of the trained weights, bf16 | 4.1 GiB |
| 8-bit AdamW state (two moments, 1 byte each) | 4.1 GiB |
| Activations: gradient checkpointing for the text decoder layers **and the audio encoder layers** (transformers only does the text decoder; the script adds the audio layers) | 2–3 GiB |

Two more details:

- The loss is computed **only on the transcript tokens**. The model's normal forward pass builds
  logits for every position over the 262k-token vocabulary. For a batch of four 30 s clips that is
  about 900 positions × 4 × 262k values, several GB, almost all of them for audio positions that are
  never scored (`TranscriptLossTrainer`).
- **Stochastic rounding.** The weights stay in bf16, which only has about 3 significant digits. A typical
  update at lr 1e-5 is smaller than the rounding step and would be lost. The optimizer rounds randomly
  up or down in proportion, so the updates add up correctly on average.

Smoke-test result for reference: `--max-steps 35 --max-train 2000` (560 clips seen) already gave WER
norm 0.44 on `du_test600`. The pipeline was checked end to end: training, both dev evaluations, saving,
resuming from a checkpoint, and evaluation in bf16 and 4-bit.

### Dev sets and checkpoints

Every 1,000 steps the loss is computed on two dev sets (both logged):

- `eval_du_loss`: the 398 Digital Umuganda dev clips used since iteration 03 (`splits/dev.json`)
- `eval_cv_loss`: 300 random Common Voice dev clips

The best checkpoint by `eval_du_loss` is the one saved as `runs/<RUN>/model`. Training stops early if
`eval_du_loss` has not improved for 5 evaluations.

Harmless messages in the log:

- `early stopping required metric_for_best_model, but did not find eval_du_loss`: printed after the CV
  dev evaluation, which doesn't report the DU loss. Early stopping uses the DU evaluation.
- `missing keys in the checkpoint model loaded: ['lm_head.weight']`: the output layer shares its weights
  with the token embeddings, so it is not stored separately.

## Evaluation (`evaluate.py`)

Same test sets, references and decoding as model v1, so the numbers are directly comparable:

| Set | Clips | |
|---|---|---|
| `du_test_balanced` | 1,342 | Digital Umuganda, up to 300 per domain (iteration 03's main test set) |
| `du_test600` | 599 | iteration 02's test set |
| `cv_test` | 2,000 | random Common Voice test clips; their speakers are never in training |

Decoding is greedy with repetition penalty 1.05. Each set writes `results/<tag>/<set>/metrics.json`
(overall and per domain, gender and age) and `predictions.jsonl` (every reference/hypothesis pair).
Metrics (`metrics.py`): **WER norm** and **CER norm** (lower-case, no punctuation: are the words right),
**WER raw** (as displayed: casing and punctuation count), **punct F1** (punctuation on correctly
recognized words) and **loops** (runaway outputs).

`evaluate.py` also takes a LoRA adapter folder, so any earlier model can be scored on the same sets:

```bash
python evaluate.py \
    --model ../06_kinyarwanda_asr_iteration_04_cleaning/runs/v1_r64/lora --tag v1_r64
```

`compare.py` prints one table per test set with every model evaluated here and in iteration 04. The
baseline to beat (iteration 03, LoRA):

| Set | WER norm | WER raw | CER norm | punct F1 |
|---|---|---|---|---|
| du_test_balanced | 0.1079 | 0.1787 | 0.0302 | 0.6737 |
| du_test600 | 0.0959 | 0.1674 | 0.0266 | 0.6733 |
| cv_test | 0.4865 | 0.5320 | 0.2015 | 0.8178 |

## Release on Hugging Face (`release/`)

`release/gemma-4-E2B-kinyarwanda-asr/` is the model repo, ready to upload:

- the weights, config, tokenizer, processor and chat template of `runs/ft_v1/model`, as **hard links**
  (no second 10 GB copy; deleting one of the two folders leaves the other intact). `training_args.bin`
  is left out.
- `generation_config.json` set to the decoding used in every evaluation: greedy, repetition penalty
  1.05. The base model's default samples (temperature 1, top-k 64), which is wrong for transcription.
- `README.md`: the model card (usage with plain transformers, results, training, limitations, licence
  and credits).

Checks before upload:

```bash
PY=python
$PY release/test_release.py --audio path/to/audio.mp3
$PY release/upload_model.py --dry-run
```

`test_release.py` loads the folder the way a Hub user would, with plain transformers
(`AutoModelForMultimodalLM`) or, with `--backend unsloth`, Unsloth 4-bit. It transcribes clips from
`du_test_balanced` and `cv_test` and prints WER, speed (× real time) and peak GPU memory and RAM.
`--device cpu` tests a computer without a GPU (run it with `CUDA_VISIBLE_DEVICES=""`). Results, logged
in `logs/test_release_*.log`, are in the card's "Hardware and speed" table:

| Setup | WER norm DU / CV (64 clips) | GPU memory | RAM | Speed, batch 8 |
|---|---|---|---|---|
| GPU, transformers bf16 | 0.092 / 0.245 (evaluate.py: 0.093 / 0.241) | 10.4 GiB | 11 GiB | 50–54× |
| GPU, Unsloth 4-bit | 0.096 / 0.277 (evaluate.py: 0.096 / 0.252) | 7.7 GiB | 11 GiB | 54–93× |
| CPU, bf16 (16 clips, batch 4) | 0.098 / 0.140 | – | 7 GiB | 3.3–3.5× |
| CPU, float32 (16 clips, batch 4) | 0.094 / 0.147 | – | 30 GiB | 1.3–1.4× |

Both code examples in the card (transformers, Unsloth) were also run as written.

Upload (log in first with `hf auth login`; the repo is created **private**):

```bash
$PY release/upload_model.py                       # → almugabo/gemma-4-E2B-kinyarwanda-asr
```

The card links to the dataset `almugabo/kinyarwanda_asr_clean_v1`, so make the dataset public no later
than the model.

## Files

| File | |
|---|---|
| `run_full_ft.sh` | runs everything: training → evaluation (bf16, 4-bit) → comparison |
| `train_full_ft.py` | full fine-tune: data selection, memory setup, transcript-only loss, Trainer |
| `evaluate.py` | test-set evaluation of a full model or a LoRA adapter |
| `compare.py` | results table across iterations |
| `release/` | Hugging Face model repo (`gemma-4-E2B-kinyarwanda-asr/`), `test_release.py`, `upload_model.py` |
| `common.py` | dataset location, prompt, audio decoding (shared by all scripts) |
| `augment.py` | training-time augmentation: speed, gain, noise, telephone band (copied from iteration 03) |
| `metrics.py` | WER/CER (raw and normalized), punctuation F1, casing errors (copied from iteration 03) |
| `splits/` | Digital Umuganda ids of the dev set and the two DU test sets (as in the dataset's `build/`) |
| `requirements.txt` | library versions this was run with |

To run this anywhere else: create a venv with `pip install -r requirements.txt` (Python 3.12, a CUDA
GPU with 24 GB), then run `PY=.venv/bin/python bash run_full_ft.sh`. The dataset is downloaded from
Hugging Face on the first run (75 GB) unless `KIN_RELEASE` points to a local copy.
