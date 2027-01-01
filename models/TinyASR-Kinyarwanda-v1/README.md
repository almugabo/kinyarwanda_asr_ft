# TinyASR-Kinyarwanda-v1

Model: https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v1 · model card: [MODEL_CARD.md](MODEL_CARD.md)

## Setup

```bash
cd models/TinyASR-Kinyarwanda-v1
bash scripts/setup_vendor.sh            # icefall @ b7d623a + TinyASR training code @ 0b8ad96, with patches/
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-train.txt
python3.12 -m venv .venv-runtime && .venv-runtime/bin/pip install -r requirements-runtime.txt
export KIN_RELEASE=/path/to/kinyarwanda_asr_clean_v1   # local copy of the dataset (folder with data/<split>/)
```

The released model is the three-pass run: pilot (`run_pilot.sh`) → full run (`run_full.sh`, END 19000) →
`NAME=full_3pass FROM=exp/full/checkpoint-16500.pt END=55000 bash run_full.sh`. Test clips are listed in
`../../dataset/splits/test_scored_ids.json`; scores use `../../quality/metrics.py`.

## Lab notes

Fine-tune of Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (66M parameters, INT4) to Kinyarwanda.
Three runs on 2026-12-30/31, RTX 4090, data `kinyarwanda_asr_clean_v1`:
- **Three passes**: the full run continued from step 16,500 to 55,000, 3 h 20 min more.
- **Full run (one pass)**: 1,390 h (948 h DU, 442 h CV), one pass (18,000 steps) starting from the pilot model, 1 h 40 min in total.
- **Pilot**: 116 h, 42 min in total.

**Model: `exports/rw_full_3pass_int4.tzf.gz` (36.8 MB). Always use language `sq`**, the slot Kinyarwanda was trained in.

```bash
.venv-runtime/bin/tinyasr transcribe audio.mp3 --model exports/rw_full_3pass_int4.tzf.gz \
  --vad vendor/tinyasr/models/silero_vad.onnx.gz --offline --language sq --threads 4
```

## Results (same clips and `metrics.py` as iterations 05/06)

| Model | Size | DU WER norm | DU WER raw | DU CER | CV WER norm | CV WER raw |
|---|---|---|---|---|---|---|
| TinyASR `ro-sq`, untouched (first 200 clips per set) | 37 MB | 1.001 | 1.002 | 0.918 | 1.012 | 1.016 |
| **TinyASR three passes** | **37 MB** | **0.081** | 0.151 | 0.022 | **0.248** | 0.300 |
| TinyASR one pass | 37 MB | 0.093 | 0.164 | 0.025 | 0.295 | 0.346 |
| TinyASR pilot | 37 MB | 0.129 | 0.201 | 0.035 | 0.432 | 0.475 |
| TinyASR pilot, averaged float model exported without INT4-aware training | 37 MB | 0.135 | 0.206 | 0.036 | 0.451 | 0.495 |
| Gemma 4 E2B, iteration 06 | ~GBs, GPU | 0.086 | 0.158 | 0.024 | 0.205 | 0.249 |

DU = `du_test_balanced` (1,342 clips), CV = `cv_test` (2,000 clips). TinyASR was scored on CPU with the real runtime.

CPU, measured on the pilot model (same architecture and size; Ryzen 9 7900, pinned cores; other processes were still winding down):

| Cores | 30 DU clips | 120 s radio | Peak RAM |
|---|---|---|---|
| 1 | 27x real time | 26x | 143 MB |
| 2 | 43x | 40x | 175 MB |
| 4 | 62x | 57x | 220 MB |

Caveats
- Common Voice is still the weak side: 60 of 2,000 test clips lose over 30% of their words
  (one pass: 100, Gemma: 20), 8 come out empty.
- DU: the lead over Gemma is within noise (95% bootstrap interval of the WER difference: -1.4 to +0.0 points).
- 1,068 of the 2,000 CV test sentences also occur in the full training text, read by other speakers (no test speaker is in
  training). On the 932 unseen sentences: three passes 0.256, one pass 0.305, pilot 0.440, Gemma 0.225.
- No DU test sentence is in the training text. DU has no speaker IDs, so speaker overlap there cannot be checked.
- The radio clip has no checked reference; its transcript is readable but has clear errors (names, word boundaries).

## Release on Hugging Face (`release/`): TinyASR-Kinyarwanda-v1

`release/TinyASR-Kinyarwanda-v1/` is the model repo, ready to upload:

- `TinyASR-Kinyarwanda-v1.tzf.gz`: `exports/rw_full_3pass_int4.tzf.gz` (hard link, same file).
- `silero_vad.onnx.gz` + `LICENSE-SILERO`: the VAD from the base repo (Silero v6.3, MIT), so the repo works offline on its own.
- `checkpoints/float32/`: `exp/full_3pass/avg.pt` (before INT4-aware training) as `model.safetensors`, with the
  unchanged `config.json`, `tokens.json` and tokenizer of `ro-sq`. Same 574 tensor names and shapes as the base
  checkpoint, so the upstream training scripts take it as `--init`.
- `README.md`: the model card.

Checks (`logs/test_release_*.log`):

```bash
.venv-runtime/bin/python release/test_release.py                                   # 200 clips per set
taskset -c 0-3 .venv-runtime/bin/python release/test_release.py --threads 4 --n 100   # speed on 4 cores
.venv-runtime/bin/python release/test_release.py --language auto                   # no language given
.venv-runtime/bin/python release/test_streaming.py .                               # streaming vs whole file
.venv/bin/python release/upload_model.py --dry-run
```

- `test_release.py` uses only the PyPI `tinyasr` package and the release files: 200 clips, DU 0.086 / CV 0.272 WER norm.
  1 / 2 / 4 pinned cores: 27–32x / 42–48x / 60–68x real time, 150 / 195 / 220 MB peak RAM.
- Without `language`: same DU, CV 0.282, and slower (16–20x on one core). The card says to always pass `sq`.
- Streaming (50 clips per set): DU 0.063 vs 0.064 whole file, CV 0.256 vs 0.234.
- The float32 checkpoint exported straight to INT4 (no INT4-aware steps) works: DU 0.077 vs 0.074 on 100 clips.
- The card's Python and command-line examples were run as written.

Upload (log in first with `hf auth login`; the repo is created **private**):

```bash
.venv/bin/python release/upload_model.py          # → almugabo/TinyASR-Kinyarwanda-v1
```

## Full run: start, resume, extend

```bash
.venv/bin/python scripts/prepare_data.py --full   # then prepare_cuts.py for full_du and full_cv, as below
setsid nohup bash run_full.sh >> logs/run_full.log 2>&1 &     # same command starts, or resumes after a crash
./watch_loss.sh logs/full_float.log
```

A resume restores model, optimizer, learning rate and data position from the last complete checkpoint (every 500 steps).
Tested by killing a short run and by planting a damaged checkpoint. The clip order after a resume is close to, not
identical to, an uninterrupted run.

More passes, from before the learning-rate cooldown (this example is the three-pass run: about 3 h 20 min, about 80 GB of checkpoints):

```bash
NAME=full_3pass FROM=exp/full/checkpoint-16500.pt END=55000 setsid nohup bash run_full.sh >> logs/run_full_3pass.log 2>&1 &
```

To go beyond three passes: `FROM=exp/full_3pass/checkpoint-52500.pt`, a new `NAME`, and `END` 18,000 higher per pass. Keep that checkpoint.

## Rerun the pilot

```bash
.venv/bin/python scripts/prepare_data.py          # needs KIN_RELEASE (local copy of the dataset)
. ./env.sh; for n in train_du train_cv valid; do $PY $TRAIN/prepare_cuts.py --input data/$n.jsonl --lang sq \
  --out-cuts data/cuts/$n.jsonl.gz --min-duration 1 --max-duration 30; done
bash run_pilot.sh > logs/run_pilot.log 2>&1       # train, average, INT4-aware training, export, score
./watch_loss.sh                                   # follow the loss
```

`exp/pilot` and `exp/pilot_qat` must not exist: `run_pilot.sh` does not resume. `data/mix.json` sets the DU/CV mix (0.6/0.4).

## Setup choices

- **Start model `ro-sq`**: newer Zapformer architecture, original float32 weights available, Latin script.
- **Tokenizer unchanged, `sq` slot**: 4.4 pieces per Kinyarwanda word (4.6 with `ro`), covers everything but rare symbols.
- **Labels**: `;` becomes `,`; quotes and brackets are removed (`"` is TinyASR's end-of-utterance token).
- **Batch 300 s** (21.3 GB peak; 450 s runs out of memory), speed change 0.9/1.1 on half the clips, SpecAugment.
- 6,000 float steps (0.31 s each), average of the last 4 checkpoints, 1,500 INT4-aware steps.

## Fixes to the published code (`patches/`)

1. `train/model_io.py`: `load_model_state`, which the exporter imports, is missing upstream. Added. Check: re-exporting the
   stock float model gives all 570 tensors identical to the shipped `ro-sq.tzf.gz`.
2. TDT loss kernel: `min`/`max` replaced with `if` (numba 0.68).
3. icefall checkpointing: tolerate a lhotse sampler that cannot be serialised.
4. `import os` in `export_tzf.py`; `weights_only=False` when averaging our own checkpoints; validation every 500 steps.
5. Resume (`run.py --resume`): continues each data source after the clips already seen; no learning-rate jump.
6. `env.sh`: k2 and numba find CUDA libraries inside the venv (`nvidia-cuda-nvcc-cu12`, `vendor/lib/libcudart.so`). No system change.

`.venv-runtime` uses `tinyasr` from PyPI, an independent Python binding (GPL-3.0) to the Apache-2.0 TinyASR engine.
