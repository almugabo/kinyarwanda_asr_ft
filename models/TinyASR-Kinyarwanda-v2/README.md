# TinyASR-Kinyarwanda-v2

Scripts, model card (`MODEL_CARD.md`), SVG architecture diagrams (`assets/`), and evaluation `metrics.json` files for **[`almugabo/TinyASR-Kinyarwanda-v2`](https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2)**.

`v2` keeps the exact same training audio (`almugabo/kinyarwanda_asr_clean_v1`, 1,390 h) and Zapformer v10 `zapformer_c6` recipe as `TinyASR-Kinyarwanda-v1`, and makes two clean improvements:

1. **Native Kinyarwanda SentencePiece BPE tokenizer (`rw`, 1,024 ASCII pieces)** trained on `almugabo/kinyarwanda-cpt-v1` (`train`) + ASR training transcripts — cutting pieces per word by **40–46%** (`4.38 → 2.36` on DU, `4.33 → 2.54` on CV) and nearly doubling the 6-token stateless decoder's word context (`1.37 → 2.54` words).
2. **Single-language `rw` vocabulary (`1,056` tokens vs. `2,080` in `v1`)** with a surgical warm-start from `v1` (`exp/full_3pass/avg.pt`), preserving the trained Zapformer encoder (60.51M params) and initializing each new `rw` token row as the norm-matched average of its `v1` `sq` sub-pieces.

## Results

| Run | Size | DU WER norm | DU raw | DU CER | CV WER norm | CV raw | CV CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pilot_v2_int4` (2k steps, 200 clips, no QAT) | 35.8 MB | 0.1025 | 0.1760 | 0.0280 | 0.3224 | 0.3702 | 0.1287 |
| `full_v2_1pass_int4` (18k + QAT) | 35.8 MB | 0.0807 | 0.1496 | 0.0222 | 0.2592 | 0.3084 | 0.1023 |
| `full_v2_2pass_int4` (36k + QAT) | 35.8 MB | 0.0783 | 0.1470 | 0.0213 | 0.2441 | 0.2926 | 0.0957 |
| **`full_v2_3pass_int4` (54k + QAT, released)** | **35.8 MB** | **0.0776** | **0.1471** | **0.0210** | **0.2284** | **0.2782** | **0.0891** |

*(DU = `du_test_balanced` 1,342 clips, CV = `cv_test` 2,000 clips; `v1` 3-pass scored DU `0.0812` / CV `0.2483`.)*

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `build_tokenizer.py` | Downloads/reads `almugabo/kinyarwanda-cpt-v1` (`train`) + ASR train transcripts, folds accents to ASCII, trains a 1,024-piece `rw` SentencePiece BPE model (`v5tok`-compatible), and benchmarks it side-by-side against `v1`'s `sq` tokenizer on held-out sets |
| `build_v2_init.py` | Surgically warm-starts a 1,056-token `rw` checkpoint from `v1`'s `exp/full_3pass/avg.pt` (exact copy of encoder/conv/duration weights, `lang_embed`/`lang_dec` slot `1 → 0`, norm-matched mean of `sq` sub-pieces for each new `rw` token) |
| `prepare_v2_cuts.py` | Rewrites Lhotse cut manifests with `language="rw"` and ASCII label normalization, verifying `0` `<unk>` tokens through `v5tok.Tokenizer` |
| `run_pilot_v2.sh` | Fast 2,000-step pilot (`1,000 → 3,000`), checkpoint average, INT4 `TZF7` export |
| `run_full_v2.sh` | Resumable, extendable full pipeline (float train → soup last 4 → 1,500 QAT steps → INT4 export → full DU/CV eval) with automatic Trackio monitoring |
| `trackio_watcher.py` | Decoupled sidecar that tails float/QAT logs, GPU telemetry, and final `metrics.json` into Hugging Face Trackio |
| `evaluate_v2.py` | Scores exported `.tzf.gz` models on CPU with the real Rust `tinyasr` runtime (`--lang rw`) and `metrics.py` |

## Reproduction Outline

These scripts reuse the Python environments (`.venv`, `.venv-runtime`), patched vendor trees (`vendor/tinyasr`, `vendor/icefall`), and prepared audio/cuts from `models/TinyASR-Kinyarwanda-v1/` (without modifying `v1`). Note that the script paths assume the original local sibling-directory layout (`09_kinyarwanda_asr_iteration_07_tinyasr/` and `v2/`), so adjust `V1_ROOT` / `CPT_TRAIN` paths if running from a different directory layout.

```bash
# 1. Build & benchmark the native rw tokenizer
python v2/scripts/build_tokenizer.py

# 2. Warm-start the 1,056-token v2 checkpoint from v1 avg.pt
python v2/scripts/build_v2_init.py

# 3. Rewrite Lhotse cuts with language="rw" and verify 0 <unk>
python v2/scripts/prepare_v2_cuts.py

# 4. Run 3 resumable passes (each extends from the previous pre-cooldown checkpoint)
bash v2/scripts/run_full_v2.sh
NAME=full_v2_2pass START_DEFAULT=16500 FROM=v2/exp/full_v2_1pass/checkpoint-16500.pt END=37000 \
  bash v2/scripts/run_full_v2.sh
NAME=full_v2_3pass START_DEFAULT=34500 FROM=v2/exp/full_v2_2pass/checkpoint-34500.pt END=55000 \
  bash v2/scripts/run_full_v2.sh
```
