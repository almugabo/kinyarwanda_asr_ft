# kinyarwanda_asr_ft

Code for **kinyarwanda_asr_clean_v1**, a Kinyarwanda speech recognition dataset with **punctuated and
capitalized** transcripts: 503,063 clips, 1,478 h, 16 kHz FLAC, CC BY 4.0. It combines two public datasets,
cleaned and with provenance on every clip:

| Source | Licence | Kept |
|---|---|---|
| Digital Umuganda ASR Track B (via [`badrex/kinyarwanda-speech-1000h`](https://huggingface.co/datasets/badrex/kinyarwanda-speech-1000h)) | CC BY 4.0 | 185,403 clips, 1,009 h |
| Mozilla Common Voice 28.0 `rw` ([Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmxnx240r00fz07o01edfcqie)) | CC0, **don't try to identify the speakers** | 317,660 clips, 469 h |

The dataset card (`dataset/CARD.md`) describes the splits, columns, cleaning and known limitations.

## Models trained on it (`models/`)

Each folder holds the training, evaluation and upload scripts for one released model, its model card
(`MODEL_CARD.md`) and the `metrics.json` of every evaluation. Weights, checkpoints and logs are not in git.

| Folder / Hugging Face model | What it is | DU WER norm | CV WER norm |
|---|---|---|---|
| [`gemma-4-E2B-kinyarwanda-asr`](https://huggingface.co/almugabo/gemma-4-E2B-kinyarwanda-asr) | full fine-tune of Gemma 4 E2B | 0.093 | 0.241 |
| [`gemma4-e2b-3b-kinyarwanda-cpt-asr-v1`](https://huggingface.co/almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1) | same recipe, starting from the Kinyarwanda-CPT base ([kinyarwanda_llm_ft](https://github.com/almugabo/kinyarwanda_llm_ft)) | 0.087 | 0.205 |
| [`TinyASR-Kinyarwanda-v1`](https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v1) | 66M-parameter INT4 TinyASR, runs on CPU | 0.081 | 0.248 |
| [`TinyASR-Kinyarwanda-v2`](https://huggingface.co/almugabo/TinyASR-Kinyarwanda-v2) | 64M-parameter INT4 TinyASR with native `rw` BPE tokenizer (1,056 vocab), warm-started from `v1` | **0.078** | **0.228** |

DU = `du_test_balanced` (1,342 clips), CV = `cv_test` (2,000 clips); the clip ids are in
`dataset/splits/test_scored_ids.json` and all scores come from `quality/metrics.py` (same file as each model's `metrics.py`).
`python models/gemma-4-E2B-kinyarwanda-asr/compare.py` prints the full table for every model.

The Gemma folders read the dataset from the Hub (`almugabo/kinyarwanda_asr_clean_v1`) unless `KIN_RELEASE`
points to a local copy; set `PY` to your Python before `run_full_ft.sh`. TinyASR setup is in its README.

## Rebuild the dataset

You need Python 3.12, about 400 GB of disk and a multi-core CPU; with 20 cores it takes about an hour
plus the downloads. No GPU or model is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. Digital Umuganda downloads automatically (Hugging Face, about 110 GB).
2. Common Voice needs an account: download *Common Voice Scripted Speech 28.0 - Kinyarwanda* from the
   Mozilla Data Collective, accept its terms, and save the archive as
   `data/downloads/cv-corpus-28.0-2026-12-04-rw.tar.gz` (about 58 GB).
3. Run:

```bash
AUTHOR="Your Name" bash scripts/build_dataset.sh
```

The release is written to `data/release/`. All paths are in `config.py`; set `KIN_DATA_ROOT` to put
everything on another disk, or `KIN_DU_DIR` / `KIN_CV_ARCHIVE` to use downloads you already have.
Every step skips work already done, so an interrupted run continues where it stopped.

### What the build does

| Step | Script | |
|---|---|---|
| select | `dataset/select_commonvoice.py` | keeps the validated Common Voice clips that are complete sentences (capital start, final punctuation, no tags, plausible speaking rate); 23% of them |
| convert | `dataset/convert_commonvoice.py` | MP3 → 16 kHz mono FLAC; splits by speaker so CV test/dev speakers are never in train |
| build | `dataset/build_dataset.py` | text fixes and rule-based rejects (`dataset/clean.py`), the model-based drops and human review answers from `decisions/`, DU WAV → FLAC, Parquet shards, `excluded.parquet`, dataset card |

## How the cleaning decisions were made

`decisions/` holds everything the build needs besides the downloads:

- `drop_du.txt`, `drop_cv.txt`: clips dropped because two fine-tuned Gemma 4 E2B models found their
  transcript very unlikely (top 2% of Digital Umuganda and top 5% of Common Voice by loss; train only).
  The thresholds are in `decisions.json`.
- `review_answers.tsv`: answers from a manual review of 300 random and suspicious clips (`ok`,
  `fix: <text>`, `punct`, `drop`).

`quality/` has the scripts that produced them. They need a GPU and a fine-tuned model
(`pip install -r requirements-quality.txt`):

| Script | |
|---|---|
| `score_clips.py` | loss of each transcript under a model (forward pass only) |
| `make_drop_lists.py` | drop lists from the scores and `decisions.json` |
| `make_review.py` | review sheets: random and per score band, with audio and the model's transcript |
| `export_reviews.py` | review answers → `decisions/review_answers.tsv` |
| `transcribe_clips.py`, `plot_scores.py` | transcripts and the score distribution chart used to pick the thresholds |

## Licence

Code: MIT (`LICENSE`), except `models/TinyASR-Kinyarwanda-v1/patches/`, which modify icefall (Apache-2.0) and TinyASR (see its licence).
Model weights keep the licences of their base models (Gemma terms, TinyASR). Dataset: CC BY 4.0, crediting Digital Umuganda (original creator of Track B),
Mozilla Common Voice and this release; Common Voice clips also carry the condition that you must not
try to identify the speakers.
