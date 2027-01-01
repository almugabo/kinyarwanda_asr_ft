---
license: cc-by-4.0
language:
- rw
task_categories:
- automatic-speech-recognition
pretty_name: Kinyarwanda ASR clean v1
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train/*.parquet
  - split: dev
    path: data/dev/*.parquet
  - split: test
    path: data/test/*.parquet
  - split: heldout
    path: data/heldout/*.parquet
---

# Kinyarwanda ASR clean v1

{{N_CLIPS}} Kinyarwanda speech clips ({{N_HOURS}} h, 16 kHz mono FLAC), each with a **punctuated and
capitalized** transcript. The clips come from two public datasets, which were cleaned and combined; every
clip records where it came from. It was built to fine-tune speech recognition models that output
readable text (punctuation and capitals), not just lower-case words.

## Sources and licence

This dataset is released under **CC BY 4.0**. It combines:

1. **Digital Umuganda ASR (Track B)**: about 1,000 h of Kinyarwanda speech describing images in five
   domains (health, education, government, financial services, agriculture). The original creator is
   **Digital Umuganda**; the version used here is the Hugging Face re-upload
   [`badrex/kinyarwanda-speech-1000h`](https://huggingface.co/datasets/badrex/kinyarwanda-speech-1000h)
   (CC BY 4.0). Cleaning and selection for this release by **{{AUTHOR}}**.
2. **Mozilla Common Voice 28.0, Kinyarwanda (`rw`)**, from the
   [Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmxnx240r00fz07o01edfcqie),
   released under CC0. **Condition of use: you must not try to identify the speakers.** This condition
   applies to every Common Voice clip in this dataset (`source = common_voice_28.0_rw`).

When you use this dataset, please credit Digital Umuganda, Mozilla Common Voice and this release.

## Splits

{{SPLIT_TABLE}}

- **Digital Umuganda**: `train` is the original train split. The original validation split is divided
  into `test` (1,950 clips: a set balanced over the five domains plus a 600-clip set used in earlier
  experiments) and `dev` (the rest). The original test split has no transcripts and is not included.
- **Common Voice**: the official `test` and `dev` splits are kept. All other clips go to `train`, except
  clips by speakers who also appear in CV test or dev; those go to `heldout`, so no test speaker is heard
  in training. `heldout` can be used for extra evaluation, or for training if you don't evaluate on
  the CV test/dev sets.

## Columns

| Column | |
|---|---|
| `id` | `du_<audio_id>` or `cv_<clip number>` |
| `source`, `source_id`, `source_split` | provenance: original dataset, its clip id, its split |
| `audio` | 16 kHz mono FLAC (`{"bytes", "path"}`; loads with `datasets.Audio`) |
| `duration` | seconds |
| `text` | cleaned transcript (the original is in the source dataset under `source_id`) |
| `speaker_id` | Common Voice only: first 16 characters of the CV speaker hash; empty for Digital Umuganda |
| `gender`, `age` | as published by the source |
| `domain` | Digital Umuganda category; empty for Common Voice |
| `split` | split in this dataset |

## How it was cleaned

1. **Common Voice selection.** Of 1,439,307 validated clips (2,034 h) only complete sentences were kept:
   starting with a capital, ending with `.`, `?`, `!` or a closing quote, without digits, tags, reported
   problems or an implausible speaking rate. Most CV prompts are lower-case fragments without punctuation,
   which would teach a model to drop punctuation.
2. **Rule-based text fixes**, applied to both sources ({{N_RULES}} kept clips changed): full-width
   punctuation and curly quotes/apostrophes to plain ASCII, `…` to `...`, spaces around punctuation,
   `y' umukara` to `y'umukara`, first letter capitalized, final `.` added when missing, `?.` to `?`.
3. **Rule-based rejects**: empty transcripts, tags or symbols, fewer than 5 or more than 25 characters per
   second of audio (partial or impossible transcripts), and (DU only) a long transcript repeated on 3 or
   more clips.
4. **Model-based rejects** (train and heldout only, so dev/test are not biased towards easy clips): every
   clip was scored by two fine-tuned models; the clips with the highest loss were dropped (top 2% of
   Digital Umuganda, top 5% of Common Voice). A manual check showed these are mostly wrong or partial
   labels and very noisy recordings, but also some correct clips with names or foreign words.
5. **Human review** of a few hundred clips (random and suspicious); corrected texts replace the label.

Every dropped clip is listed in `excluded.parquet` (ids, duration and reason; no audio):

{{EXCLUDED_TABLE}}

## Known limitations

- Digital Umuganda is read and prompted speech describing images; Common Voice is read sentences. There is
  almost no conversational, broadcast or telephone speech.
- Spelling is not standardized between the two sources (e.g. loanwords written in several ways).
- Punctuation style differs between annotators; long DU transcripts sometimes lack internal commas.
- A few speakers recorded a large share of Common Voice; no per-speaker cap is applied in the release.
- Model-based filtering removes some correct but difficult clips, so names and foreign words are
  slightly under-represented.

## Build

`build/` is a snapshot of the code this release was built with (it will also be published as a code
repository). `bash build/scripts/build_dataset.sh` rebuilds the release from the two original downloads,
without any model: the scripts are in `build/dataset/`, the DU test-set ids in `build/dataset/splits/`,
the ids dropped by the model-based filter in `build/decisions/drop_du.txt` and `drop_cv.txt`, and the
human review answers in `build/decisions/review_answers.tsv`. See `build/config.py` for where it
expects the downloads.
