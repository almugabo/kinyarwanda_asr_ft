"""
All paths in one place. Everything lives under KIN_DATA_ROOT (default: ./data in this repo);
each location can also be set on its own with the environment variable next to it.

    data/
      downloads/kinyarwanda-speech-1000h/data/*.parquet    Digital Umuganda (KIN_DU_DIR)
      downloads/<CV_RELEASE>-rw.tar.gz                     Common Voice archive (KIN_CV_ARCHIVE)
      work/commonvoice/                                    Common Voice working files (KIN_CV_WORK)
        meta/<CV_RELEASE>/rw/*.tsv                           metadata extracted from the archive
        selected.tsv, members.txt, selection.json            select_commonvoice.py
        raw/<CV_RELEASE>/rw/clips/*.mp3                      the selected clips, extracted
        data/part-*.parquet                                  convert_commonvoice.py (16 kHz FLAC)
      work/scores, work/transcripts, work/review           quality/ (model scores, review sheets)
      release/                                             the dataset (KIN_RELEASE)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("KIN_DATA_ROOT", REPO / "data"))

CV_RELEASE = "cv-corpus-28.0-2026-12-04"

DU_DIR = Path(os.environ.get("KIN_DU_DIR", DATA_ROOT / "downloads" / "kinyarwanda-speech-1000h" / "data"))
CV_ARCHIVE = Path(os.environ.get("KIN_CV_ARCHIVE", DATA_ROOT / "downloads" / f"{CV_RELEASE}-rw.tar.gz"))
WORK_DIR = DATA_ROOT / "work"
CV_WORK = Path(os.environ.get("KIN_CV_WORK", WORK_DIR / "commonvoice"))
CV_META_DIR = Path(os.environ.get("KIN_CV_META", CV_WORK / "meta" / CV_RELEASE / "rw"))
CV_CLIPS_DIR = CV_WORK / "raw" / CV_RELEASE / "rw" / "clips"
CV_DATA_DIR = CV_WORK / "data"
RELEASE_DIR = Path(os.environ.get("KIN_RELEASE", DATA_ROOT / "release"))

SCORES_DIR = WORK_DIR / "scores"
TRANSCRIPTS_DIR = WORK_DIR / "transcripts"
REVIEW_DIR = WORK_DIR / "review"
HF_CACHE_DIR = Path(os.environ.get("KIN_HF_CACHE", WORK_DIR / "hf_cache"))

DECISIONS_DIR = REPO / "decisions"
SPLITS_DIR = REPO / "dataset" / "splits"

TARGET_SR = 16000
MAX_AUDIO_SECONDS = 30
