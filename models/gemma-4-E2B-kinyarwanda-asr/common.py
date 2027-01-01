"""
Shared settings and helpers for iteration 05 (full fine-tune).

The prompt is IDENTICAL to iterations 02-04, so the models stay interchangeable with the kinyasr app.

Where the dataset comes from (first match wins):
  KIN_RELEASE=/path/to/release     a local copy of kinyarwanda_asr_clean_v1 (folder with data/<split>/*.parquet)
  KIN_DATASET=almugabo/kinyarwanda_asr_clean_v1
                                   the Hugging Face dataset (downloaded once into the HF cache, about 75 GB)
Default: the local release built in iteration 04, if it exists, else the Hugging Face dataset.
"""
import io
import os
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
LOCAL_RELEASE = HERE.parents[1] / "data" / "release"  # optional local copy; else set KIN_RELEASE or use the Hub
HF_DATASET = os.environ.get("KIN_DATASET", "almugabo/kinyarwanda_asr_clean_v1")
RELEASE = Path(os.environ["KIN_RELEASE"]) if "KIN_RELEASE" in os.environ else (
    LOCAL_RELEASE if LOCAL_RELEASE.is_dir() else None)
# Arrow cache that `datasets` builds from the parquet files (about 75 GB); put it on a disk with room
HF_CACHE_DIR = os.environ.get("KIN_HF_CACHE", str(RELEASE.parent / "hf_cache_release") if RELEASE else None)
SPLITS_DIR = HERE.parents[1] / "dataset" / "splits"

BASE_MODEL = "unsloth/gemma-4-E2B-it"
DU_SOURCE = "digital_umuganda_track_b"
TARGET_SR = 16000
MAX_AUDIO_SECONDS = 30
INSTRUCTION = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."


def load_splits(*splits):
    """{split: Dataset} with the audio left as FLAC bytes (decoded per batch by decode_audio)."""
    from datasets import Audio, load_dataset
    if RELEASE is not None:
        files = {s: str(RELEASE / "data" / s / "*.parquet") for s in splits}
        ds = load_dataset("parquet", data_files=files, cache_dir=HF_CACHE_DIR)
    else:
        ds = load_dataset(HF_DATASET, split=None, cache_dir=HF_CACHE_DIR)
    return {s: ds[s].cast_column("audio", Audio(decode=False)) for s in splits}


def decode_audio(audio_field) -> np.ndarray:
    """WAV or FLAC bytes -> float32 mono at 16 kHz."""
    audio, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import soxr
        audio = soxr.resample(audio, sr, TARGET_SR)
    return audio


def build_messages(audio: np.ndarray, transcription: str | None = None):
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": audio},
        {"type": "text", "text": INSTRUCTION},
    ]}]
    if transcription is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": transcription.strip()}]})
    return messages
