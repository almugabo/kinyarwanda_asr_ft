"""Shared settings and helpers for iteration 06 (full ASR fine-tune from CPT base).

Mirrors iteration 05 (`07_kinyarwanda_asr_iteration_05_full_finetune`) identically
for a controlled A/B comparison against `almugabo/gemma-4-E2B-kinyarwanda-asr`.

Key difference:
  Starts from the compacted (64k `▁` Metaspace) + Kinyarwanda-CPT'd BF16 base model:
    gemma4-e2b-3b-kinyarwanda-cpt-v1 (3.04B total / 1.99B effective text)
  Because that base checkpoint has no `chat_template.jinja`, `load_processor()`
  attaches iteration 05's exact `chat_template.jinja` so `apply_chat_template(...)`
  and completion-only masking match iteration 05 verbatim.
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
    LOCAL_RELEASE if LOCAL_RELEASE.is_dir() else None
)
HF_CACHE_DIR = os.environ.get("KIN_HF_CACHE", str(RELEASE.parent / "hf_cache_release") if RELEASE else None)
SPLITS_DIR = HERE.parents[1] / "dataset" / "splits"

BASE_MODEL = os.environ.get(
    "KIN_BASE_MODEL",
    "almugabo/gemma4-e2b-3b-kinyarwanda-cpt-v1",
)
CHAT_TEMPLATE_PATH = HERE / "chat_template.jinja"

DU_SOURCE = "digital_umuganda_track_b"
TARGET_SR = 16000
MAX_AUDIO_SECONDS = 30
INSTRUCTION = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."


def load_processor(model_path: str | Path = BASE_MODEL):
    """Load Gemma 4 processor and ensure iteration 05's exact chat template is attached."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_path))
    template_text = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    if not getattr(processor, "chat_template", None):
        processor.chat_template = template_text
    if hasattr(processor, "tokenizer") and not getattr(processor.tokenizer, "chat_template", None):
        processor.tokenizer.chat_template = template_text
    return processor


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
