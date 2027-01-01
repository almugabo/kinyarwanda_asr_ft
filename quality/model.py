"""
The model side of the quality checks: prompt and audio helpers shared by score_clips.py,
transcribe_clips.py and make_review.py. The prompt is the one the models were trained with.
"""
import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import TARGET_SR  # noqa: E402

BASE_MODEL = "unsloth/gemma-4-E2B-it"
INSTRUCTION = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."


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
