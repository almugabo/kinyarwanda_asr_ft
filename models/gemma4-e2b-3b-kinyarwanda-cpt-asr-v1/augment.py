"""
Training-time audio augmentation, so the model copes with radio/phone/music conditions
(see the kinyasr tests: music under a children's story, radio health programmes).

Per clip, independently:
  speed   p=0.3  0.9x or 1.1x (changes tempo and pitch; standard ASR speed perturbation)
  gain    p=0.5  -8 .. +6 dB
  noise   p=0.4  background at 5-20 dB SNR:
                 - a random excerpt from NOISE_DIR (music / noise / babble files), if given
                 - otherwise synthetic coloured noise (white, pink or brown)
  phone   p=0.1  band-limit to 300-3400 Hz (telephone line)

NOISE_DIR: any folder of .wav/.flac/.mp3 files, searched recursively. A good free choice is
MUSAN (music + noise + speech, ~11 GB): https://www.openslr.org/17/
"""
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 16000
MAX_S = 30


class Augmenter:
    def __init__(self, noise_dir: str | None = None, seed: int | None = None):
        self.rng = random.Random(seed)
        self.noise_files = []
        if noise_dir:
            self.noise_files = [p for p in Path(noise_dir).rglob("*")
                                if p.suffix.lower() in (".wav", ".flac", ".mp3")]
        self.phone = butter(4, [300, 3400], btype="bandpass", fs=SR, output="sos")

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        r = self.rng
        if r.random() < 0.3:
            factor = r.choice([0.9, 1.1])
            if len(audio) / factor <= MAX_S * SR:
                import librosa
                audio = librosa.resample(audio, orig_sr=SR * factor, target_sr=SR)  # speed change
        if r.random() < 0.4:
            audio = self._add_noise(audio, snr_db=r.uniform(5, 20))
        if r.random() < 0.1:
            audio = sosfilt(self.phone, audio).astype(np.float32)
        if r.random() < 0.5:
            audio = audio * np.float32(10 ** (r.uniform(-8, 6) / 20))
        peak = np.abs(audio).max()
        if peak > 0.99:
            audio = audio * np.float32(0.99 / peak)
        return audio.astype(np.float32)

    def _noise_excerpt(self, n: int) -> np.ndarray:
        for _ in range(3):
            path = self.rng.choice(self.noise_files)
            try:
                info = sf.info(path)
                need = int(n * info.samplerate / SR) + 1
                start = self.rng.randint(0, max(0, info.frames - need))
                x, sr = sf.read(path, start=start, frames=need, dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                if sr != SR:
                    import librosa
                    x = librosa.resample(x, orig_sr=sr, target_sr=SR)
                if len(x) < n:
                    x = np.tile(x, n // max(len(x), 1) + 1)
                if np.abs(x).max() > 1e-4:
                    return x[:n]
            except Exception:
                continue
        return self._coloured_noise(n)

    def _coloured_noise(self, n: int) -> np.ndarray:
        white = np.random.default_rng(self.rng.randrange(2**31)).standard_normal(n).astype(np.float32)
        kind = self.rng.choice(["white", "pink", "brown"])
        if kind == "white":
            return white
        spec = np.fft.rfft(white)
        f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 20.0)
        spec /= np.sqrt(f) if kind == "pink" else f
        return np.fft.irfft(spec, n).astype(np.float32)

    def _add_noise(self, audio: np.ndarray, snr_db: float) -> np.ndarray:
        noise = self._noise_excerpt(len(audio)) if self.noise_files else self._coloured_noise(len(audio))
        p_sig = np.mean(audio ** 2) + 1e-10
        p_noise = np.mean(noise ** 2) + 1e-10
        return audio + noise * np.float32(np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10))))
