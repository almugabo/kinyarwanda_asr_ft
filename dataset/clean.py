"""
Rule-based quality checks for training transcripts (no GPU, no audio decoding).

  keep_mask(durations, texts)  -> which clips to train on (used by train_full.py's filter)
  clean_text(text)             -> fixed transcript (used in the collator, so the Arrow cache is untouched)

Report on the real data (counts per rule, examples):
    .venv/bin/python clean.py
"""
import re
from collections import Counter

MIN_CHARS_PER_SEC = 5   # median is ~10; below 5 the label is usually partial (e.g. a list of objects)
MAX_CHARS_PER_SEC = 25
DUP_MIN_CHARS = 60      # a long sentence on 3+ different clips is a copy-paste error
DUP_MIN_COUNT = 3
TAGS = re.compile(r"[<>\[\]{}*#@|=≠]")
FINAL_PUNCT = ".?!\"')"

_CHAR_MAP = str.maketrans({"，": ",", "．": ".", "’": "'", "‘": "'", "`": "'", "“": '"', "”": '"', "…": "..."})


def clean_text(text: str) -> str:
    t = text.translate(_CHAR_MAP)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r" +([,.;:!?])", r"\1", t)              # "Moto ,icyatsi" -> "Moto,icyatsi"
    t = re.sub(r"([,;:!?])(?=[^\s\d,.;:!?\"')])", r"\1 ", t)  # -> "Moto, icyatsi" (not 1,000)
    t = re.sub(r"(\w)' +(?=\w)", r"\1'", t)              # "y' umukara" -> "y'umukara"
    t = re.sub(r"([?!])\.$", r"\1", t)                   # "ni muntu ki?." -> "ni muntu ki?"
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    if t and t[-1] not in FINAL_PUNCT:
        t += "."
    return t


def reject_reason(duration: float, text: str, duplicates: set) -> str | None:
    t = (text or "").strip()
    if not t:
        return "empty"
    if TAGS.search(t):
        return "tags/symbols"
    cps = len(t) / max(duration, 0.1)
    if cps < MIN_CHARS_PER_SEC:
        return "too little text for the audio"
    if cps > MAX_CHARS_PER_SEC:
        return "too much text for the audio"
    if t in duplicates:
        return "duplicated long transcript"
    return None


def find_duplicates(texts) -> set:
    c = Counter((t or "").strip() for t in texts)
    return {t for t, n in c.items() if n >= DUP_MIN_COUNT and len(t) >= DUP_MIN_CHARS}


def keep_mask(durations, texts) -> list[bool]:
    dups = find_duplicates(texts)
    return [reject_reason(d, t, dups) is None for d, t in zip(durations, texts)]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import DU_DIR

    durs, texts = [], []
    for f in sorted(DU_DIR.glob("train-*.parquet")):
        t = pq.read_table(f, columns=["audio_duration", "transcription"])
        durs += t["audio_duration"].to_pylist()
        texts += t["transcription"].to_pylist()
    dups = find_duplicates(texts)
    reasons = Counter(reject_reason(d, t, dups) for d, t in zip(durs, texts))
    n = len(texts)
    print(f"training clips: {n:,}")
    for r, k in reasons.most_common():
        print(f"  {r or 'kept':32s} {k:7,d}  {100 * k / n:5.2f}%")
    changed = [(t, clean_text(t)) for t in texts if t and t.strip() and clean_text(t) != t.strip()]
    print(f"transcripts fixed by clean_text: {len(changed):,}  ({100 * len(changed) / n:.1f}%)")
    for a, b in changed[:8]:
        print(f"  {a[:90]!r}\n  -> {b[:90]!r}")
