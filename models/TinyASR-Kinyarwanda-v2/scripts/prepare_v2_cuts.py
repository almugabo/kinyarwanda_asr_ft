#!/usr/bin/env python3
"""Create v2 Lhotse cuts from v1's cuts (read-only) with language='rw' and ASCII label normalization.
Also verifies every cut encodes cleanly through TinyASR's actual v5tok.Tokenizer!
"""
import gzip
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

V1_ROOT = Path("../09_kinyarwanda_asr_iteration_07_tinyasr").resolve()
OUT_DIR = Path("v2/data/cuts").resolve()
V2_TOK = Path("v2/tokenizer").resolve()

APOST_MAP = str.maketrans({
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
    "–": "-", "−": "-",
    ";": ",",
})
STRIP_WRAP_RE = re.compile(r'["()\[\]{}]')
SPACE_RE = re.compile(r"\s+")
# Keep TinyASR v5tok SYM chars (% $ & + / № € £ « ») intact — v5tok maps them outside SentencePiece.
KEEP_RE = re.compile(r"[^A-Za-z0-9' ,.?!:…—\-«»%$&+/№€£]")


def norm_label(text: str) -> str:
    if not text:
        return ""
    text = text.translate(APOST_MAP)
    text = text.replace("…", "\x01").replace("—", "\x02")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("\x01", "…").replace("\x02", "—")
    text = STRIP_WRAP_RE.sub(" ", text)
    text = KEEP_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Setup v5tok for rw single-language validation
    os.environ["V5_LANGS"] = "rw"
    os.environ["V5_TOK_SIZE"] = "1024"
    os.environ["V5_OWN_PIECES"] = "rw"
    os.environ["V5_TOK_ALIAS"] = ""
    os.environ["V5_MIXED_SPLIT"] = "1"
    sys.path.insert(0, str(V1_ROOT / "vendor/tinyasr/train/support"))
    import v5tok
    tok = v5tok.Tokenizer(str(V2_TOK))
    print(f"Loaded v5tok: vocab_size={tok.vocab_size}, langs={v5tok.LANGS}")
    unk_id = tok.shared["<unk>"]

    counts = {}
    for name in ("full_du", "full_cv", "valid"):
        src = V1_ROOT / f"data/cuts/{name}.jsonl.gz"
        dst = OUT_DIR / f"{name}.jsonl.gz"
        n_kept = 0
        n_drop = 0
        n_tok = 0
        n_unk = 0
        with gzip.open(src, "rt", encoding="utf-8") as fi, gzip.open(dst, "wt", encoding="utf-8") as fo:
            for line in fi:
                if not line.strip():
                    continue
                cut = json.loads(line)
                sup = cut["supervisions"][0]
                txt = norm_label(sup.get("text", ""))
                if not txt:
                    n_drop += 1
                    continue
                ids = tok.encode(txt, "rw")
                if not ids:
                    n_drop += 1
                    continue
                n_tok += len(ids)
                n_unk += ids.count(unk_id)
                sup["text"] = txt
                sup["language"] = "rw"
                fo.write(json.dumps(cut, ensure_ascii=False) + "\n")
                n_kept += 1
        counts[str(dst)] = n_kept
        print(f"  {name:8s}: kept={n_kept:7,d}, dropped={n_drop}, total_tokens={n_tok:9,d}, unk={n_unk}")

    mix = {
        str(OUT_DIR / "full_du.jsonl.gz"): counts[str(OUT_DIR / "full_du.jsonl.gz")],
        str(OUT_DIR / "full_cv.jsonl.gz"): counts[str(OUT_DIR / "full_cv.jsonl.gz")],
    }
    mix_path = OUT_DIR.parent / "mix_full.json"
    mix_path.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {mix_path}")


if __name__ == "__main__":
    main()
