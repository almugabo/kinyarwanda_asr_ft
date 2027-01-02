#!/usr/bin/env python3
"""Step 2 of TinyASR Kinyarwanda v2:
Build a clean ASCII-normalized native Kinyarwanda SentencePiece BPE tokenizer (1,024 pieces)
compatible with TinyASR's v5tok.py, mixing almugabo/kinyarwanda-cpt-v1 (train split only)
with v1 ASR training transcripts (full_du + full_cv, strictly excluding valid/test).

Benchmarks side-by-side against v1's borrowed Albanian (`sq`) tokenizer on held-out text.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm

SEED = 42
V1_ROOT = Path("../09_kinyarwanda_asr_iteration_07_tinyasr")
CPT_TRAIN = Path("v2/data/cpt/data/train-00000-of-00001.parquet")
CPT_VAL = Path("v2/data/cpt/data/validation-00000-of-00001.parquet")
OUT_TEXT = Path("v2/data/tokenizer_train.txt")
TOK_DIR = Path("v2/tokenizer/rw")
V1_SQ_MODEL = V1_ROOT / "release/TinyASR-Kinyarwanda-v1/checkpoints/float32/tokenizer/sq/tokenizer.model"

USER_DEFINED_SYMBOLS = [",", ".", "?", "!", ":", "…", "—", "-", '"']
# Characters intercepted outside SentencePiece by TinyASR v5tok.py SYM dict:
V5_SYM_CHARS = set("«»%$&+/№€£")

# Allowed characters inside SentencePiece training lines (pure ASCII + shared punct, no '"')
ALLOWED_SP_RE = re.compile(r"^[A-Za-z0-9' ,.?!:…—\-]+$")
SENT_SPLIT_RE = re.compile(r"(?<=[.?!])\s+|\n+")
APOST_MAP = str.maketrans({
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
    "–": "-", "−": "-",
    ";": ",",
})
STRIP_WRAP_RE = re.compile(r'["()\[\]{}]')
SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, drop_v5_syms: bool = True) -> str:
    """Fold accents to plain ASCII, unify punctuation, drop quotes/brackets."""
    if not text:
        return ""
    text = text.translate(APOST_MAP)
    # Protect … and — so NFKD doesn't turn … into '...'
    text = text.replace("…", "\x01").replace("—", "\x02")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("\x01", "…").replace("\x02", "—")
    text = STRIP_WRAP_RE.sub(" ", text)
    if drop_v5_syms:
        text = "".join(" " if ch in V5_SYM_CHARS else ch for ch in text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def main():
    rng = random.Random(SEED)
    OUT_TEXT.parent.mkdir(parents=True, exist_ok=True)
    TOK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect all ASR training transcripts (full_du + full_cv; NEVER valid or test)
    asr_lines = []
    asr_dropped = 0
    for fname in ("full_du.jsonl", "full_cv.jsonl"):
        p = V1_ROOT / "data" / fname
        for raw in p.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            txt = normalize_text(json.loads(raw).get("text", ""), drop_v5_syms=True)
            if txt and ALLOWED_SP_RE.match(txt):
                asr_lines.append(txt)
            else:
                asr_dropped += 1
    print(f"ASR train lines kept: {len(asr_lines):,} (dropped {asr_dropped:,})", flush=True)

    # 2. Extract clean sentence-length lines from CPT train
    tbl = pq.read_table(CPT_TRAIN, columns=["text"])
    cpt_pool = []
    cpt_total = 0
    cpt_dropped = 0
    target_cpt = 1_000_000
    for doc in tbl["text"].to_pylist():
        for seg in SENT_SPLIT_RE.split(doc):
            cpt_total += 1
            seg = normalize_text(seg, drop_v5_syms=True)
            if 15 <= len(seg) <= 300 and ALLOWED_SP_RE.match(seg):
                if len(cpt_pool) < target_cpt:
                    cpt_pool.append(seg)
                else:
                    j = rng.randrange(cpt_total)
                    if j < target_cpt:
                        cpt_pool[j] = seg
            else:
                cpt_dropped += 1
    print(f"CPT train candidate lines: {cpt_total:,} (skipped {cpt_dropped:,}, sampled {len(cpt_pool):,})", flush=True)

    # 3. Mix & shuffle (1M CPT lines + all ~475k ASR train lines -> ~1.475M lines)
    all_lines = cpt_pool + asr_lines
    rng.shuffle(all_lines)
    with OUT_TEXT.open("w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")
    total_words = sum(len(l.split()) for l in all_lines)
    print(f"Wrote {len(all_lines):,} lines ({total_words:,} words) to {OUT_TEXT}", flush=True)

    chars = set()
    for l in all_lines:
        chars.update(l)
    print(f"Unique chars in SP training text: {len(chars)} -> {''.join(sorted(chars))!r}", flush=True)

    # 4. Train SentencePiece BPE (exact TinyASR train_tokenizer.py flags)
    model_prefix = str(TOK_DIR / "tokenizer")
    model_file = TOK_DIR / "tokenizer.model"
    if model_file.exists():
        model_file.unlink()
    spm.SentencePieceTrainer.train(
        input=str(OUT_TEXT),
        model_prefix=model_prefix,
        vocab_size=1024,
        model_type="bpe",
        character_coverage=1.0,
        user_defined_symbols=USER_DEFINED_SYMBOLS,
        normalization_rule_name="identity",
        byte_fallback=False,
        split_digits=True,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        max_sentence_length=4096,
        input_sentence_size=len(all_lines),
        shuffle_input_sentence=False,
    )
    (TOK_DIR.parent / "own.json").write_text(json.dumps({"rw": ""}, indent=2) + "\n", encoding="utf-8")

    sp_rw = spm.SentencePieceProcessor(model_file=str(model_file))
    sp_sq = spm.SentencePieceProcessor(model_file=str(V1_SQ_MODEL))

    pieces_rw = [sp_rw.id_to_piece(i) for i in range(sp_rw.get_piece_size())]
    n_uds = sum(1 for p in pieces_rw if p in USER_DEFINED_SYMBOLS)
    n_single = sum(1 for p in pieces_rw if p not in USER_DEFINED_SYMBOLS and p != "<unk>" and len(p.lstrip("▁")) == 1)
    n_multi = sum(1 for p in pieces_rw if p not in USER_DEFINED_SYMBOLS and p != "<unk>" and len(p.lstrip("▁")) >= 2)
    print(f"\n=== Tokenizer Vocab Composition ({sp_rw.get_piece_size()} pieces) ===")
    print(f"  <unk>: 1 | user-defined punct: {n_uds} | single-char: {n_single} | multi-char subwords: {n_multi}")
    print(f"  Top 30 learned BPE pieces: {pieces_rw[10:40]}")
    print(f"  Sample mid pieces (400..430): {pieces_rw[400:430]}")
    print(f"  Last 20 pieces: {pieces_rw[-20:]}")

    # 5. Benchmark side-by-side on held-out sets
    eval_sets = {}
    for name in ("du_test_balanced", "cv_test"):
        lines = []
        for raw in (V1_ROOT / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if raw.strip():
                t = normalize_text(json.loads(raw).get("text", ""), drop_v5_syms=True)
                if t:
                    lines.append(t)
        eval_sets[name] = lines

    vtbl = pq.read_table(CPT_VAL, columns=["text"])
    cpt_val_lines = []
    for doc in vtbl["text"].to_pylist():
        for seg in SENT_SPLIT_RE.split(doc):
            t = normalize_text(seg, drop_v5_syms=True)
            if 20 <= len(t) <= 250 and ALLOWED_SP_RE.match(t):
                cpt_val_lines.append(t)
    eval_sets["cpt_val"] = cpt_val_lines[:3000]

    print("\n=== Side-by-Side Benchmark: v1 (sq) vs v2 (rw) ===")
    print(f"{'Dataset':18s} | {'Model':5s} | {'Lines':>6s} | {'Words':>8s} | {'Pieces':>9s} | {'Pcs/Word':>8s} | {'6-tok Ctx':>9s} | {'UNK':>6s}")
    print("-" * 92)
    for name, lines in eval_sets.items():
        words = sum(len(l.split()) for l in lines)
        for label, sp in (("v1 sq", sp_sq), ("v2 rw", sp_rw)):
            pcs = 0
            unks = 0
            for l in lines:
                ids = sp.encode(l)
                pcs += len(ids)
                unks += ids.count(sp.unk_id())
            ppw = pcs / words
            ctx = 6.0 / ppw
            print(f"{name:18s} | {label:5s} | {len(lines):6,d} | {words:8,d} | {pcs:9,d} | {ppw:8.3f} | {ctx:7.2f} w | {unks:6,d}")

    # 6. Concrete tokenization examples
    samples = [
        "Nta meza yari afite ku meza.",
        "Yavuze ko buri muntu wese wagejejwe mu bitaro ubu umwirondoro we uzwi.",
        "Kubinda: iri jambo rikoreshwa iyo umuhungu atereta umukobwa.",
        "Murakoze cyane ku bufasha bwanyu mu iterambere ry'igihugu.",
        "Abaturage b'akarere ka Gasabo barishimira amazi meza bagejejweho.",
        "U Rwanda ruzakomeza guteza imbere ubuhinzi n'ubworozi.",
        "Icyorezo cya COVID-19 cyagize ingaruka ku bukungu bw'isi.",
        "Capitaine Mugabo Francois wo mu ngabo z'u Rwanda.",
    ]
    print("\n=== Concrete Examples (v1 sq vs v2 rw) ===")
    for s in samples:
        p_sq = sp_sq.encode(s, out_type=str)
        p_rw = sp_rw.encode(s, out_type=str)
        print(f"\nTEXT : {s}")
        print(f"v1 sq ({len(p_sq):2d} pcs): {' | '.join(p_sq)}")
        print(f"v2 rw ({len(p_rw):2d} pcs): {' | '.join(p_rw)}")


if __name__ == "__main__":
    main()
