"""Export a pilot subset of kinyarwanda_asr_clean_v1 to FLAC files + TinyASR JSONL.

  train : every --du-stride-th Digital Umuganda shard (they are spread over all domains) + --cv-hours of Common Voice
  dev   : the first 200 DU dev clips of dataset/splits/dev.json + 100 Common Voice dev clips (validation loss)
  test  : the clips in dataset/splits/test_scored_ids.json (du_test_balanced, cv_test), with untouched references

Set KIN_RELEASE to a local copy of kinyarwanda_asr_clean_v1 (the folder that holds data/<split>/*.parquet).

Usage: .venv/bin/python scripts/prepare_data.py            # pilot subset, dev and test
       .venv/bin/python scripts/prepare_data.py --full     # all training clips
"""
import argparse
import json
import os
import random
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT.parents[1] / "dataset" / "splits"
RELEASE = Path(os.environ["KIN_RELEASE"]) / "data" if "KIN_RELEASE" in os.environ else None
TOKENIZER = ROOT / "vendor/tinyasr/checkpoints/float32/ro-sq/tokenizer/sq/tokenizer.model"
MIN_S, MAX_S = 1.0, 30.0


def clean_text(text):
    """Only for training labels: map or drop the marks TinyASR gives a special meaning or cannot write."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´ʼ]", "'", text)
    text = re.sub('[“”„‟"″ʺ«»()]', " ", text)  # '"' is TinyASR's end-of-utterance token
    text = re.sub("[–—]", "-", text.replace(";", ","))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.?!:])", r"\1", text)


def export(job):
    """One shard -> FLAC files; ids=None keeps every clip."""
    path, out, ids, check = job
    out = Path(out)
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER)) if check else None
    rows, dropped = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "audio", "duration", "text"]):
        for r in batch.to_pylist():
            if ids is not None and r["id"] not in ids:
                continue
            text = r["text"]
            if check:
                text = clean_text(text)
                if not MIN_S <= r["duration"] < MAX_S or not text or sp.unk_id() in sp.encode(text):
                    dropped += 1
                    continue
            f = out / f"{r['id']}.flac"
            f.write_bytes(r["audio"]["bytes"])
            rows.append({"id": r["id"], "audio": str(f), "text": text, "duration_s": r["duration"]})
    return rows, dropped


def write(name, results):
    rows = [r for part, _ in results for r in part]
    random.Random(0).shuffle(rows)
    # prepare_cuts.py reads the duration from the file; "duration" here would be taken as a segment length
    with open(ROOT / "data" / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{name}: {len(rows):,} clips  {sum(r['duration_s'] for r in rows) / 3600:.1f} h  dropped {sum(d for _, d in results)}", flush=True)


def ids_of(split, prefix):
    out = []
    for p in sorted((RELEASE / split).glob(f"{prefix}*.parquet")):
        out += pq.read_table(p, columns=["id", "duration"]).to_pylist()
    return out


def main():
    if RELEASE is None:
        raise SystemExit("Set KIN_RELEASE to a local copy of kinyarwanda_asr_clean_v1 (hf download almugabo/kinyarwanda_asr_clean_v1 --repo-type dataset).")
    ap = argparse.ArgumentParser()
    ap.add_argument("--du-stride", type=int, default=10)
    ap.add_argument("--cv-hours", type=float, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--full", action="store_true", help="all training clips -> full_du, full_cv (dev and test stay as they are)")
    a = ap.parse_args()
    rng = random.Random(0)
    if a.full:
        train = RELEASE / "train"
        run_jobs({f"full_{k}": [(p, None, True) for p in sorted(train.glob(f"{k}*.parquet"))] for k in ("du", "cv")}, a.workers)
        return

    cv, hours = set(), 0.0
    pool_cv = ids_of("train", "cv")
    rng.shuffle(pool_cv)
    for r in pool_cv:
        if hours >= a.cv_hours:
            break
        cv.add(r["id"])
        hours += r["duration"] / 3600
    dev_du = {"du_" + i for i in json.loads((SPLITS / "dev.json").read_text())[:200]}
    dev_cv = {r["id"] for r in rng.sample(ids_of("dev", "cv"), 100)}
    test = {s: set(ids) for s, ids in json.loads((SPLITS / "test_scored_ids.json").read_text()).items()}

    train = RELEASE / "train"
    jobs = {
        "train_du": [(p, None, True) for p in sorted(train.glob("du*.parquet"))[:: a.du_stride]],
        "train_cv": [(p, cv, True) for p in sorted(train.glob("cv*.parquet"))],
        "valid": [(p, dev_du | dev_cv, True) for p in sorted((RELEASE / "dev").glob("*.parquet"))],
        **{s: [(p, ids, False) for p in sorted((RELEASE / "test").glob("*.parquet"))] for s, ids in test.items()},
    }
    run_jobs(jobs, a.workers)


def run_jobs(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        for name, js in jobs.items():
            out = ROOT / "data/audio" / name
            out.mkdir(parents=True, exist_ok=True)
            write(name, list(ex.map(export, [(p, out, ids, check) for p, ids, check in js])))


if __name__ == "__main__":
    main()
