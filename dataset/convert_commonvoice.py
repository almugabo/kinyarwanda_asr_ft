"""
Convert the selected Common Voice clips (MP3) to 16 kHz mono FLAC in Parquet shards.

    python dataset/convert_commonvoice.py              # all clips, 20 processes
    python dataset/convert_commonvoice.py --limit 500  # quick test

Needs selected.tsv (select_commonvoice.py) and the extracted clips in commonvoice/raw/.
Writes commonvoice/data/part-NNNNN.parquet (5,000 clips each, columns as in PLAN.md) and
commonvoice/convert_errors.tsv. Shards that already exist are skipped, so it can be re-run.

split: CV test -> test, CV dev -> dev, everything else -> train, except clips by speakers who
appear in CV test or dev (-> heldout, never used for training).
"""
import argparse
import csv
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CV_CLIPS_DIR as RAW_CLIPS, CV_META_DIR as CV_META, CV_WORK as CV_OUT, TARGET_SR  # noqa: E402
SHARD_SIZE = 5000
TSV = dict(sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)

SCHEMA = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("source_id", pa.string()), ("source_split", pa.string()),
    ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("duration", pa.float32()),
    ("text", pa.string()), ("text_original", pa.string()), ("text_changes", pa.string()),
    ("speaker_id", pa.string()), ("gender", pa.string()), ("age", pa.string()), ("domain", pa.string()),
    ("split", pa.string()),
])


def to_flac(mp3_path: Path) -> tuple[bytes, float]:
    audio, sr = sf.read(mp3_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = soxr.resample(audio, sr, TARGET_SR)
    audio = np.clip(audio, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, audio, TARGET_SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), len(audio) / TARGET_SR


def convert_shard(job):
    shard_no, rows = job
    out = CV_OUT / "data" / f"part-{shard_no:05d}.parquet"
    if out.exists():
        return shard_no, len(rows), []
    records, errors = [], []
    for r in rows:
        try:
            flac, dur = to_flac(RAW_CLIPS / r["path"])
        except Exception as e:  # corrupt or missing clip
            errors.append((r["path"], repr(e)))
            continue
        cid = "cv_" + r["path"].removeprefix("common_voice_rw_").removesuffix(".mp3")
        records.append({
            "id": cid, "source": "common_voice_28.0_rw", "source_id": r["path"], "source_split": r["cv_split"],
            "audio": {"bytes": flac, "path": cid + ".flac"}, "duration": dur,
            "text": r["sentence_clean"], "text_original": r["sentence"],
            "text_changes": "rules" if r["sentence_clean"] != r["sentence"].strip() else "",
            "speaker_id": r["speaker_id"], "gender": r["gender"], "age": r["age"], "domain": "",
            "split": r["split"],
        })
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), tmp, compression="none")  # FLAC is already compressed
    tmp.rename(out)
    return shard_no, len(records), errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sel = pd.read_csv(CV_OUT / "selected.tsv", escapechar="\\", **TSV)
    held = set()
    for split in ("dev", "test"):
        held |= set(pd.read_csv(CV_META / f"{split}.tsv", **TSV, usecols=["client_id"])["client_id"].str[:16])
    sel["split"] = np.where(sel["cv_split"].isin(["dev", "test"]), sel["cv_split"],
                            np.where(sel["speaker_id"].isin(held), "heldout", "train"))
    if args.limit:
        sel = sel.sample(args.limit, random_state=0)
    print("clips per split:", sel["split"].value_counts().to_dict())

    missing = (~sel["path"].map(lambda p: (RAW_CLIPS / p).exists())).sum()
    if missing:
        sys.exit(f"{missing:,} selected clips are not extracted yet in {RAW_CLIPS} (is tar still running?)")

    rows = sel.to_dict("records")
    jobs = [(i // SHARD_SIZE, rows[i:i + SHARD_SIZE]) for i in range(0, len(rows), SHARD_SIZE)]
    (CV_OUT / "data").mkdir(parents=True, exist_ok=True)
    done, errors = 0, []
    with Pool(args.workers) as pool:
        for shard_no, n, errs in pool.imap_unordered(convert_shard, jobs):
            done += n
            errors += errs
            print(f"  shard {shard_no:5d} done; {done:,}/{len(rows):,} clips", flush=True)
    with open(CV_OUT / "convert_errors.tsv", "w") as f:
        f.writelines(f"{p}\t{e}\n" for p, e in errors)
    print(f"converted {done:,} clips into {len(jobs)} shards; {len(errors)} errors (convert_errors.tsv)")


if __name__ == "__main__":
    main()
