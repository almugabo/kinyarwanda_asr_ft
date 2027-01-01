"""
Build kinyarwanda_asr_clean_v1 from Digital Umuganda (DU) and the Common Voice (CV) selection.

    python dataset/build_dataset.py --author "Your Name"                  # full build -> config.RELEASE_DIR
    python dataset/build_dataset.py --author "Your Name" --limit-files 1  # quick test -> <RELEASE_DIR>_test

Phase 1 (metadata only, about a minute) decides for every clip: split, cleaned text, and whether it is kept:
  - rule rejects (dataset/clean.py), all splits
  - score drops (decisions/drop_<source>.txt: ids with the highest model loss, see quality/make_drop_lists.py),
    train and heldout only, so dev/test are not biased towards easy clips
  - human review (decisions/review_answers.tsv, exported from the review sheets by quality/export_reviews.py):
    ok / fix: <text> / punct / drop. A human `ok` or `fix` overrides a score drop.
So the build needs only the two original downloads and the id lists in decisions/ and dataset/splits/,
not the models.
Phase 2 (audio, CPU, one job per source file): DU WAV -> 16 kHz FLAC, CV FLAC copied as is.

Writes:
  data/<split>/<source>-NNNNN.parquet   kept clips with audio (split: train, dev, test, heldout)
  excluded.parquet                      every dropped clip: ids, duration, reason (no audio)
  stats.json, README.md                 numbers per split/source/reason; the dataset card (dataset/CARD.md)
  build/                                the scripts and decisions used
Re-running skips source files already written (done/ markers); phase 1 always re-runs.
"""
import argparse
import io
import json
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from config import CV_DATA_DIR, DECISIONS_DIR as DECISIONS, DU_DIR, RELEASE_DIR, SPLITS_DIR, TARGET_SR  # noqa: E402
from dataset.clean import clean_text, find_duplicates, reject_reason  # noqa: E402

DU_SPLITS_DIR = SPLITS_DIR  # DU test sets (ids of the DU validation split); everything else there is dev
DU_SOURCE, CV_SOURCE = "digital_umuganda_track_b", "common_voice_28.0_rw"
SHORT = {DU_SOURCE: "du", CV_SOURCE: "cv"}

def _schema():
    """Arrow schema with the Hugging Face features metadata, so `datasets` decodes `audio` as audio."""
    from datasets import Audio, Features, Value
    string, f32 = Value("string"), Value("float32")
    cols = {"id": string, "source": string, "source_id": string, "source_split": string,
            "audio": Audio(sampling_rate=TARGET_SR), "duration": f32,
            "text": string, "speaker_id": string, "gender": string, "age": string, "domain": string,
            "split": string}
    return Features(cols).arrow_schema


SCHEMA = _schema()
META_COLS = [f.name for f in SCHEMA if f.name != "audio"]


# ---------------------------------------------------------------- phase 1: metadata

def du_metadata(limit_files):
    test_ids = set()
    for name in ("test_balanced", "test600"):
        test_ids |= set(json.loads((DU_SPLITS_DIR / f"{name}.json").read_text()))
    frames = []
    for source_split in ("train", "validation"):  # DU "test" files have no transcripts (hidden competition set)
        files = sorted(DU_DIR.glob(f"{source_split}-*.parquet"))[:limit_files]
        for f in files:
            t = pq.read_table(f, columns=["audio_id", "audio_duration", "gender", "age_group", "category",
                                          "transcription"]).to_pandas()
            t["file"], t["row"], t["source_split"] = str(f), np.arange(len(t)), source_split
            frames.append(t)
    d = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "id": "du_" + d["audio_id"], "source": DU_SOURCE, "source_id": d["audio_id"],
        "source_split": d["source_split"], "duration": d["audio_duration"],
        "text_original": d["transcription"].fillna(""), "speaker_id": "", "gender": d["gender"],
        "age": d["age_group"], "domain": d["category"], "file": d["file"], "row": d["row"],
    })
    out["split"] = np.where(out["source_split"] == "train", "train",
                            np.where(out["source_id"].isin(test_ids), "test", "dev"))
    out["reject"] = None
    for source_split, part in out.groupby("source_split"):
        dups = find_duplicates(part["text_original"])
        out.loc[part.index, "reject"] = [reject_reason(dur, t, dups)
                                         for dur, t in zip(part["duration"], part["text_original"])]
    return out


def cv_metadata(limit_files):
    frames = []
    for f in sorted(CV_DATA_DIR.glob("part-*.parquet"))[:limit_files]:
        t = pq.read_table(f, columns=["id", "source", "source_id", "source_split", "duration", "text_original",
                                      "speaker_id", "gender", "age", "domain", "split"]).to_pandas()
        t["file"], t["row"] = str(f), np.arange(len(t))
        frames.append(t)
    out = pd.concat(frames, ignore_index=True)
    # no duplicate rule for CV: the same prompt sentence is read by many speakers on purpose
    out["reject"] = [reject_reason(dur, t, set()) for dur, t in zip(out["duration"], out["text_original"])]
    return out


def load_reviews():
    """{clip id: answer} from decisions/review_answers.tsv."""
    f = DECISIONS / "review_answers.tsv"
    if not f.exists():
        return {}
    return pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False).set_index("id")["answer"].to_dict()


def apply_decisions(meta: pd.DataFrame):
    meta["text"] = meta["text_original"].map(lambda t: clean_text(t) if t.strip() else "")
    meta["text_changes"] = np.where(meta["text"] != meta["text_original"].str.strip(), "rules", "")
    meta["review"] = "none"
    meta = meta.set_index("id", drop=False)

    decisions = json.loads((DECISIONS / "decisions.json").read_text())["drop_by_score"]
    for src in ("du", "cv"):
        drop = set((DECISIONS / f"drop_{src}.txt").read_text().split())
        hit = meta.index.isin(drop) & meta["split"].isin(["train", "heldout"]) & meta["reject"].isna()
        meta.loc[hit, "reject"] = f"score: top {decisions[src]['top_fraction']:.0%} iteration 03 loss"

    for cid, ans in load_reviews().items():
        if cid not in meta.index:
            continue
        word = ans.split(":")[0].strip().lower()
        if word == "ok":
            meta.loc[cid, ["review", "reject"]] = ["ok", None]
        elif word == "fix":
            fixed = ans.split(":", 1)[1].strip().removeprefix("<").removesuffix(">").strip()  # "fix: <text>" or "fix: text"
            meta.loc[cid, ["text", "review", "reject"]] = [clean_text(fixed), "fixed", None]
            meta.loc[cid, "text_changes"] = "human_fix"
        elif word == "punct":
            meta.loc[cid, ["review", "reject"]] = ["punct", "human review: punctuation wrong"]
        elif word == "drop":
            meta.loc[cid, ["review", "reject"]] = ["drop", "human review: drop"]
        else:
            print(f"  review answer not understood for {cid}: {ans!r} (ignored)")
    return meta.reset_index(drop=True)


# ---------------------------------------------------------------- phase 2: audio

def wav_to_flac(data: bytes) -> bytes:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import soxr
        audio = soxr.resample(audio, sr, TARGET_SR)
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), TARGET_SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def write_file(job):
    """All kept clips of one source file -> one output file per split."""
    out_root, source, file_no, path, rows = job
    marker = out_root / "done" / f"{SHORT[source]}-{file_no:05d}"
    if marker.exists():
        return len(rows)
    audio = pq.read_table(path, columns=["audio"])["audio"]
    by_split = {}
    for r in rows:
        a = audio[r["row"]].as_py()
        data = wav_to_flac(a["bytes"]) if source == DU_SOURCE else a["bytes"]
        rec = {c: r[c] for c in META_COLS}
        rec["audio"] = {"bytes": data, "path": r["id"] + ".flac"}
        by_split.setdefault(r["split"], []).append(rec)
    for split, recs in by_split.items():
        out = out_root / "data" / split / f"{SHORT[source]}-{file_no:05d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(recs, schema=SCHEMA), tmp, compression="none")  # FLAC is compressed
        tmp.rename(out)
    marker.parent.mkdir(exist_ok=True)
    marker.touch()
    return len(rows)


# ---------------------------------------------------------------- stats, card

def hours(df):
    return round(df["duration"].sum() / 3600, 1)


def write_stats_and_card(out_root, kept, excluded, author):
    stats = {
        "kept": {f"{src}/{split}": {"clips": len(g), "hours": hours(g)}
                 for (src, split), g in kept.groupby(["source", "split"])},
        "kept_total": {"clips": len(kept), "hours": hours(kept)},
        "excluded": {f"{src}: {reason}": {"clips": len(g), "hours": hours(g)}
                     for (src, reason), g in excluded.groupby(["source", "reject"])},
        "text_changed_by_rules": int((kept["text_changes"] == "rules").sum()),
        "human_reviewed": kept["review"].value_counts().to_dict(),
    }
    (out_root / "stats.json").write_text(json.dumps(stats, indent=2))

    rows = ["| Split | Digital Umuganda | Common Voice | Total |", "|---|---|---|---|"]
    for split in ("train", "dev", "test", "heldout"):
        cells = []
        for src in (DU_SOURCE, CV_SOURCE, None):
            g = kept[(kept["split"] == split) & ((kept["source"] == src) if src else True)]
            cells.append(f"{len(g):,} clips, {hours(g):,.1f} h" if len(g) else "–")
        rows.append(f"| `{split}` | " + " | ".join(cells) + " |")
    rows.append(f"| **all** | {hours(kept[kept.source == DU_SOURCE]):,.1f} h | "
                f"{hours(kept[kept.source == CV_SOURCE]):,.1f} h | **{len(kept):,} clips, {hours(kept):,.1f} h** |")
    exc = ["| Source | Reason | Clips | Hours |", "|---|---|---|---|"]
    for (src, reason), g in excluded.groupby(["source", "reject"]):
        exc.append(f"| {'Digital Umuganda' if src == DU_SOURCE else 'Common Voice'} | {reason} | {len(g):,} | {hours(g):,.1f} |")
    card = (HERE / "CARD.md").read_text()
    card = card.replace("{{SPLIT_TABLE}}", "\n".join(rows)).replace("{{EXCLUDED_TABLE}}", "\n".join(exc))
    card = card.replace("{{N_CLIPS}}", f"{len(kept):,}").replace("{{N_HOURS}}", f"{hours(kept):,.0f}")
    card = card.replace("{{N_RULES}}", f"{stats['text_changed_by_rules']:,}").replace("{{AUTHOR}}", author)
    (out_root / "README.md").write_text(card)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--author", default="{{AUTHOR}}", help="name credited for the cleaning in the card")
    ap.add_argument("--limit-files", type=int, default=None, help="test: only the first N files per source/split")
    args = ap.parse_args()
    out_root = RELEASE_DIR.with_name(RELEASE_DIR.name + "_test") if args.limit_files else RELEASE_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    print("phase 1: metadata and decisions", flush=True)
    meta = pd.concat([du_metadata(args.limit_files), cv_metadata(args.limit_files)], ignore_index=True)
    meta = apply_decisions(meta)
    kept, excluded = meta[meta["reject"].isna()], meta[meta["reject"].notna()]
    excluded[["id", "source", "source_id", "source_split", "split", "duration", "reject"]] \
        .rename(columns={"reject": "reason"}).to_parquet(out_root / "excluded.parquet", index=False)
    stats = write_stats_and_card(out_root, kept, excluded, args.author)
    print(json.dumps(stats, indent=2), flush=True)

    print("phase 2: audio", flush=True)
    jobs = []
    for (source, path), g in kept.groupby(["source", "file"], sort=True):
        # output number = input file number; DU validation files get 10000+ to stay apart from train
        file_no = int(re.search(r"-(\d{5})", Path(path).name).group(1)) + (10000 if "validation-" in path else 0)
        jobs.append((out_root, source, file_no, path, g.to_dict("records")))
    done = 0
    with Pool(args.workers) as pool:
        for n in pool.imap_unordered(write_file, jobs):
            done += n
            print(f"  {done:,}/{len(kept):,} clips", flush=True)

    copy_build_code(out_root / "build")
    print(f"done -> {out_root}")


def copy_build_code(build: Path):
    """A runnable snapshot of the code that built this release, in the repository layout."""
    shutil.rmtree(build, ignore_errors=True)
    for name in ("dataset", "decisions", "scripts"):
        shutil.copytree(REPO / name, build / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("config.py", "requirements.txt", "LICENSE"):
        shutil.copy(REPO / name, build / name)


if __name__ == "__main__":
    main()
