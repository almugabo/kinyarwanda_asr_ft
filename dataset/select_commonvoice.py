"""
Select the well-formed part of Common Voice 28.0 Kinyarwanda (validated clips only).

    python dataset/select_commonvoice.py

Kept: validated clips whose sentence is a complete sentence (capital letter at the start, final
punctuation at the end) and passes the clean.py rules (no tags, plausible characters per second).
Dropped: sentences reported by Common Voice users (reported.tsv), fragments, and clips over 30 s.

Reads the Common Voice metadata (config.CV_META_DIR). Writes to config.CV_WORK:
  selected.tsv     one row per kept clip (path, speaker, sentence, cleaned sentence, duration, cv_split, ...)
  members.txt      archive member names, for `tar -T members.txt` (extract only these clips)
  selection.json   counts per rule
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CV_META_DIR as CV_DIR, CV_RELEASE, CV_WORK as CV_OUT  # noqa: E402
from dataset.clean import TAGS, clean_text  # noqa: E402

ARCHIVE_PREFIX = f"{CV_RELEASE}/rw/clips/"
FINAL_PUNCT = tuple('.?!"”»')
TSV = dict(sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)


def main():
    v = pd.read_csv(CV_DIR / "validated.tsv", **TSV,
                    usecols=["client_id", "path", "sentence_id", "sentence", "up_votes", "down_votes", "age", "gender"])
    dur = pd.read_csv(CV_DIR / "clip_durations.tsv", **TSV)
    dur.columns = ["path", "ms"]
    v = v.merge(dur, on="path", how="left")
    v["duration"] = v["ms"].astype(float) / 1000

    # Official split membership (CV train/dev/test are speaker-disjoint)
    v["cv_split"] = "none"
    for split in ("train", "dev", "test"):
        paths = set(pd.read_csv(CV_DIR / f"{split}.tsv", **TSV, usecols=["path"])["path"])
        v.loc[v["path"].isin(paths), "cv_split"] = split
    reported = set(pd.read_csv(CV_DIR / "reported.tsv", **TSV, usecols=["sentence_id"])["sentence_id"])

    s = v["sentence"].str.strip()
    cps = s.str.len() / v["duration"].clip(lower=0.1)
    rules = {
        "reported sentence": v["sentence_id"].isin(reported),
        "not a complete sentence": ~(s.str[:1].str.isupper() & s.str[-1:].isin(FINAL_PUNCT)),
        "tags/symbols": s.str.contains(TAGS),
        "digits": s.str.contains(r"\d"),
        "implausible speaking rate": (cps < 5) | (cps > 25),
        "over 30 s": v["duration"] > 30,
    }
    keep = pd.Series(True, index=v.index)
    counts = {"validated clips": len(v), "validated hours": round(v["duration"].sum() / 3600, 1)}
    for name, bad in rules.items():  # counted in order: each clip is attributed to the first rule it fails
        counts[f"dropped: {name}"] = int((keep & bad).sum())
        keep &= ~bad
    k = v[keep].copy()
    k["sentence_clean"] = k["sentence"].map(clean_text)
    k["speaker_id"] = k["client_id"].str[:16]
    counts.update({
        "kept clips": len(k), "kept hours": round(k["duration"].sum() / 3600, 1),
        "kept speakers": int(k["speaker_id"].nunique()),
        "kept hours by cv_split": k.groupby("cv_split")["duration"].sum().div(3600).round(1).to_dict(),
        "sentences changed by clean_text": int((k["sentence_clean"] != k["sentence"].str.strip()).sum()),
    })

    CV_OUT.mkdir(parents=True, exist_ok=True)
    cols = ["path", "speaker_id", "sentence_id", "sentence", "sentence_clean", "duration", "cv_split",
            "up_votes", "down_votes", "age", "gender"]
    k[cols].to_csv(CV_OUT / "selected.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE, escapechar="\\")
    (CV_OUT / "members.txt").write_text("".join(ARCHIVE_PREFIX + p + "\n" for p in k["path"]))
    (CV_OUT / "selection.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False))
    print(json.dumps(counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
