"""
Build the two review sheets, with a model's transcript under each label (we used iteration 03).

    python quality/make_review.py --model <lora or model dir>

  <REVIEW_DIR>/random/   100 DU + 50 CV clips drawn at random       -> real label error rate per source
  <REVIEW_DIR>/flagged/  15 DU + 15 CV clips from each badness band  -> where wrong labels stop being common
                   (top 0.5%, 0.5-1%, 1-2%, 2-5%, 5-10%), shuffled so the band isn't visible

Each folder: sheet.txt (to fill in), clips/NNN.flac, manifest.tsv (scores, band, transcript; for the analysis).
Refuses to overwrite a sheet.txt that already has answers.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from model import decode_audio  # also puts the repo root on sys.path
from config import REVIEW_DIR, TARGET_SR
from transcribe_clips import load_model, load_scores, transcribe

N_RANDOM = {"du": 100, "cv": 50}
BANDS = [(0.0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.10)]
N_PER_BAND = 15  # per source
SEED = 0

INTRO = """\
# Review sheet: {title}
#
# For each clip:
#   1. listen to the clip named on its header line (folder clips/)
#   2. compare with `label:` (the text we would train on); `model:` is what iteration 03 hears, as a hint
#   3. after `answer:` write ONE of
#        ok              label is right (spelling, words, punctuation, capitals)
#        punct           words right, but punctuation/capitals clearly wrong or missing
#        fix: <text>     words wrong; write what was actually said (with punctuation)
#        drop            unusable: not Kinyarwanda, unclear, cut off, mostly noise, or too far off to fix
#   4. change [ ] to [x]
#
# Only [x] clips count, so you can stop anywhere. Lines starting with # are ignored.
# Don't edit the header lines except the [ ] box.

"""


def pick(scores, source, rng):
    """(random ids, flagged ids with their band) for one source."""
    ids = list(scores.index)
    rand = rng.sample(ids, N_RANDOM[source])
    top = scores["badness"].rank(ascending=False, pct=True)
    flagged = []
    for lo, hi in BANDS:
        pool = sorted(set(top.index[(top > lo) & (top <= hi)]) - set(rand))
        flagged += [(cid, f"{lo:.1%}-{hi:.1%}") for cid in rng.sample(pool, N_PER_BAND)]
    return rand, flagged


def write_sheet(folder: Path, title: str, items):
    """items: dicts with id, source, band, label, hyp, audio, ... in sheet order."""
    sheet = folder / "sheet.txt"
    if sheet.exists() and "[x]" in sheet.read_text().lower():
        raise SystemExit(f"{sheet} already has answers; move it away first")
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    lines, manifest = [INTRO.format(title=title)], []
    for n, it in enumerate(items, 1):
        clip = f"clips/{n:03d}.flac"
        sf.write(folder / clip, it.pop("audio"), TARGET_SR, format="FLAC", subtype="PCM_16")
        lines.append(f"[ ] #{n:03d}  {clip}  {it['duration']:.1f} s\n"
                     f"label: {it['label']}\nmodel: {it['hyp']}\nanswer: \n\n")
        manifest.append({"n": n, "clip": clip, **it})
    sheet.write_text("".join(lines))
    pd.DataFrame(manifest).to_csv(folder / "manifest.tsv", sep="\t", index=False)
    print(f"wrote {sheet} ({len(items)} clips)")


def main():
    from score_clips import load_source
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model whose transcript is shown (iteration 03)")
    ap.add_argument("--out", default=str(REVIEW_DIR))
    args = ap.parse_args()

    rng = random.Random(SEED)
    model, processor = load_model(args.model)
    sheets = {"random": [], "flagged": []}
    for source in ("du", "cv"):
        scores = load_scores(source)
        rand, flagged = pick(scores, source, rng)
        ds, ids, texts, durations = load_source(source)
        row_of = {cid: i for i, cid in enumerate(ids)}
        wanted = [(cid, "random", "random") for cid in rand] + [(cid, "flagged", band) for cid, band in flagged]
        out = transcribe(model, processor, ds, [row_of[cid] for cid, _, _ in wanted], texts, durations)
        for cid, sheet, band in wanted:
            i = row_of[cid]
            hyp, m = out[i]
            s = scores.loc[cid]
            sheets[sheet].append({
                "id": cid, "source": source, "band": band, "duration": float(durations[i]),
                "badness": round(float(s["badness"]), 5),
                "loss_iter03": round(float(s["loss_iter03"]), 4), "loss_iter02": round(float(s["loss_iter02"]), 4),
                "cer_norm": round(m["cer_norm"], 4), "wer_norm": round(m["wer_norm"], 4),
                "label": texts[i], "hyp": hyp, "audio": decode_audio(ds[i]["audio"]).astype(np.float32),
            })
    rng.shuffle(sheets["flagged"])
    write_sheet(Path(args.out) / "random", "random audit (100 Digital Umuganda + 50 Common Voice)", sheets["random"])
    write_sheet(Path(args.out) / "flagged", "flagged clips (150, mixed score bands)", sheets["flagged"])


if __name__ == "__main__":
    main()
