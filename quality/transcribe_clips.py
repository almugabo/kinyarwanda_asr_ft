"""
Transcribe scored clips with a model (greedy, same settings as evaluate_full.py) and compare with the label.

    python quality/transcribe_clips.py --model <lora or model dir> --tag iter03 --source du --worst 0.05
    python quality/transcribe_clips.py ... --source cv --worst 0.05

--worst F takes the F most suspicious clips of the source (see load_scores). Writes
<TRANSCRIPTS_DIR>/<tag>/<source>/part-NNNN.parquet: id, hyp, cer_norm, wer_norm.
Re-running skips clips already transcribed.

load_scores() and transcribe() are also used by make_review.py.
"""
import argparse
import glob
import os
import time
from pathlib import Path

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import jiwer
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from model import build_messages, decode_audio  # also puts the repo root on sys.path
from config import SCORES_DIR, TARGET_SR, TRANSCRIPTS_DIR
from metrics import normalize

TAGS = ("iter03", "iter02")


def load_scores(source: str) -> pd.DataFrame:
    """One row per scored clip: loss_iter03, loss_iter02, ... and `badness` in [0, 1].

    badness = mean of the clip's percentile rank under both models, within the source
    (1 = the most unlikely transcript for both). Ranks, not raw losses, because the two
    models and the two sources have very different loss scales.
    """
    df = None
    for tag in TAGS:
        part = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{SCORES_DIR}/{tag}/{source}/part-*.parquet")))
        part = part.set_index("id")
        if df is None:
            df = part[["duration", "n_tokens", "punct_per_10w"]].copy()
        df[f"loss_{tag}"] = part["loss"]
        df[f"loss_letters_{tag}"] = part["loss_letters"]
    df["badness"] = sum(df[f"loss_{t}"].rank(pct=True) for t in TAGS) / len(TAGS)
    return df


def max_new_tokens_for(audio) -> int:
    return int(32 + 8 * len(audio) / TARGET_SR)


@torch.inference_mode()
def transcribe_batch(model, processor, audios):
    texts = [processor.apply_chat_template(build_messages(a), tokenize=False, add_generation_prompt=True) for a in audios]
    batch = processor(text=texts, audio=audios, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**batch, max_new_tokens=max(max_new_tokens_for(a) for a in audios),
                         do_sample=False, repetition_penalty=1.05)
    return [t.strip() for t in processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]


def load_model(path, load_in_4bit=False):
    from unsloth import FastModel
    model, processor = FastModel.from_pretrained(path, load_in_4bit=load_in_4bit, dtype=torch.bfloat16,
                                                 max_seq_length=2048)
    FastModel.for_inference(model)
    processor.tokenizer.padding_side = "left"
    return model, processor


def compare(ref: str, hyp: str) -> dict:
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return {"cer_norm": float("nan"), "wer_norm": float("nan")}
    return {"cer_norm": jiwer.cer(r, h or "-"), "wer_norm": jiwer.wer(r, h or "-")}


def transcribe(model, processor, ds, rows, texts, durations, max_audio_s=240, max_batch=32, on_batch=None):
    """Transcribe dataset rows (indices into ds), shortest first. Returns {row: (hyp, metrics)}."""
    from score_clips import length_batches
    rows = sorted(rows, key=lambda i: durations[i])
    out, t0 = {}, time.time()
    for b, batch in enumerate(length_batches(rows, durations, max_audio_s, max_batch)):
        audios = [decode_audio(ds[i]["audio"]) for i in batch]
        for i, hyp in zip(batch, transcribe_batch(model, processor, audios)):
            out[i] = (hyp, compare(texts[i], hyp))
        if on_batch:
            on_batch(out)
        if b % 20 == 0:
            print(f"  {len(out):,}/{len(rows):,} clips  {len(out) / (time.time() - t0):.1f} clips/s", flush=True)
    return out


def main():
    from score_clips import load_source
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--source", choices=["du", "cv"], required=True)
    ap.add_argument("--worst", type=float, default=0.05, help="fraction of most suspicious clips to transcribe")
    ap.add_argument("--part-size", type=int, default=2000)
    args = ap.parse_args()

    out_dir = TRANSCRIPTS_DIR / args.tag / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out_dir.glob("part-*.parquet"):
        done |= set(pq.read_table(f, columns=["id"])["id"].to_pylist())

    scores = load_scores(args.source)
    wanted = set(scores.index[scores["badness"].rank(ascending=False, pct=True) <= args.worst]) - done
    ds, ids, texts, durations = load_source(args.source)
    rows = [i for i, cid in enumerate(ids) if cid in wanted]
    print(f"{args.source}: worst {args.worst:.0%}, {len(done):,} already transcribed, {len(rows):,} to do "
          f"({sum(durations[i] for i in rows) / 3600:.1f} h of audio)", flush=True)
    if not rows:
        return

    model, processor = load_model(args.model)
    part_no, written = len(list(out_dir.glob("part-*.parquet"))), set()

    def flush(out, force=False):
        nonlocal part_no
        new = [i for i in out if i not in written]
        if new and (force or len(new) >= args.part_size):
            recs = [{"id": ids[i], "hyp": out[i][0], **out[i][1]} for i in new]
            pq.write_table(pa.Table.from_pylist(recs), out_dir / f"part-{part_no:04d}.parquet")
            part_no += 1
            written.update(new)

    out = transcribe(model, processor, ds, rows, texts, durations, on_batch=flush)
    flush(out, force=True)
    print(f"done: {len(out):,} clips -> {out_dir}")


if __name__ == "__main__":
    main()
