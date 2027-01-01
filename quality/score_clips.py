"""
Score every training clip: how unlikely is its transcript for a model? (forward pass only, no generation)

    python quality/score_clips.py --model <lora or model dir> --tag iter03 --source du
    python quality/score_clips.py --model <lora or model dir> --tag iter02 --source cv
    ... --limit 300    # quick test (written to scores_test/)

Sources: du = Digital Umuganda train split (as cleaned by clean.py: the text we would train on),
         cv = the converted Common Voice selection (commonvoice/data/*.parquet).

Writes <SCORES_DIR>/<tag>/<source>/part-NNNN.parquet, one row per clip:
  id, duration, n_tokens, loss (mean per transcript token, incl. end of turn),
  loss_letters (same, only tokens containing letters/digits: "wrong words" without punctuation),
  n_letter_tokens, punct_per_10w.
Re-running skips clips already scored, so an interrupted run just continues.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import torch
from unsloth import FastModel  # must be imported before transformers

import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader

from model import build_messages, decode_audio  # also puts the repo root on sys.path
from config import CV_DATA_DIR, DU_DIR, HF_CACHE_DIR, MAX_AUDIO_SECONDS, SCORES_DIR
from dataset.clean import clean_text

PUNCT = re.compile(r"[.,;:!?\"()]")


def load_source(source: str):
    """HF dataset with columns id, text, duration, audio (raw bytes)."""
    from datasets import Audio, load_dataset
    if source == "du":
        ds = load_dataset("parquet", data_files={"train": f"{DU_DIR}/train-*.parquet"},
                          split="train", cache_dir=str(HF_CACHE_DIR))
        ds = ds.cast_column("audio", Audio(decode=False))
        ids = ["du_" + i for i in ds["audio_id"]]
        texts = [clean_text(t) if t and t.strip() else "" for t in ds["transcription"]]
        durations = list(ds["audio_duration"])
    else:
        ds = load_dataset("parquet", data_files={"train": f"{CV_DATA_DIR}/part-*.parquet"},
                          split="train", cache_dir=str(HF_CACHE_DIR))
        ds = ds.cast_column("audio", Audio(decode=False))
        ids, texts, durations = list(ds["id"]), list(ds["text"]), list(ds["duration"])
    return ds, ids, texts, durations


def length_batches(order, durations, max_audio_s, max_batch):
    """Clips sorted by length, grouped so each batch holds about max_audio_s seconds of audio."""
    batch, longest = [], 0.0
    for i in order:
        longest = max(longest, durations[i])
        if batch and (longest * (len(batch) + 1) > max_audio_s or len(batch) >= max_batch):
            yield batch
            batch, longest = [], durations[i]
        batch.append(i)
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--source", choices=["du", "cv"], required=True)
    ap.add_argument("--max-audio-s", type=float, default=320, help="seconds of audio per batch")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part-size", type=int, default=20000, help="clips per output file")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = (SCORES_DIR.with_name("scores_test") if args.limit else SCORES_DIR) / args.tag / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out_dir.glob("part-*.parquet"):
        done |= set(pq.read_table(f, columns=["id"])["id"].to_pylist())

    ds, ids, texts, durations = load_source(args.source)
    todo = [i for i in range(len(ds)) if ids[i] not in done and texts[i] and durations[i] <= MAX_AUDIO_SECONDS]
    if args.limit:
        todo = todo[::max(1, len(todo) // args.limit)][:args.limit]
    todo.sort(key=lambda i: durations[i])
    print(f"{args.source}: {len(ds):,} clips, {len(done):,} already scored, {len(todo):,} to score "
          f"({sum(durations[i] for i in todo) / 3600:.0f} h of audio)", flush=True)
    if not todo:
        return

    model, processor = FastModel.from_pretrained(args.model, load_in_4bit=False, dtype=torch.bfloat16,
                                                 max_seq_length=2048)
    FastModel.for_inference(model)
    tok = processor.tokenizer
    tok.padding_side = "left"  # transcripts end every row at the same position -> keep only the tail logits
    header = tok("<|turn>model\n", add_special_tokens=False)["input_ids"]
    end_id = tok.convert_tokens_to_ids("<turn|>")
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    has_letters = torch.tensor([bool(t) and any(c.isalnum() for c in t) and not t.startswith("<") for t in vocab],
                               device=model.device)

    def collate(batch_idx):
        rows = [ds[i] for i in batch_idx]
        audios = [decode_audio(r["audio"]) for r in rows]
        chats = [processor.apply_chat_template(build_messages(a, texts[i]), tokenize=False)
                 for a, i in zip(audios, batch_idx)]
        enc = processor(text=chats, audio=audios, return_tensors="pt", padding=True)
        spans = []  # (start, end) of transcript tokens incl. <turn|>, counted from the end of the row
        n = len(header)
        for ids_row in enc["input_ids"].tolist():
            s = next(j + n for j in range(len(ids_row) - n, -1, -1) if ids_row[j:j + n] == header)
            e = ids_row.index(end_id, s)
            spans.append((len(ids_row) - s, len(ids_row) - e - 1))
        return batch_idx, enc, spans

    batches = list(length_batches(todo, durations, args.max_audio_s, args.max_batch))
    loader = DataLoader(batches, batch_size=None, collate_fn=collate, num_workers=args.workers,
                        prefetch_factor=4 if args.workers else None)
    part_no = len(list(out_dir.glob("part-*.parquet")))
    rows, t0, n_done = [], time.time(), 0

    def flush():
        nonlocal rows, part_no
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), out_dir / f"part-{part_no:04d}.parquet")
            part_no += 1
            rows = []

    for b, (batch_idx, enc, spans) in enumerate(loader):
        enc = enc.to(model.device)
        keep = max(s for s, _ in spans) + 1
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=keep).logits  # (B, keep, V)
        input_ids = enc["input_ids"]
        L = input_ids.shape[1]
        for r, (i, (s_back, e_back)) in enumerate(zip(batch_idx, spans)):
            tgt = input_ids[r, L - s_back:L - e_back]  # transcript tokens + <turn|>
            # logits at position p predict token p+1; kept logits cover positions L-keep .. L-1
            lg = logits[r, keep - s_back - 1:keep - e_back - 1].float()
            nll = torch.nn.functional.cross_entropy(lg, tgt, reduction="none")
            letters = has_letters[tgt]
            words = max(1, len(texts[i].split()))
            rows.append({
                "id": ids[i], "duration": float(durations[i]), "n_tokens": int(len(tgt)),
                "loss": float(nll.mean()),
                "loss_letters": float(nll[letters].mean()) if letters.any() else float("nan"),
                "n_letter_tokens": int(letters.sum()),
                "punct_per_10w": 10 * len(PUNCT.findall(texts[i])) / words,
            })
        n_done += len(batch_idx)
        if len(rows) >= args.part_size:
            flush()
        if b % 50 == 0:
            el = time.time() - t0
            print(f"  {n_done:,}/{len(todo):,} clips  {n_done / el:.1f} clips/s  "
                  f"eta {(len(todo) - n_done) / max(n_done / el, 1e-9) / 3600:.1f} h", flush=True)
    flush()
    el = time.time() - t0
    summary = {"model": args.model, "source": args.source, "scored": n_done, "seconds": round(el)}
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"done: {n_done:,} clips in {el / 60:.0f} min -> {out_dir}")


if __name__ == "__main__":
    main()
