"""
Evaluate a model on the test split of kinyarwanda_asr_clean_v1 (same sets and decoding as model v1).

    .venv/bin/python evaluate.py --model runs/ft_v1/model --tag ft_v1
    .venv/bin/python evaluate.py --model runs/ft_v1/model --tag ft_v1_4bit --load-in-4bit
    .venv/bin/python evaluate.py --model ../06_.../runs/v1_r64/lora --tag v1_r64        # a LoRA adapter works too

--model is a full model folder or a LoRA adapter folder. Test sets (references = the cleaned `text`):
  du_test_balanced  DU, up to 300 clips per domain (iteration 03's main test set)
  du_test600        DU, iteration 02's test set
  cv_test           CV_TEST_SIZE random clips of the Common Voice test split (speakers never in training)
Writes results/<tag>/<set>/metrics.json and predictions.jsonl. Decoding: greedy, repetition penalty
1.05, clips sorted by length and batched by total audio (like the app).
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

import torch

from common import DU_SOURCE, SPLITS_DIR, TARGET_SR, build_messages, decode_audio, load_splits
from metrics import compute_metrics, per_utterance

CV_TEST_SIZE = 2000
SETS = ("du_test_balanced", "du_test600", "cv_test")


def load_model(path, load_in_4bit=False):
    from unsloth import FastModel
    model, processor = FastModel.from_pretrained(path, load_in_4bit=load_in_4bit, dtype=torch.bfloat16,
                                                 max_seq_length=2048)
    FastModel.for_inference(model)
    processor.tokenizer.padding_side = "left"
    return model, processor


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


@torch.inference_mode()
def transcribe_batch(model, processor, audios):
    texts = [processor.apply_chat_template(build_messages(a), tokenize=False, add_generation_prompt=True) for a in audios]
    batch = processor(text=texts, audio=audios, return_tensors="pt", padding=True).to(model.device)
    max_new = max(int(32 + 8 * len(a) / TARGET_SR) for a in audios)
    out = model.generate(**batch, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    return [t.strip() for t in processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]


def transcribe(model, processor, ds, rows, durations, max_audio_s=240, max_batch=32):
    """{row: hypothesis} for dataset rows, shortest first."""
    out, t0 = {}, time.time()
    for b, batch in enumerate(length_batches(sorted(rows, key=lambda i: durations[i]), durations, max_audio_s, max_batch)):
        audios = [decode_audio(ds[i]["audio"]) for i in batch]
        out.update(zip(batch, transcribe_batch(model, processor, audios)))
        if b % 20 == 0:
            print(f"  {len(out):,}/{len(rows):,} clips  {len(out) / (time.time() - t0):.1f} clips/s", flush=True)
    return out


def test_rows(ds, name):
    m = ds.select_columns(["id", "source"]).to_pandas()
    if name == "cv_test":
        return m[m["source"] != DU_SOURCE].sample(CV_TEST_SIZE, random_state=0).index.tolist()
    ids = {"du_" + i for i in json.loads((SPLITS_DIR / f"{name.removeprefix('du_')}.json").read_text())}
    return m.index[m["id"].isin(ids)].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    ap.add_argument("--load-in-4bit", action="store_true")
    args = ap.parse_args()

    ds = load_splits("test")["test"]
    durations = list(ds["duration"])
    model, processor = load_model(args.model, args.load_in_4bit)
    for name in args.sets:
        rows = test_rows(ds, name)
        t0 = time.time()
        hyps = transcribe(model, processor, ds, rows, durations)
        elapsed = time.time() - t0
        preds = []
        for i in rows:
            r = ds[i]
            preds.append({"id": r["id"], "domain": r["domain"], "gender": r["gender"], "age": r["age"],
                          "ref": r["text"], "hyp": hyps[i], **per_utterance(r["text"], hyps[i])})
        audio_s = sum(durations[i] for i in rows)
        metrics = compute_metrics([p["ref"] for p in preds], [p["hyp"] for p in preds])
        metrics.update({"set": name, "audio_hours": audio_s / 3600, "rtf": elapsed / audio_s,
                        "loops_or_runaway": sum(len(p["hyp"]) > 2 * len(p["ref"]) + 50 for p in preds)})
        for key in ("domain", "gender", "age"):
            groups = defaultdict(list)
            for p in preds:
                groups[p[key] or "-"].append(p)
            metrics[f"by_{key}"] = {
                k: {"n": len(v), **{m: round(x, 4) for m, x in compute_metrics([p["ref"] for p in v], [p["hyp"] for p in v]).items()
                                    if m in ("wer_raw", "wer_norm", "cer_norm", "punct_f1")}}
                for k, v in sorted(groups.items())}
        out_dir = Path("results") / args.tag / name
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "predictions.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"{name}: n={len(preds)}  WER raw {metrics['wer_raw']:.4f}  WER norm {metrics['wer_norm']:.4f}  "
              f"CER norm {metrics['cer_norm']:.4f}  punct F1 {metrics['punct_f1']:.4f}  loops {metrics['loops_or_runaway']}",
              flush=True)


if __name__ == "__main__":
    main()
