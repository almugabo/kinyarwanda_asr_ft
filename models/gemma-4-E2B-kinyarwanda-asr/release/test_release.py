"""
Check the release folder the way a Hugging Face user would load it, with none of this project's code for
inference: plain transformers (GPU or CPU) or Unsloth 4-bit. Transcribes test clips and prints WER,
speed and peak memory, to compare with evaluate.py and to fill the model card's requirements table.

    PY=python
    $PY release/test_release.py                                    # transformers, bf16, GPU
    $PY release/test_release.py --backend unsloth                  # Unsloth, 4-bit, GPU
    $PY release/test_release.py --device cpu --n 16 --batch 4      # transformers, bf16, CPU only
    $PY release/test_release.py --audio path/to/audio.mp3

Each test set uses the same --n clips spread evenly over evaluate.py's test rows (every k-th clip).
"""
import argparse
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "gemma-4-E2B-kinyarwanda-asr"
PROMPT = "Transcribe this Kinyarwanda audio with correct punctuation and capitalization."


def load(backend, device, dtype):
    """(model, processor) as in the model card's examples."""
    if backend == "unsloth":
        from unsloth import FastModel  # must be imported before transformers
        model, processor = FastModel.from_pretrained(str(MODEL), load_in_4bit=True)
        FastModel.for_inference(model)
        processor.tokenizer.padding_side = "left"
        return model, processor
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=getattr(torch, dtype), device_map=device)
    return model, processor


def transcribe(model, processor, audios):
    """The model card's example, batched: 16 kHz mono float arrays, at most 30 s each."""
    messages = [[{"role": "user", "content": [{"type": "audio", "audio": a}, {"type": "text", "text": PROMPT}]}]
                for a in audios]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
    max_new = max(int(32 + 8 * len(a) / 16000) for a in audios)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
    return [t.strip() for t in processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["transformers", "unsloth"], default="transformers")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16", help="transformers only")
    ap.add_argument("--n", type=int, default=64, help="clips per test set")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--audio", help="also transcribe the first 30 s of this file (timed on its own)")
    args = ap.parse_args()
    if args.backend == "unsloth" and args.device == "cpu":
        sys.exit("Unsloth 4-bit needs an NVIDIA GPU")

    t0 = time.time()
    model, processor = load(args.backend, args.device, args.dtype)
    import librosa
    import torch
    sys.path.insert(0, str(HERE.parent))
    from common import decode_audio, load_splits  # test data only
    from evaluate import test_rows
    from metrics import compute_metrics
    print(f"{args.backend} on {args.device} ({'4-bit' if args.backend == 'unsloth' else args.dtype}), "
          f"{torch.get_num_threads()} CPU threads, loaded in {time.time() - t0:.0f} s")

    if args.audio:
        audio, _ = librosa.load(args.audio, sr=16000, mono=True, duration=30)
        transcribe(model, processor, [audio[:16000]])  # warm-up
        t0 = time.time()
        text = transcribe(model, processor, [audio])[0]
        print(f"\n{args.audio}, first {len(audio) / 16000:.0f} s, alone: {time.time() - t0:.1f} s\n{text}\n")

    ds = load_splits("test")["test"]
    for name in ("du_test_balanced", "cv_test"):
        all_rows = test_rows(ds, name)
        rows = all_rows[:: max(1, len(all_rows) // args.n)][: args.n]
        refs, hyps, seconds, t0 = [], [], 0.0, time.time()
        for i in range(0, len(rows), args.batch):
            batch = [ds[r] for r in rows[i:i + args.batch]]
            audios = [decode_audio(b["audio"]) for b in batch]
            hyps += transcribe(model, processor, audios)
            refs += [b["text"] for b in batch]
            seconds += sum(len(a) for a in audios) / 16000
        wall = time.time() - t0
        m = compute_metrics(refs, hyps)
        print(f"{name}: {len(rows)} clips, {seconds / 60:.1f} min audio, WER norm {m['wer_norm']:.4f}, "
              f"WER raw {m['wer_raw']:.4f}, {wall:.0f} s = {seconds / wall:.1f}x real time")

    if args.device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved")
    print(f"peak RAM (process) {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")


if __name__ == "__main__":
    main()
