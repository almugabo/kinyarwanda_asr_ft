"""Score a .tzf(.gz) model on CPU with the real TinyASR runtime (VAD + beam search), one process per core.

Same clips, references and metrics.py as iterations 05/06.
Usage: .venv-runtime/bin/python scripts/evaluate.py --model exports/x.tzf.gz --tag x [--sets du_test_balanced] [--limit 200]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "quality"))  # repo metrics.py
from metrics import compute_metrics  # noqa: E402

MODEL = None


def init(path):
    global MODEL
    from tinyasr import Model
    MODEL = Model(Path(path), vad=ROOT / "vendor/tinyasr/models/silero_vad.onnx.gz", offline=True, threads=1)


def run(job):
    row, lang = job
    t0 = time.perf_counter()
    hyp = MODEL.transcribe(row["audio"], language=lang).text
    return {"id": row["id"], "ref": row["text"], "hyp": hyp, "s": time.perf_counter() - t0, "audio_s": row["duration_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lang", default="sq")
    ap.add_argument("--sets", nargs="+", default=["du_test_balanced", "cv_test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.model,)) as ex:
        for name in a.sets:
            rows = [json.loads(l) for l in open(ROOT / f"data/{name}.jsonl")][: a.limit]
            preds = list(ex.map(run, [(r, a.lang) for r in rows], chunksize=4))
            m = compute_metrics([p["ref"] for p in preds], [p["hyp"] for p in preds])
            m["empty"] = sum(not p["hyp"].strip() for p in preds)
            m["rtf_1_thread"] = sum(p["s"] for p in preds) / sum(p["audio_s"] for p in preds)
            out = ROOT / "results" / a.tag / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps(m, indent=2))
            with open(out / "predictions.jsonl", "w") as f:
                f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
            print(f"{a.tag} {name}: n={m['n']} WER norm {m['wer_norm']:.4f} raw {m['wer_raw']:.4f} CER norm {m['cer_norm']:.4f} "
                  f"punct F1 {m['punct_f1']:.3f} empty {m['empty']} RTF(1 thread) {m['rtf_1_thread']:.4f}", flush=True)
            for p in preds[:2]:
                print("  REF", p["ref"][:160], "\n  HYP", p["hyp"][:160], flush=True)


if __name__ == "__main__":
    main()
