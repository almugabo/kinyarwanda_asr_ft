"""
Check the release folder the way a Hugging Face user would use it: the `tinyasr` package from PyPI and only the
files in release/TinyASR-Kinyarwanda-v1/. Transcribes test clips and prints WER, speed and peak RAM.

    .venv-runtime/bin/python release/test_release.py                               # 1 thread, language sq
    taskset -c 0-3 .venv-runtime/bin/python release/test_release.py --threads 4    # pinned to 4 cores
    .venv-runtime/bin/python release/test_release.py --language auto               # no language given
    .venv-runtime/bin/python release/test_release.py --model exports/x.tzf.gz      # another model file

Each test set uses --n clips spread evenly over the set (every k-th clip).
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

from tinyasr import Model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE / "TinyASR-Kinyarwanda-v1"
sys.path.insert(0, str(ROOT.parents[1] / "quality"))  # repo metrics.py
from metrics import compute_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO / "TinyASR-Kinyarwanda-v1.tzf.gz"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--language", default="sq", help="'auto' passes no language")
    ap.add_argument("--n", type=int, default=200, help="clips per test set")
    ap.add_argument("--audio", help="also transcribe this file and print the text with the first word timestamps")
    a = ap.parse_args()
    lang = None if a.language == "auto" else a.language

    t0 = time.perf_counter()
    model = Model(Path(a.model), vad=REPO / "silero_vad.onnx.gz", offline=True, threads=a.threads)
    print(f"{Path(a.model).name}: languages {model.languages}, {a.threads} thread(s), language={lang}, "
          f"loaded in {time.perf_counter() - t0:.2f} s")

    if a.audio:
        t0 = time.perf_counter()
        result = model.transcribe(a.audio, language=lang)
        print(f"\n{a.audio}: {time.perf_counter() - t0:.1f} s\n{result.text}")
        print([(round(w.start, 2), round(w.end, 2), w.text) for w in result.words[:8]], "\n")

    for name in ("du_test_balanced", "cv_test"):
        rows = [json.loads(line) for line in open(ROOT / f"data/{name}.jsonl")]
        rows = rows[:: max(1, len(rows) // a.n)][: a.n]
        model.transcribe(rows[0]["audio"], language=lang)  # warm-up
        hyps, t0 = [], time.perf_counter()
        for r in rows:
            hyps.append(model.transcribe(r["audio"], language=lang).text)
        wall = time.perf_counter() - t0
        seconds = sum(r["duration_s"] for r in rows)
        m = compute_metrics([r["text"] for r in rows], hyps)
        empty = sum(not h.strip() for h in hyps)
        print(f"{name}: {len(rows)} clips, {seconds / 60:.1f} min audio, WER norm {m['wer_norm']:.4f}, "
              f"WER raw {m['wer_raw']:.4f}, empty {empty}, {seconds / wall:.0f}x real time")
        for r, h in list(zip(rows, hyps))[:1]:
            print(f"  REF {r['text'][:150]}\n  HYP {h[:150]}")
    print(f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    main()
