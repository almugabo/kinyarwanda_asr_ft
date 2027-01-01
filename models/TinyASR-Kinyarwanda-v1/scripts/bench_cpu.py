"""CPU speed and peak RAM of the TinyASR runtime on N pinned cores: 30 test clips + 120 s of radio (same as the w2v-BERT benchmark).
Usage: taskset -c 0-$((N-1)) .venv-runtime/bin/python scripts/bench_cpu.py MODEL.tzf.gz N RADIO.wav"""
import json, resource, sys, time
from pathlib import Path
from tinyasr import Model
R = Path(__file__).resolve().parents[1]
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
t = time.perf_counter()
m = Model(Path(sys.argv[1]), vad=R / "vendor/tinyasr/models/silero_vad.onnx.gz", offline=True, threads=int(sys.argv[2]))
load = time.perf_counter() - t
rows = [json.loads(l) for l in open(R / "data/du_test_balanced.jsonl")][:30]
m.transcribe(rows[0]["audio"], language="sq")
t = time.perf_counter()
for r in rows:
    m.transcribe(r["audio"], language="sq")
short = (time.perf_counter() - t) / sum(r["duration_s"] for r in rows)
t = time.perf_counter()
text = m.transcribe(sys.argv[3], language="sq").text
print(f"cores {sys.argv[2]}  load {load:.2f}s  RTF clips {short:.4f} ({1/short:.0f}x)  RTF radio {(time.perf_counter()-t)/120:.4f} ({120/(time.perf_counter()-t):.0f}x)  peak RAM {rss():.0f} MB")
if sys.argv[2] == "4": print(text[:700])
