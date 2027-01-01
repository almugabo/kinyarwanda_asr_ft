"""
Streaming vs whole-file transcription of the release model on 50 clips per test set.

    .venv-runtime/bin/python release/test_streaming.py .
"""
import json, sys, numpy as np, soundfile as sf
from pathlib import Path
from tinyasr import Model, Commit
R=Path(sys.argv[1]); REPO=R/"release/TinyASR-Kinyarwanda-v1"
sys.path.insert(0,str(R.resolve().parents[1]/"quality")); from metrics import compute_metrics
m=Model(REPO/"TinyASR-Kinyarwanda-v1.tzf.gz", vad=REPO/"silero_vad.onnx.gz", offline=True, threads=1)
for name in ("du_test_balanced","cv_test"):
    rows=[json.loads(l) for l in open(R/f"data/{name}.jsonl")]; rows=rows[::len(rows)//50][:50]
    hyps=[]
    for r in rows:
        a,sr=sf.read(r["audio"],dtype="int16"); assert sr==16000
        pcm=a.tobytes(); words=[]
        with m.stream(language="sq") as s:
            for i in range(0,len(pcm),5120):
                words+=[w for e in s.push(pcm[i:i+5120]) if isinstance(e,Commit) for w in e.words]
            words+=[w for e in s.finish() if isinstance(e,Commit) for w in e.words]
        hyps.append(" ".join(w.text for w in words))
    off=[m.transcribe(r["audio"],language="sq").text for r in rows]
    ref=[r["text"] for r in rows]
    print(name,"stream WER norm %.4f raw %.4f | offline %.4f raw %.4f"%(compute_metrics(ref,hyps)["wer_norm"],compute_metrics(ref,hyps)["wer_raw"],compute_metrics(ref,off)["wer_norm"],compute_metrics(ref,off)["wer_raw"]))
    print("  STREAM",hyps[0][:140]); print("  OFFLINE",off[0][:140])
