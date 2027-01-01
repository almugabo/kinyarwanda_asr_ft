"""Write the drop lists from decisions/decisions.json (score-based drop thresholds) and the scores.

    python quality/make_drop_lists.py   -> decisions/drop_du.txt, decisions/drop_cv.txt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DECISIONS_DIR  # noqa: E402
from transcribe_clips import load_scores  # noqa: E402

decisions = json.loads((DECISIONS_DIR / "decisions.json").read_text())
for src, rule in decisions["drop_by_score"].items():
    sc = load_scores(src)
    loss = sc[rule["score"]]
    thr = loss.quantile(1 - rule["top_fraction"])
    drop = sc.index[loss > thr]
    (DECISIONS_DIR / f"drop_{src}.txt").write_text("".join(f"{i}\n" for i in sorted(drop)))
    print(f"{src}: {rule['score']} > {thr:.3f} -> drop {len(drop):,} of {len(sc):,} clips, "
          f"{sc.loc[drop, 'duration'].sum() / 3600:.1f} of {sc['duration'].sum() / 3600:.0f} h")
