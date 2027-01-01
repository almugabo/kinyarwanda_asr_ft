"""Export the answers of the review sheets (ticked [x] clips only) to decisions/review_answers.tsv,
which build_dataset.py reads.

    python quality/export_reviews.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DECISIONS_DIR, REVIEW_DIR  # noqa: E402

HEADER = re.compile(r"^\[(x|X)\] #(\d{3}) ")

answers = []
for sheet in sorted(REVIEW_DIR.glob("*/sheet.txt")):
    manifest = pd.read_csv(sheet.parent / "manifest.tsv", sep="\t").set_index("n")["id"]
    n = None
    for line in sheet.read_text().splitlines():
        m = HEADER.match(line)
        if line.startswith("["):
            n = int(m.group(2)) if m else None
        elif n is not None and line.startswith("answer:"):
            ans = line[len("answer:"):].strip()
            if ans:
                answers.append({"id": manifest[n], "answer": ans})
pd.DataFrame(answers, columns=["id", "answer"]).to_csv(DECISIONS_DIR / "review_answers.tsv", sep="\t", index=False)
print(f"{len(answers)} answers -> {DECISIONS_DIR / 'review_answers.tsv'}")
