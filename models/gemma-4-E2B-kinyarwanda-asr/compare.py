"""
Table of test results for every evaluated model: this folder's results/ and iteration 04's
(iter03 = LoRA of iteration 03, v1_r64 = LoRA on the clean dataset, once trained).

    .venv/bin/python compare.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_DIRS = sorted(HERE.parent.glob("*/results"))  # every model in this repo
SETS = ("du_test_balanced", "du_test600", "cv_test")
COLS = (("wer_norm", "WER norm"), ("wer_raw", "WER raw"), ("cer_norm", "CER norm"), ("punct_f1", "punct F1"),
        ("loops_or_runaway", "loops"))


def main():
    for name in SETS:
        print(f"\n{name}")
        print(f"  {'model':<18}" + "".join(f"{label:>10}" for _, label in COLS))
        for results in RESULT_DIRS:
            for f in sorted(results.glob(f"*/{name}/metrics.json")):
                m = json.loads(f.read_text())
                cells = "".join(f"{'-':>10}" if m.get(k) is None else f"{m[k]:>10}" if isinstance(m[k], int) else f"{m[k]:>10.4f}" for k, _ in COLS)
                print(f"  {f.parent.parent.name:<18}{cells}")


if __name__ == "__main__":
    main()
