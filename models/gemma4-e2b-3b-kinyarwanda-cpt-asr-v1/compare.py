"""Side-by-side comparison across ASR iterations 03, 05 (ft_v1), and 06 (cpt_asr_v1)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_DIRS = sorted(HERE.parent.glob("*/results"))  # every model in this repo
SETS = ("du_test_balanced", "du_test600", "cv_test")
COLS = (
    ("wer_norm", "WER norm"),
    ("wer_raw", "WER raw"),
    ("cer_norm", "CER norm"),
    ("punct_f1", "punct F1"),
    ("loops_or_runaway", "loops"),
)


def main():
    for name in SETS:
        print(f"\n{name}")
        print(f"  {'model':<22}" + "".join(f"{label:>10}" for _, label in COLS) + f"{'RTF':>9}")
        for results in RESULT_DIRS:
            for f in sorted(results.glob(f"*/{name}/metrics.json")):
                m = json.loads(f.read_text())
                cells = "".join(f"{'-':>10}" if m.get(k) is None else f"{m[k]:>10}" if isinstance(m[k], int) else f"{m[k]:>10.4f}" for k, _ in COLS)
                rtf = f"{m['rtf']:>9.4f}" if "rtf" in m else f"{'-':>9}"
                print(f"  {f.parent.parent.name:<22}{cells}{rtf}")


if __name__ == "__main__":
    main()
