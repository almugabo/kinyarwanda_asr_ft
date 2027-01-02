#!/usr/bin/env python3
"""Zero-touch Trackio sidecar watcher for TinyASR Kinyarwanda v2.

Tails Icefall float + QAT training logs and logs metrics + GPU telemetry to Hugging Face Trackio.
Also logs final DU/CV evaluation metrics once results/<tag>/*/metrics.json exist.

Usage:
  v2/.venv-trackio/bin/python v2/scripts/trackio_watcher.py \
      --project tinyasr-kinyarwanda-v2 --name full_v2_1pass \
      --float-log v2/logs/full_v2_1pass_float.log \
      --qat-log v2/logs/full_v2_1pass_qat.log \
      --start-step 1000 --end-step 19000 --qat-steps 1500 \
      --eval-dir v2/results/full_v2_1pass_int4
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import trackio

RE_TRAIN = re.compile(
    r"Epoch\s+(?P<epoch>\d+),\s+batch\s+(?P<batch>\d+),\s+"
    r"loss\[loss=(?P<loss>[0-9.eE+-]+),\s*simple_loss=(?P<simple>[0-9.eE+-]+),\s*pruned_loss=(?P<pruned>[0-9.eE+-]+).*?\],\s*"
    r"tot_loss\[loss=(?P<tot_loss>[0-9.eE+-]+),\s*simple_loss=(?P<tot_simple>[0-9.eE+-]+),\s*pruned_loss=(?P<tot_pruned>[0-9.eE+-]+).*?\],\s*"
    r"batch size:\s*(?P<bs>\d+),\s*lr:\s*(?P<lr>[0-9.eE+-]+),\s*grad_scale:\s*(?P<gs>[0-9.eE+-]+)"
)
RE_VALID = re.compile(
    r"Epoch\s+(?P<epoch>\d+),\s+validation:\s+"
    r"loss=(?P<loss>[0-9.eE+-]+),\s*simple_loss=(?P<simple>[0-9.eE+-]+),\s*pruned_loss=(?P<pruned>[0-9.eE+-]+)"
)
RE_START_BATCH = re.compile(r"--start-batch\s+(\d+)")


def gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        util, mem_u, mem_t, temp, pwr = [float(x.strip()) for x in out.split(",")]
        return {
            "gpu/util_pct": util,
            "gpu/mem_used_gb": round(mem_u / 1024.0, 2),
            "gpu/temp_c": temp,
            "gpu/power_w": pwr,
        }
    except Exception:
        return {}


def parse_log_file(path: Path, phase: str, default_offset: int, seen_train: set, seen_val: set, run_obj, start_t: float):
    """Parse any newly appended lines from `path` and log unseen steps to Trackio."""
    if not path.exists():
        return 0
    logged = 0
    offset = default_offset
    last_step = default_offset
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ms = RE_START_BATCH.search(line)
            if ms:
                offset = int(ms.group(1))
                continue
            mt = RE_TRAIN.search(line)
            if mt:
                step = offset + int(mt.group("batch"))
                last_step = step
                key = (phase, step)
                if key not in seen_train:
                    seen_train.add(key)
                    metrics = {
                        f"{phase}/loss": float(mt.group("loss")),
                        f"{phase}/simple_loss": float(mt.group("simple")),
                        f"{phase}/pruned_loss": float(mt.group("pruned")),
                        f"{phase}/tot_loss": float(mt.group("tot_loss")),
                        f"{phase}/tot_simple_loss": float(mt.group("tot_simple")),
                        f"{phase}/tot_pruned_loss": float(mt.group("tot_pruned")),
                        f"{phase}/batch_size": int(mt.group("bs")),
                        f"{phase}/lr": float(mt.group("lr")),
                        f"{phase}/grad_scale": float(mt.group("gs")),
                        "phase": 1 if phase == "qat" else 0,
                    }
                    # Also expose unified top-level curves
                    metrics["train/loss"] = metrics[f"{phase}/loss"]
                    metrics["train/pruned_loss"] = metrics[f"{phase}/pruned_loss"]
                    metrics["train/lr"] = metrics[f"{phase}/lr"]
                    trackio.log(metrics, step=step)
                    logged += 1
                continue
            mv = RE_VALID.search(line)
            if mv:
                step = last_step
                key = (phase, step)
                if key not in seen_val:
                    seen_val.add(key)
                    metrics = {
                        f"{phase}/valid_loss": float(mv.group("loss")),
                        f"{phase}/valid_simple_loss": float(mv.group("simple")),
                        f"{phase}/valid_pruned_loss": float(mv.group("pruned")),
                        "valid/loss": float(mv.group("loss")),
                        "valid/pruned_loss": float(mv.group("pruned")),
                    }
                    trackio.log(metrics, step=step)
                    logged += 1
    return logged


def log_eval_if_ready(eval_dir: Path, final_step: int, logged_evals: set) -> bool:
    if not eval_dir or not eval_dir.exists():
        return False
    any_new = False
    for ds in ("du_test_balanced", "cv_test"):
        mp = eval_dir / ds / "metrics.json"
        if mp.exists() and ds not in logged_evals:
            m = json.loads(mp.read_text(encoding="utf-8"))
            short = "du" if "du" in ds else "cv"
            rtf = m.get("rtf_1_thread", 0.0)
            trackio.log({
                f"eval/{short}_wer_norm": m["wer_norm"],
                f"eval/{short}_wer_raw": m["wer_raw"],
                f"eval/{short}_cer_norm": m["cer_norm"],
                f"eval/{short}_punct_f1": m.get("punct_f1", 0.0),
                f"eval/{short}_empty": m.get("empty", 0),
                f"eval/{short}_xrt_1t": round(1.0 / rtf, 2) if rtf > 0 else 0.0,
            }, step=final_step)
            logged_evals.add(ds)
            any_new = True
    return any_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="tinyasr-kinyarwanda-v2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--space-id", default=None)
    ap.add_argument("--float-log", type=Path, required=True)
    ap.add_argument("--qat-log", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--start-step", type=int, default=1000)
    ap.add_argument("--end-step", type=int, default=19000)
    ap.add_argument("--qat-steps", type=int, default=1500)
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--once", action="store_true", help="Parse current logs once and exit")
    ap.add_argument("--stop-file", type=Path, default=None, help="Exit cleanly once this sentinel file appears")
    a = ap.parse_args()

    cfg = {
        "base_model": "almugabo/TinyASR-Kinyarwanda-v1 (warm-start)",
        "tokenizer": "native rw BPE 1024 (ASCII, 1056 vocab)",
        "langs": "rw",
        "start_step": a.start_step,
        "end_step": a.end_step,
        "qat_steps": a.qat_steps,
        "max_duration": 300,
        "lr_scale": 0.30,
        "speed_perturb": "0.9,1.1:0.5",
    }
    init_kw = dict(project=a.project, name=a.name, config=cfg, resume="allow", auto_log_gpu=False)
    if a.space_id:
        init_kw["space_id"] = a.space_id
    run_obj = trackio.init(**init_kw)
    print(f"[trackio] Initialized project={a.project} run={a.name} space={a.space_id or 'local'}", flush=True)

    seen_train, seen_val, logged_evals = set(), set(), set()
    t0 = time.time()
    last_gpu_t = 0.0
    final_step = a.end_step + a.qat_steps

    while True:
        parse_log_file(a.float_log, "float", a.start_step, seen_train, seen_val, run_obj, t0)
        parse_log_file(a.qat_log, "qat", a.end_step, seen_train, seen_val, run_obj, t0)
        log_eval_if_ready(a.eval_dir, final_step, logged_evals)

        if not a.once and (time.time() - last_gpu_t >= 30.0):
            gs = gpu_stats()
            if gs:
                cur_step = max((s for _, s in seen_train), default=a.start_step)
                trackio.log(gs, step=cur_step)
            last_gpu_t = time.time()

        if a.once:
            break
        if a.stop_file and a.stop_file.exists():
            # Final sweep before exiting
            parse_log_file(a.float_log, "float", a.start_step, seen_train, seen_val, run_obj, t0)
            parse_log_file(a.qat_log, "qat", a.end_step, seen_train, seen_val, run_obj, t0)
            log_eval_if_ready(a.eval_dir, final_step, logged_evals)
            print("[trackio] Stop sentinel detected; flushed final metrics.", flush=True)
            break
        time.sleep(a.poll_s)

    trackio.finish()
    print(f"[trackio] Done. Logged {len(seen_train)} train pts, {len(seen_val)} val pts, evals={sorted(logged_evals)}.", flush=True)


if __name__ == "__main__":
    main()
