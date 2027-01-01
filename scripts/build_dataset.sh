#!/usr/bin/env bash
# Rebuild kinyarwanda_asr_clean_v1 from the two original downloads. Every step skips work already done,
# so re-running after an interruption continues.
#
#   AUTHOR="Your Name" bash scripts/build_dataset.sh
#
# Paths: config.py (default: ./data in this repo; override with KIN_DATA_ROOT or the per-path variables).
# Needs about 400 GB free: downloads 170 GB, Common Voice working files 60 GB, the release 75 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
WORKERS="${WORKERS:-$(nproc)}"

eval "$("$PY" - <<'EOF'
import config as c
for k in ("DU_DIR", "CV_ARCHIVE", "CV_RELEASE", "CV_WORK", "CV_META_DIR", "CV_CLIPS_DIR", "RELEASE_DIR"):
    print(f'{k}="{getattr(c, k)}"')
EOF
)"
UNPACK=(-xzf)
if command -v pigz > /dev/null; then UNPACK=(--use-compress-program=pigz -xf); fi

echo "=== 1/6 Digital Umuganda download   $(date)"
if ! ls "$DU_DIR"/train-*.parquet > /dev/null 2>&1; then
    hf download badrex/kinyarwanda-speech-1000h --repo-type dataset --local-dir "$(dirname "$DU_DIR")"
fi

echo "=== 2/6 Common Voice metadata   $(date)"
if [[ ! -f "$CV_ARCHIVE" ]]; then
    echo "Common Voice archive missing: $CV_ARCHIVE"
    echo "Download 'Common Voice Scripted Speech 28.0 - Kinyarwanda' from the Mozilla Data Collective"
    echo "(https://mozilladatacollective.com/datasets/cmxnx240r00fz07o01edfcqie, needs an account and"
    echo "accepting its terms) and save it there, or point KIN_CV_ARCHIVE at it."
    exit 1
fi
if [[ ! -f "$CV_META_DIR/validated.tsv" ]]; then
    mkdir -p "$CV_WORK/meta"
    P="$CV_RELEASE/rw"
    tar "${UNPACK[@]}" "$CV_ARCHIVE" -C "$CV_WORK/meta" --occurrence=1 \
        "$P/clip_durations.tsv" "$P/dev.tsv" "$P/test.tsv" "$P/train.tsv" "$P/validated.tsv" "$P/reported.tsv"
fi

echo "=== 3/6 select complete sentences   $(date)"
"$PY" dataset/select_commonvoice.py

echo "=== 4/6 extract the selected clips   $(date)"
N_WANT=$(wc -l < "$CV_WORK/members.txt")
N_HAVE=$(find "$CV_CLIPS_DIR" -name '*.mp3' 2>/dev/null | wc -l)
if [[ "$N_HAVE" -lt "$N_WANT" ]]; then
    mkdir -p "$CV_WORK/raw"
    tar "${UNPACK[@]}" "$CV_ARCHIVE" -C "$CV_WORK/raw" -T "$CV_WORK/members.txt"
fi

echo "=== 5/6 convert Common Voice to 16 kHz FLAC   $(date)"
"$PY" dataset/convert_commonvoice.py --workers "$WORKERS"

echo "=== 6/6 build the release   $(date)"
"$PY" dataset/build_dataset.py --workers "$WORKERS" --author "${AUTHOR:?set AUTHOR=\"Your Name\"}"

echo "=== DONE   $(date)"
du -sh "$RELEASE_DIR"/data/*
