"""
Upload the release folder to a Hugging Face model repo, created as **private** (make it public on the
website when ready). Log in first with `hf auth login` (a token with write access).

    .venv/bin/python release/upload_model.py --dry-run      # only list what would be uploaded
    .venv/bin/python release/upload_model.py

If it stops, run it again: files already on the Hub are skipped.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

FOLDER = Path(__file__).resolve().parent / "TinyASR-Kinyarwanda-v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="almugabo/TinyASR-Kinyarwanda-v1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for p in sorted(p for p in FOLDER.rglob("*") if p.is_file()):
        print(f"  {str(p.relative_to(FOLDER)):48s} {p.stat().st_size / 1e6:>8,.1f} MB")
    if args.dry_run:
        return
    api = HfApi()
    print("logged in as", api.whoami()["name"])
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, folder_path=FOLDER, repo_type="model",
                      commit_message="TinyASR-Kinyarwanda-v1")
    print(f"done: https://huggingface.co/{args.repo_id} (private)")


if __name__ == "__main__":
    main()
