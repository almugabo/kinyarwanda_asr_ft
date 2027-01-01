"""Upload the release folder to a Hugging Face model repo (private by default).

Usage:
    python release/upload_model.py --dry-run
    python release/upload_model.py
    python release/upload_model.py --public
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

FOLDER = Path(__file__).resolve().parent / "gemma4-e2b-3b-kinyarwanda-cpt-asr-v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="almugabo/gemma4-e2b-3b-kinyarwanda-cpt-asr-v1")
    ap.add_argument("--public", action="store_true", help="Create repo as public (default: private)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(p for p in FOLDER.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(FOLDER)
        print(f"  {str(rel):40s} {p.stat().st_size / 1e6:>10,.2f} MB")
    if args.dry_run:
        return

    api = HfApi()
    print("logged in as", api.whoami()["name"])
    api.create_repo(args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=FOLDER,
        repo_type="model",
        commit_message="Kinyarwanda ASR: full fine-tune of gemma4-e2b-3b-kinyarwanda-cpt-v1",
    )
    visibility = "public" if args.public else "private"
    print(f"done: https://huggingface.co/{args.repo_id} ({visibility})")


if __name__ == "__main__":
    main()
