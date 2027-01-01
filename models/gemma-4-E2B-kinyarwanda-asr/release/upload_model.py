"""
Upload the release folder to a Hugging Face model repo, created as **private** (make it public on the
website when ready). Log in first with `hf auth login` (a token with write access).

    python release/upload_model.py
    ... release/upload_model.py --repo-id <user>/<name> --dry-run      # only list what would be uploaded

Uploading the 10 GB weights takes a while; if it stops, run it again: files already on the Hub are skipped.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

FOLDER = Path(__file__).resolve().parent / "gemma-4-E2B-kinyarwanda-asr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="almugabo/gemma-4-E2B-kinyarwanda-asr")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(p for p in FOLDER.iterdir() if p.is_file())
    for p in files:
        print(f"  {p.name:28s} {p.stat().st_size / 1e6:>10,.1f} MB")
    if args.dry_run:
        return
    api = HfApi()
    print("logged in as", api.whoami()["name"])
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, folder_path=FOLDER, repo_type="model",
                      commit_message="Kinyarwanda ASR: full fine-tune of Gemma 4 E2B (ft_v1)")
    print(f"done: https://huggingface.co/{args.repo_id} (private)")


if __name__ == "__main__":
    main()
