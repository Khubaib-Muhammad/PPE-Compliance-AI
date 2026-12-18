"""Upload ONLY verified E01/E02 trained checkpoints to a private Hugging Face model repository.

Run from an authenticated Hugging Face CLI environment with a write token.
Example: python scripts/upload_cloud_checkpoints.py --project D:/sem7/PPE-Compliance-AI --repo YOUR_HF_USERNAME/ppe-compliance-ai-weights
"""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True,help="Original local project root (contains best.pt files).")
    parser.add_argument("--repo",required=True,help="Hugging Face model repo: username/repository")
    args=parser.parse_args()
    files=[]
    for exp in ("E01","E02"):
        folder=args.project/"results"/"detection"/exp
        path=folder/"best.pt"
        meta=json.loads((folder/"checkpoint_metadata.json").read_text(encoding="utf-8-sig"))
        expected=meta["best.pt"]["sha256"]
        actual=sha(path)
        if actual.lower()!=expected.lower():
            raise SystemExit(f"Checkpoint checksum mismatch: {exp}; nothing uploaded.")
        files.append((path,f"{exp}-best.pt"))
        print(exp,"SHA256 verified:",actual)
    api=HfApi()
    api.create_repo(repo_id=args.repo,repo_type="model",private=True,exist_ok=True)
    info=api.repo_info(repo_id=args.repo,repo_type="model")
    if not info.private:
        raise SystemExit("Refusing to upload to a public repository. Use a private model repository.")
    for path,name in files:
        print("Uploading verified checkpoint:",name)
        api.upload_file(path_or_fileobj=str(path),path_in_repo=name,repo_id=args.repo,repo_type="model",
                        commit_message=f"Add verified PPE {name}")
    print("Both checkpoints uploaded to private repository:",args.repo)
    print("Create a separate READ-only token for Streamlit Secrets; do not commit any token.")

if __name__=="__main__":
    main()
