"""Upload the verified dataset to Hugging Face (run by YOU, after `huggingface-cli login`).

    .venv/bin/pip install huggingface_hub
    huggingface-cli login                       # paste your HF *write* token there, not in this repo
    .venv/bin/python scripts/upload_hf.py YOUR_HF_USERNAME/visual-task-factory-mandi [--public]

Uploads: data/dataset.jsonl (verified flag included), data/images/, docs/DATASET_CARD.md as README.md.
Private by default; pass --public only when you are ready to share.
"""
import argparse
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--public", action="store_true")
a = ap.parse_args()

api = HfApi()
api.create_repo(a.repo_id, repo_type="dataset", private=not a.public, exist_ok=True)
# create_repo(exist_ok=True) does not change visibility of an existing repo, so set it explicitly
api.update_repo_settings(repo_id=a.repo_id, repo_type="dataset", private=not a.public)
api.upload_file(path_or_fileobj=str(ROOT / "docs/DATASET_CARD.md"), path_in_repo="README.md",
                repo_id=a.repo_id, repo_type="dataset")
# image paths in the repo are relative to the dataset root: images/<file>.png
import json, tempfile, os
tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
for line in open(ROOT / "data/dataset.jsonl", encoding="utf-8"):
    r = json.loads(line)
    r["image"] = "images/" + os.path.basename(r["image"])
    tmp.write(json.dumps(r) + "\n")
tmp.close()
api.upload_file(path_or_fileobj=tmp.name, path_in_repo="dataset.jsonl", repo_id=a.repo_id, repo_type="dataset")
api.upload_folder(folder_path=str(ROOT / "data/images"), path_in_repo="images",
                  repo_id=a.repo_id, repo_type="dataset")
print("done ->", f"https://huggingface.co/datasets/{a.repo_id}", "(public)" if a.public else "(private)")
