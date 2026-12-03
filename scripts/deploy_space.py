"""Deploy the live demo as a Hugging Face Space (run by YOU after `hf auth login`).

    .venv/bin/python scripts/deploy_space.py USER/visual-task-factory-demo

Creates a public Gradio Space and uploads only what the demo needs (no data/images, no .env).
Then, in the Space -> Settings -> Variables and secrets, add GEMINI_KEY_1 (and 2..5) as *secrets*
so "Ask the models" works. Without them the chart generator + gates still work.
"""
import shutil, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
repo = sys.argv[1]
README = """---
title: Visual Task Factory
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

Live demo of the **Visual Task Factory** (Innodata Frontier AI Hackathon 2026, Track 2):
generate mandi-price chart tasks with answers computed by construction and re-derived by classical CV.
Code: https://github.com/Divyaraj0001-design/visual-task-factory
Dataset: https://huggingface.co/datasets/divyaraj01/visual-task-factory-mandi
"""
stage = Path(tempfile.mkdtemp())
for d in ["generator", "verify", "eval", "demo"]:
    shutil.copytree(ROOT / d, stage / d, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy(ROOT / "config.yaml", stage / "config.yaml")
(stage / "README.md").write_text(README)
(stage / "app.py").write_text("from demo.app import demo\n\nif __name__ == '__main__':\n    demo.launch()\n")
reqs = [l for l in (ROOT / "requirements.txt").read_text().splitlines()
        if l.strip() and not l.startswith("#") and not l.startswith(("pytest", "gradio"))]
(stage / "requirements.txt").write_text("\n".join(reqs) + "\n")

api = HfApi()
api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id=repo, repo_type="space")
print("done ->", f"https://huggingface.co/spaces/{repo}")
