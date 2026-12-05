# Visual Task Factory - Indian mandi price charts

**Innodata Frontier AI Hackathon 2026 - Track 2: Visual Task Factory**

| | |
|---|---|
| **Live demo** | https://visual-task-factory-demo.onrender.com (free tier: first load after idle can take ~50 s) |
| **Dataset** | https://huggingface.co/datasets/divyaraj01/visual-task-factory-mandi |
| **Code** | https://github.com/Divyaraj0001-design/visual-task-factory |

An automated pipeline that (1) generates synthetic grouped bar charts of Indian mandi crop
prices (2025 vs 2026), (2) asks questions about them, (3) computes **verifiable reference
answers by construction**, (4) filters tasks through three verification gates, and (5) evaluates
frontier multimodal models and analyses where they fail.

```
spec (JSON, seeded) --render--> PNG + pixel geometry
        |                              |
        +--- answer computed from spec |        Gate 1: blind test (no image) -> drop leaky families
        |                              +------> Gate 2: evidence sufficiency (gaps, legend occlusion)
        +--------------------------------------> Gate 3: classical CV re-derives the answer from pixels
                                   verified tasks --> eval (Gemini / Groq / extra) --> analysis --> report
```

## Team ownership
| Person | Owns |
|---|---|
| 1 (leader) | `eval/` and integration (config, Makefile, merging) |
| 2 | `generator/` |
| 3 | `verify/` |
| 4 | `analysis/`, `demo/`, `docs/`, video |

Teammates only share data through `data/dataset.jsonl` (schema in `generator/schema.py`, **frozen**)
and result CSVs in `results/`.

## Setup
```bash
git clone <your-repo-url> visual-task-factory && cd visual-task-factory
make setup                 # venv + pip install + copies .env.example -> .env
nano .env                  # add GEMINI_KEY_1..5, GROQ_API_KEY, XAI_API_KEY for Grok (and EXTRA_API_KEY optional)
```
Python 3.10+ (tested on 3.13). Model names live in `config.yaml` -> `eval.models` (change them there).

## Run with Docker (reproducible)
```bash
docker build -t vtf .
docker run --rm vtf                                  # tests + generate + Gate 2/3, no API keys needed
docker run --rm --env-file .env vtf python -m eval.run_eval   # model evaluation (needs keys)
docker run --rm -p 7860:7860 --env-file .env vtf python -m demo.app
```
Technical write-up, validation evidence and declared tools/models: `docs/TECHNICAL.md`.

## Run
```bash
make test        # pytest: determinism, gates, CV accuracy, normalisation
make generate    # >=1000 raw tasks + controlled experiments -> data/dataset.jsonl, data/images/
make verify      # Gate 2 + Gate 3 (local) then Gate 1 (blind API test) -> sets `verified`
make eval        # async evaluation of verified tasks; resumable, CSV written after every call
make analyse     # tables, insights, figures in results/
make demo        # Gradio app at http://127.0.0.1:7860
make all         # generate + verify + eval + analyse
```
Human audit: `verify` writes `results/human_audit.csv` (120 random verified tasks, answers hidden).
Fill the `human_answer` column, then `python -m verify.audit_agreement`.

## Outputs
| Path | What |
|---|---|
| `data/dataset.jsonl`, `data/images/` | the dataset (published at https://huggingface.co/datasets/divyaraj01/visual-task-factory-mandi; see `docs/DATASET_CARD.md`) |
| `results/eval_results.csv` | one row per (task, model) |
| `results/funnel.json`, `gate_reasons.csv` | how many tasks each gate removed and why |
| `results/tables/*.md`, `insights.md` | fill-in tables and plain-language findings |
| `results/figures/*.png` | accuracy-vs-difficulty, model heatmap, knob effects, failure taxonomy, gallery |
| `docs/REPORT.md` | the written report (`python -m analysis.report_tables --inject` fills its tables) |

## Question types (7)
argmax, argmin, pairwise comparison, difference between two crops, count of crops that rose
2025->2026, biggest change, threshold count.

## Difficulty knobs and presets
Knobs: data labels shown/hidden, truncated y-axis, small gaps (tight value band), number of crops
(4-10), legend overlap, rotated x labels (0/45/90), gridline density (none/sparse/dense).
Presets `easy | medium | hard | extreme` are defined in `config.yaml`. Controlled experiments
(`ctrl_<knob>` presets) change exactly one knob from a fixed baseline using matched seeds.

## Why the answers are trustworthy
1. **By construction:** answers are computed from the JSON spec (`generator/questions.py`). No LLM is ever used for ground truth.
2. **Independent re-derivation (Gate 3):** OpenCV/NumPy (no ML) measures bar heights from pixels, calibrated on y-tick pixel positions, and recomputes the answer. It must match.
3. **Blind test (Gate 1):** question families answerable without the image above chance are dropped.
4. **Human audit:** random sample, agreement rate with Wilson CI.

## Security
Keys are read only from `.env` (git-ignored). Never commit `.env`.
