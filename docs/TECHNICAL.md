# Technical explanation, validation evidence and declared tools

Track 2 - Visual Task Factory. Image family: grouped bar charts (2025 vs 2026) of Indian mandi crop prices.
Practical impact: AI assistants read price charts for farmers, traders and lenders; a misread is confident and invisible.

## 1. Design decisions
- **Spec first, answer by construction.** A seeded JSON spec (prices, knobs, question) is the source of truth. The chart is rendered from it and the reference answer is computed from the spec by plain code (`generator/questions.py`). No model ever produces ground truth.
- **Seven question types** (argmax, argmin, pairwise, difference, count_rose, biggest_change, threshold_count) and **seven difficulty knobs** (hidden labels, truncated axis, small gaps, 4-10 crops, legend overlap, rotated labels, gridline density) combined into four presets in `config.yaml`. Controlled experiments change exactly one knob from a fixed baseline with matched seeds (340 tasks).
- **Three gates** decide which tasks are kept: Gate 1 blind test (no image), Gate 2 evidence sufficiency, Gate 3 classical CV re-derivation. A model error should mean the model was wrong, not that the question was bad.
- **Single config.** Every number lives in `config.yaml`; every sample is reproducible from its seed.
- **Eval harness:** async, rate-limited per model, retried with backoff, disk-cached by model + image hash + question, resumable, CSV written after every call.

## 2. Task variation strategy
Variation comes from question type x preset x knob combination x random data, not from rewording. The same chart family is deliberately kept so that difficulty differences can be attributed to knobs.

## 3. Assumptions and limits
- Prices are synthetic integers (Rs/kg); crop and market names are labels only. Not for trading decisions.
- One chart family, one visual style. Findings may not transfer to photographed or hand-drawn charts.
- Numeric answers are correct within +-1 unit.
- Gate 1 and all model results come from free-tier APIs; the Groq pilot has only 15 verified tasks and is too small to conclude anything.

## 4. Validation evidence
| Check | Result |
|---|---|
| Raw tasks | 1,540 (1,200 in four presets + 340 controlled) |
| Gate 1 blind test | 0 of 7 question families flagged |
| Gate 2 evidence sufficiency | 1,073 of 1,540 pass |
| Gate 3 CV re-derivation | 1,524 of 1,540 pass |
| Verified (all gates) | 1,070 (about 69%) |
| Human audit (4 people, 120 random verified tasks) | 105 of 120 agree = 87.5% (Wilson 95% CI 80.4-92.3) |
| Gemini 3.5 Flash-Lite on 220 verified tasks | 96.8% (CI 93.6-98.5): easy 100, medium 98.6, hard 94.9, extreme 91.4 |

Gate 3 is an independent re-derivation: it calibrates the y-axis from tick pixel positions, finds bars by exact series colour and recomputes the answer without reading the spec values (unit-tested). A task whose pixels do not reproduce its stored answer is dropped, which is the same idea as proving that the checks catch a broken answer.

**Failure cases (documented, not hidden):**
- Scale misread is the most common model error: 9 of 18 classified errors (50%). Other classes: counting errors, arithmetic slips, series confusion.
- `difference` is the hardest question type (90.5% for Gemini). In the human audit, 13 of 23 difference tasks agreed, and all 10 disagreements were charts with hidden labels (the reference was re-checked and was right each time: people could not read the value precisely enough).
- Observational knob effects (Gemini): truncated axis 99.3 -> 91.2, tight values 98.1 -> 93.5, rotation 0 -> 90 degrees 100 -> 93.5, labels shown -> hidden 98.9 -> 95.4.
- Gate 2 removed the most tasks (467); the common reasons are listed in `results/gate_reasons.csv`.

**Manual fixes:** none to task outputs. Dataset, gates and results are produced by the pipeline (`make all`). The only manual step is the human audit sheet, which is evidence, not a fix.

## 5. Reused components
Python 3.13, Pydantic, NumPy, Pandas, Matplotlib (rendering), OpenCV headless (Gate 3), httpx + asyncio (eval harness), Gradio (demo), PyYAML, python-dotenv, pytest, Hugging Face Hub (dataset hosting). Versions are pinned in `requirements.txt`.

## 6. Models and tools declared
**Evaluated and verification models (API):**
- Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`, fallback `gemini-flash-lite-latest`), reported as `gemini-flash`.
- A Groq-hosted vision model (`qwen/qwen3.8-27b` in `config.yaml`), reported under the legacy label `groq-llama4-scout`; also used as the Gate 1 blind model. The served model name is recorded per row in `results/eval_results.csv` (`served_model`).
- Grok and an OpenRouter slot exist in `config.yaml` but are disabled and were not used.

**Coding and writing assistants:** Claude (Anthropic) was used as a coding and writing assistant for parts of the pipeline, deck, README and documentation. [TEAM: add any other assistant a teammate used.]

**Hosting:** GitHub (code), Hugging Face Hub (dataset), Render free tier (live Gradio demo).

## 7. Reproduce
`docker build -t vtf . && docker run --rm vtf` runs tests, regenerates the dataset and runs Gates 2 and 3 with no API keys. Full run: `make all` (needs keys in `.env`). See `README.md`.
