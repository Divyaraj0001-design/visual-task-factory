# Visual Task Factory - Report

## 1. Application
AI assistants increasingly read **commodity price charts** for farmers, traders and agri-lending
tools in India (mandi modal prices per crop, year over year). We test whether frontier multimodal
models can reliably extract values, compare, count and compute from such charts.

## 2. Why errors matter
A silently misread chart is acted on without a second look: selling a crop a week too early,
choosing the wrong mandi, or mis-sizing a loan. Errors are costly because they are *confident*
and *invisible* (the user rarely re-checks the chart). Small value gaps and truncated axes are
exactly where humans and models are most likely to be wrong.

## 3. Visual challenges represented
| Knob | Real-world challenge |
|---|---|
| data labels hidden | must estimate values from bar height + axis |
| truncated y-axis | bar length no longer proportional to value |
| small gaps (tight values) | near-value comparisons |
| 4-10 crops | search and counting load |
| legend overlap | partial occlusion (such tasks are rejected if a needed bar is hidden) |
| rotated x labels | label-bar association |
| gridline density | ease of reading values (none/sparse/dense) |
Presets: easy, medium, hard, extreme (`config.yaml`).

## 4. How reference answers are established and validated independently of evaluated models
1. **Spec-first, answer by construction.** Random integer prices are written to a JSON spec;
   the chart is rendered from it; the answer is computed from the spec by deterministic code
   (`generator/questions.py`). No LLM and no evaluated model is used for ground truth.
2. **Gate 3 - classical CV re-derivation (OpenCV + NumPy, no ML).** Bars are located by exact series
   colour; the y-axis is calibrated by least squares on known tick pixel positions; each bar's
   top row gives its value. Extracted values must match the spec within 1 unit, and the answer
   recomputed from the extracted values must equal the stored answer. The extractor never reads
   the spec values (unit-tested).
3. **Gate 2 - evidence sufficiency.** Minimum gap (default 5 units) between compared values, no
   ties, thresholds >= 3 units from any bar, bars above the axis floor, and no needed bar covered
   by the legend (pixel geometry check).
4. **Gate 1 - visual necessity.** Questions are asked without the image (crop list only). A
   question family whose blind accuracy has a Wilson lower bound above chance is dropped.
5. **Human audit.** 120 random verified tasks, answers hidden; agreement rate reported with a Wilson CI.

**Funnel and findings:**
<!-- BEGIN:insights -->
- **gemini-flash** answered 96.8% of 220 verified tasks correctly (95% CI 93.6%-98.5%).
- **groq-llama4-scout** answered 73.3% of 15 verified tasks correctly (95% CI 48.0%-89.1%).
- **gemini-flash** drops from 100.0% on *easy* to 91.4% on *extreme* (-8.6 percentage points).
- **groq-llama4-scout** drops from 100.0% on *easy* to 50.0% on *extreme* (-50.0 percentage points).
- Hardest question type overall: **difference** (88.6%); easiest: **pairwise** (100.0%).
- Controlled experiment, **truncated_axis**: pooled accuracy is 100.0% at `False` (n=15) vs 93.3% at `True` (n=15) - a 6.7 pp difference from changing only this knob (small n: see CIs in the table).
- Controlled experiment, **rotation**: pooled accuracy is 100.0% at `0` (n=18) vs 94.1% at `45` (n=17) - a 5.9 pp difference from changing only this knob (small n: see CIs in the table).
- Controlled experiment, **n_categories**: pooled accuracy is 94.7% at `4` (n=19) vs 88.9% at `7` (n=18) - a 5.8 pp difference from changing only this knob (small n: see CIs in the table).
- Most common failure: **scale_misread** (50% of 18 classified errors).
- Verification funnel: 1540 raw -> 1073 pass Gate 2 -> 1524 pass Gate 3 -> **1070 verified** tasks.
<!-- END:insights -->

## 5. Methodology
- **Dataset:** >=1000 raw tasks (seeded, reproducible), balanced over 7 question types, 4 presets;
  plus controlled experiments (one knob changed, matched seeds).
- **Models:** Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`, 5-key failover; the larger Flash models
  returned 503/429 during our run) and a Groq-hosted vision model (`qwen/qwen3.8-27b`, labelled
  `groq-llama4-scout` in the CSV for historical reasons; Llama 4 Scout was retired from Groq's API).
  Groq's free tier throttles image calls, so it ran on a small pilot sample only. Temperature 0,
  identical prompt, strict `ANSWER:` format.
- **Scoring:** normalised answers (case, whitespace, units); numeric tolerance +-1 Rs/kg;
  unparseable replies count as wrong (format error); API-error rows are excluded and reported.
- **Statistics:** Wilson 95% intervals for every accuracy.

## 6. Results
### 6.1 Overall accuracy per model
<!-- BEGIN:acc_model -->
| model | k | n | acc (95% CI) |
|---|---|---|---|
| gemini-flash | 213 | 220 | 96.8% [93.6%, 98.5%] |
| groq-llama4-scout | 11 | 15 | 73.3% [48.0%, 89.1%] |
<!-- END:acc_model -->
### 6.2 By question type
<!-- BEGIN:acc_type -->
| model | type | k | n | acc (95% CI) |
|---|---|---|---|---|
| gemini-flash | argmax | 30 | 30 | 100.0% [88.6%, 100.0%] |
| gemini-flash | argmin | 28 | 28 | 100.0% [87.9%, 100.0%] |
| gemini-flash | biggest_change | 34 | 35 | 97.1% [85.5%, 99.5%] |
| gemini-flash | count_rose | 30 | 31 | 96.8% [83.8%, 99.4%] |
| gemini-flash | difference | 38 | 42 | 90.5% [77.9%, 96.2%] |
| gemini-flash | pairwise | 32 | 32 | 100.0% [89.3%, 100.0%] |
| gemini-flash | threshold_count | 21 | 22 | 95.5% [78.2%, 99.2%] |
| groq-llama4-scout | argmax | 2 | 2 | 100.0% [34.2%, 100.0%] |
| groq-llama4-scout | argmin | 2 | 2 | 100.0% [34.2%, 100.0%] |
| groq-llama4-scout | biggest_change | 2 | 3 | 66.7% [20.8%, 93.9%] |
| groq-llama4-scout | count_rose | 2 | 3 | 66.7% [20.8%, 93.9%] |
| groq-llama4-scout | difference | 1 | 2 | 50.0% [9.5%, 90.5%] |
| groq-llama4-scout | pairwise | 1 | 1 | 100.0% [20.7%, 100.0%] |
| groq-llama4-scout | threshold_count | 1 | 2 | 50.0% [9.5%, 90.5%] |
<!-- END:acc_type -->
### 6.3 By difficulty preset
<!-- BEGIN:acc_preset -->
| model | preset | k | n | acc (95% CI) |
|---|---|---|---|---|
| gemini-flash | easy | 57 | 57 | 100.0% [93.7%, 100.0%] |
| gemini-flash | medium | 68 | 69 | 98.6% [92.2%, 99.7%] |
| gemini-flash | hard | 56 | 59 | 94.9% [86.1%, 98.3%] |
| gemini-flash | extreme | 32 | 35 | 91.4% [77.6%, 97.0%] |
| groq-llama4-scout | easy | 5 | 5 | 100.0% [56.6%, 100.0%] |
| groq-llama4-scout | medium | 3 | 5 | 60.0% [23.1%, 88.2%] |
| groq-llama4-scout | hard | 1 | 1 | 100.0% [20.7%, 100.0%] |
| groq-llama4-scout | extreme | 2 | 4 | 50.0% [15.0%, 85.0%] |
<!-- END:acc_preset -->
### 6.4 By knob (observational)
<!-- BEGIN:acc_knob -->
| knob | model | level | k | n | acc (95% CI) |
|---|---|---|---|---|---|
| n_categories | gemini-flash | 4 | 20 | 20 | 100.0% [83.9%, 100.0%] |
| n_categories | gemini-flash | 5 | 57 | 57 | 100.0% [93.7%, 100.0%] |
| n_categories | gemini-flash | 6 | 37 | 37 | 100.0% [90.6%, 100.0%] |
| n_categories | gemini-flash | 7 | 46 | 48 | 95.8% [86.0%, 98.8%] |
| n_categories | gemini-flash | 8 | 20 | 24 | 83.3% [64.1%, 93.3%] |
| n_categories | gemini-flash | 9 | 24 | 24 | 100.0% [86.2%, 100.0%] |
| n_categories | gemini-flash | 10 | 9 | 10 | 90.0% [59.6%, 98.2%] |
| n_categories | groq-llama4-scout | 4 | 5 | 5 | 100.0% [56.6%, 100.0%] |
| n_categories | groq-llama4-scout | 5 | 1 | 1 | 100.0% [20.7%, 100.0%] |
| n_categories | groq-llama4-scout | 6 | 1 | 2 | 50.0% [9.5%, 90.5%] |
| n_categories | groq-llama4-scout | 7 | 1 | 2 | 50.0% [9.5%, 90.5%] |
| n_categories | groq-llama4-scout | 8 | 1 | 1 | 100.0% [20.7%, 100.0%] |
| n_categories | groq-llama4-scout | 9 | 1 | 3 | 33.3% [6.1%, 79.2%] |
| n_categories | groq-llama4-scout | 10 | 1 | 1 | 100.0% [20.7%, 100.0%] |
| show_labels | gemini-flash | False | 125 | 131 | 95.4% [90.4%, 97.9%] |
| show_labels | gemini-flash | True | 88 | 89 | 98.9% [93.9%, 99.8%] |
| show_labels | groq-llama4-scout | False | 4 | 7 | 57.1% [25.0%, 84.2%] |
| show_labels | groq-llama4-scout | True | 7 | 8 | 87.5% [52.9%, 97.8%] |
| truncated_axis | gemini-flash | False | 151 | 152 | 99.3% [96.4%, 99.9%] |
| truncated_axis | gemini-flash | True | 62 | 68 | 91.2% [82.1%, 95.9%] |
| truncated_axis | groq-llama4-scout | False | 9 | 11 | 81.8% [52.3%, 94.9%] |
| truncated_axis | groq-llama4-scout | True | 2 | 4 | 50.0% [15.0%, 85.0%] |
| tight_values | gemini-flash | False | 155 | 158 | 98.1% [94.6%, 99.4%] |
| tight_values | gemini-flash | True | 58 | 62 | 93.5% [84.6%, 97.5%] |
| tight_values | groq-llama4-scout | False | 8 | 10 | 80.0% [49.0%, 94.3%] |
| tight_values | groq-llama4-scout | True | 3 | 5 | 60.0% [23.1%, 88.2%] |
| legend_overlap | gemini-flash | False | 174 | 179 | 97.2% [93.6%, 98.8%] |
| legend_overlap | gemini-flash | True | 39 | 41 | 95.1% [83.9%, 98.7%] |
| legend_overlap | groq-llama4-scout | False | 8 | 10 | 80.0% [49.0%, 94.3%] |
| legend_overlap | groq-llama4-scout | True | 3 | 5 | 60.0% [23.1%, 88.2%] |
| rotation | gemini-flash | 0 | 94 | 94 | 100.0% [96.1%, 100.0%] |
| rotation | gemini-flash | 45 | 76 | 80 | 95.0% [87.8%, 98.0%] |
| rotation | gemini-flash | 90 | 43 | 46 | 93.5% [82.5%, 97.8%] |
| rotation | groq-llama4-scout | 0 | 5 | 7 | 71.4% [35.9%, 91.8%] |
| rotation | groq-llama4-scout | 45 | 5 | 5 | 100.0% [56.6%, 100.0%] |
| rotation | groq-llama4-scout | 90 | 1 | 3 | 33.3% [6.1%, 79.2%] |
| grid | gemini-flash | dense | 93 | 93 | 100.0% [96.0%, 100.0%] |
| grid | gemini-flash | none | 36 | 38 | 94.7% [82.7%, 98.5%] |
| grid | gemini-flash | sparse | 84 | 89 | 94.4% [87.5%, 97.6%] |
| grid | groq-llama4-scout | dense | 8 | 9 | 88.9% [56.5%, 98.0%] |
| grid | groq-llama4-scout | none | 0 | 1 | 0.0% [0.0%, 79.3%] |
| grid | groq-llama4-scout | sparse | 3 | 5 | 60.0% [23.1%, 88.2%] |
<!-- END:acc_knob -->
### 6.5 Controlled one-knob experiments
<!-- BEGIN:controlled -->
| knob | model | level | k | n | acc (95% CI) |
|---|---|---|---|---|---|
| n_categories | gemini-flash | 4 | 16 | 16 | 100.0% [80.6%, 100.0%] |
| n_categories | gemini-flash | 7 | 12 | 13 | 92.3% [66.7%, 98.6%] |
| n_categories | gemini-flash | 10 | 10 | 10 | 100.0% [72.2%, 100.0%] |
| n_categories | groq-llama4-scout | 4 | 2 | 3 | 66.7% [20.8%, 93.9%] |
| n_categories | groq-llama4-scout | 7 | 4 | 5 | 80.0% [37.6%, 96.4%] |
| n_categories | groq-llama4-scout | 10 | 2 | 3 | 66.7% [20.8%, 93.9%] |
| show_labels | gemini-flash | False | 15 | 15 | 100.0% [79.6%, 100.0%] |
| show_labels | gemini-flash | True | 15 | 15 | 100.0% [79.6%, 100.0%] |
| truncated_axis | gemini-flash | False | 15 | 15 | 100.0% [79.6%, 100.0%] |
| truncated_axis | gemini-flash | True | 14 | 15 | 93.3% [70.2%, 98.8%] |
| tight_values | gemini-flash | False | 15 | 15 | 100.0% [79.6%, 100.0%] |
| tight_values | gemini-flash | True | 13 | 13 | 100.0% [77.2%, 100.0%] |
| legend_overlap | gemini-flash | False | 15 | 15 | 100.0% [79.6%, 100.0%] |
| legend_overlap | gemini-flash | True | 13 | 13 | 100.0% [77.2%, 100.0%] |
| legend_overlap | groq-llama4-scout | False | 6 | 6 | 100.0% [61.0%, 100.0%] |
| legend_overlap | groq-llama4-scout | True | 2 | 2 | 100.0% [34.2%, 100.0%] |
| rotation | gemini-flash | 0 | 15 | 15 | 100.0% [79.6%, 100.0%] |
| rotation | gemini-flash | 45 | 14 | 15 | 93.3% [70.2%, 98.8%] |
| rotation | gemini-flash | 90 | 15 | 15 | 100.0% [79.6%, 100.0%] |
| rotation | groq-llama4-scout | 0 | 3 | 3 | 100.0% [43.8%, 100.0%] |
| rotation | groq-llama4-scout | 45 | 2 | 2 | 100.0% [34.2%, 100.0%] |
| grid | gemini-flash | dense | 16 | 16 | 100.0% [80.6%, 100.0%] |
| grid | gemini-flash | none | 16 | 16 | 100.0% [80.6%, 100.0%] |
| grid | gemini-flash | sparse | 15 | 15 | 100.0% [79.6%, 100.0%] |
| grid | groq-llama4-scout | dense | 5 | 6 | 83.3% [43.6%, 97.0%] |
| grid | groq-llama4-scout | none | 5 | 5 | 100.0% [56.6%, 100.0%] |
| grid | groq-llama4-scout | sparse | 7 | 7 | 100.0% [64.6%, 100.0%] |
<!-- END:controlled -->
Figures: `results/figures/accuracy_vs_difficulty.png`, `model_heatmap.png`, `knob_effects.png`.

### 6.2 Human audit
120 random verified tasks were answered by 4 people from the chart alone (reference hidden).
Agreement with the reference answers: **105/120 = 87.5%** (Wilson 95% CI 80.4%-92.3%).
Argmax, argmin, count_rose and pairwise were 100%; `difference` was 13/23 (56.5%) - all 10 misses are
on charts with hidden data labels (8 also with a truncated axis), where a human can only estimate a
gap to within a few units while the reference is exact. Other misses were slips (a bar value given as a
count, a typo) or one wrong crop; a hand re-check of 5 disagreements against the spec found the
reference correct every time. Details: `results/audit_summary.md`, raw answers:
`results/human_audit_filled.csv`.

## 7. Failure analysis
Automatic classifier (`analysis/taxonomy.py`): scale misread, series confusion, near-value
comparison, counting error, arithmetic slip, format error (+ other).
<!-- BEGIN:failures -->
| model | failure | count |
|---|---|---|
| gemini-flash | arithmetic_slip | 1 |
| gemini-flash | counting_error | 4 |
| gemini-flash | scale_misread | 5 |
| groq-llama4-scout | counting_error | 2 |
| groq-llama4-scout | scale_misread | 4 |
| groq-llama4-scout | series_confusion | 2 |
<!-- END:failures -->
Figures: `failure_taxonomy.png`, `failure_gallery.png`.

**Plain-language insights (auto-generated, numbers included):** see section 4 block above and
`results/insights.md`. Add 3-5 hand-written observations after looking at the gallery.

## 8. Limitations and ethics
- Synthetic data, one chart family and one style; no scanned/photographed charts.
- The taxonomy is heuristic (it infers failure cause from the answer, not from model reasoning).
- Gate 3 calibrates on tick pixel positions recorded by the renderer; a fully detector-based tick
  finder would make it even more independent.
- Gate 1 is run with one model; a leaky family could be missed by that model.
- **Ceiling effect:** the main model scores ~97%, so failures are few (n=18 classified errors) and
  the confidence intervals are wide. Controlled-experiment cells are small; treat single-knob swings
  as indicative until the full control set is run. The Groq pilot (15 verified tasks) is too small for
  conclusions.
- Numeric answers use +-1 tolerance; models may be API-version dependent (model names in config).
- No personal data. Crop/market names are labels only; values are not real prices and must not
  be used for trading decisions.

## 9. Reproducibility
Every sample is determined by its `seed` + `config.yaml`. `make test && make all` reproduces
the dataset and results; responses are cached on disk keyed by model + image hash + question;
exact model versions served are recorded in `results/eval_results.csv` (`served_model`).
