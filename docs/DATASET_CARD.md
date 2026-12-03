---
license: cc-by-4.0
task_categories: [visual-question-answering]
language: [en]
tags: [chart-understanding, synthetic, benchmark, agriculture, india]
pretty_name: Visual Task Factory - Mandi Price Charts
size_categories: [1K<n<10K]
---
# Dataset Card: Visual Task Factory - Mandi Price Charts

## Summary
Synthetic grouped bar charts (2 series: 2025 vs 2026) of crop prices in Indian mandis (Rs/kg),
each with one question and a reference answer **computed from the generating spec**, then
verified by three gates. Built for Innodata Frontier AI Hackathon 2026, Track 2.

## Intended use
Evaluating chart-reading in multimodal models; studying failure modes (scale, series confusion,
near-value comparison, counting). **Not** real market data and **not** for pricing decisions.

## Files
`data/dataset.jsonl` (one JSON object per line), `data/images/*.png` (800x500).

## Fields
| field | description |
|---|---|
| id, seed | unique id; `seed` reproduces the sample exactly |
| image | relative path to the PNG |
| spec | chart spec: categories, series, values, question params, pixel geometry |
| question, answer, answer_type | answer_type: category / integer / number |
| type | argmax, argmin, pairwise, difference, count_rose, biggest_change, threshold_count |
| preset, knobs | easy/medium/hard/extreme or `ctrl_<knob>`; the exact knob settings |
| verified, gate_results | passed all gates; per-gate result (null = not run) |

Use `verified == true` for evaluation. `ctrl_*` presets are one-knob-at-a-time experiments.

## Construction
Spec-first: seeded random integer prices -> spec -> matplotlib render -> answer from spec.
Gate 1 blind test, Gate 2 evidence sufficiency (min gap 5 units, no hidden bars), Gate 3 classical
CV re-derivation (tolerance 1 unit). Human audit of ~120 random samples (agreement: 105/120 = 87.5%, 95% CI 80.4%-92.3%; misses concentrated in exact-difference questions on unlabelled bars).

## Limitations & ethics
Synthetic values with crop names and market names as labels only; no personal data. One chart
family and one rendering style, so it does not cover photographed or scanned charts. Reference
answers are exact only for the integer-valued data model; numeric questions use a +-1 tolerance.

## Citation
Visual Task Factory team, Innodata Frontier AI Hackathon 2026.

## Where to find it
Hugging Face: https://huggingface.co/datasets/divyaraj01/visual-task-factory-mandi
