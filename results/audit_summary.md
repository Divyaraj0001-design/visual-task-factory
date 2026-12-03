# Human audit summary (120 random verified tasks, 4 annotators, answers hidden)

- Overall agreement with reference answers: **105/120 = 87.5%** (Wilson 95% CI 80.4%-92.3%).
- Per type: argmax 13/13, argmin 13/13, count_rose 13/13, pairwise 18/18, biggest_change 25/27,
  threshold_count 10/13, **difference 13/23 (56.5%)**.
- Per annotator: 26/30, 24/30, 27/30, 28/30.

## What the 15 disagreements are
- **10 are `difference` questions** on charts without data labels (all but one have labels hidden;
  most have a truncated axis). Humans can read a gap between two unlabelled bars only to a few units,
  while the reference is exact (tolerance +-1). This is a genuine difficulty of the task type,
  not a reference error.
- **4 are human slips**: wrote a bar value instead of a count (79 vs 1), a typo ("Tomato3"),
  two guesses ("20/11", "9/5"), or looked at the wrong year (largest change answered from 2025 bars).
- 1 threshold_count miss (3 vs 2) on a 9-crop unlabelled chart.
- All 5 disagreements we re-checked by hand against the spec values (vtf-2767, 3201, 2535, 2690, 2449)
  confirmed the REFERENCE answer was correct.
- One annotator gave the identical answer "20" on 4 different difference questions (likely a default
  guess); we keep it in the numbers rather than quietly dropping it.
