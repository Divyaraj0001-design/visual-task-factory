import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator.build_dataset import build_sample  # noqa: E402
from generator.schema import load_config  # noqa: E402
from generator.spec import make_knobs  # noqa: E402
from verify.gate1_blind import chance_level, evaluate_blind, pick_family_sample, wilson  # noqa: E402
from verify.gate2_evidence import check_gate2  # noqa: E402
from verify.gate3_cv import check_gate3  # noqa: E402

CFG = load_config()


def _s(tmp, qtype="argmax", seed=11, **kw):
    s = build_sample(CFG, make_knobs(CFG, **kw), "ctrl_t", seed, qtype, Path(tmp), f"g-{qtype}-{seed}")
    return s


def _force(s, values, **qp):
    """Overwrite spec values/qparams (gate2 is pure logic on the spec)."""
    s.spec.values = values
    s.spec.qparams = {**s.spec.qparams, **qp}
    return s


def test_gate2_rejects_ties_and_small_gap(tmp_path):
    s = _s(tmp_path, "argmax", n_categories=4)
    s = _force(s, {"2025": [40, 41, 20, 30], "2026": [40, 41, 20, 30]}, year="2025")
    ok, why = check_gate2(s, CFG)
    assert not ok and "gap_top2_too_small" in why
    s = _force(s, {"2025": [40, 50, 20, 30], "2026": [40, 50, 20, 30]}, year="2025")
    s.spec.render.legend_px = None
    assert check_gate2(s, CFG)[0]


def test_gate2_threshold_margin_and_count_ties(tmp_path):
    s = _s(tmp_path, "threshold_count", n_categories=4)
    s = _force(s, {"2025": [41, 60, 20, 30], "2026": [41, 60, 20, 30]}, year="2025", threshold=40.0)
    assert "value_too_close_to_threshold" in check_gate2(s, CFG)[1]
    s2 = _s(tmp_path, "count_rose", n_categories=4)
    s2 = _force(s2, {"2025": [40, 50, 20, 30], "2026": [42, 60, 10, 30]})
    assert "near_tie_between_years" in check_gate2(s2, CFG)[1]


def test_gate2_rejects_legend_hiding_bar(tmp_path):
    s = _s(tmp_path, "argmax", n_categories=4)
    s = _force(s, {"2025": [40, 50, 20, 30], "2026": [40, 50, 20, 30]}, year="2025")
    bar = next(b for b in s.spec.render.bars if b.series == "2025" and b.category == s.spec.categories[1])
    s.spec.render.legend_px = list(bar.rect_px)          # legend exactly on top of a needed bar
    ok, why = check_gate2(s, CFG)
    assert not ok and "legend_hides_bar" in why


def test_gate2_rejects_bar_below_floor(tmp_path):
    s = _s(tmp_path, "argmax", n_categories=4, truncated_axis=True)
    s.spec.render.ymin = 60.0
    s = _force(s, {"2025": [61, 90, 70, 80], "2026": [61, 90, 70, 80]}, year="2025")
    assert "bar_below_axis_floor" in check_gate2(s, CFG)[1]


def test_gate3_accepts_good_and_rejects_tampered_answer(tmp_path):
    s = _s(tmp_path, "argmax", seed=21)
    assert check_gate3(s, CFG)[0]
    good = s.answer
    s.answer = [c for c in s.spec.categories if c != good][0]      # wrong stored answer
    ok, why = check_gate3(s, CFG)
    assert not ok and "answer_mismatch" in why


def test_gate1_logic_chance_and_flagging(tmp_path):
    s = _s(tmp_path, "argmax", n_categories=5)
    assert chance_level(s, CFG) == 0.2
    assert chance_level(_s(tmp_path, "pairwise"), CFG) == 0.5
    assert chance_level(_s(tmp_path, "count_rose", n_categories=4), CFG) == 0.2
    lo, hi = wilson(30, 40)
    assert lo > 0.5 and hi < 0.9

    samples = [_s(tmp_path, "argmax", seed=100 + i, n_categories=5) for i in range(40)]
    import csv
    for name, nright, expect in [("blind_ok.csv", 8, False), ("blind_leaky.csv", 30, True)]:
        p = tmp_path / name
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "blind", "error", "correct"])
            for i, s in enumerate(samples):
                w.writerow([s.id, 1, "", 1 if i < nright else 0])
        res = evaluate_blind(p, samples, CFG)
        assert res["argmax"]["flagged"] is expect         # 8/40 = chance -> keep; 30/40 -> drop
    assert len(pick_family_sample(samples, 10)) == 10
