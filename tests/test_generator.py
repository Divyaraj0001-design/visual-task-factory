import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator.build_dataset import build_sample  # noqa: E402
from generator.questions import QTYPES, compute_answer, make_question  # noqa: E402
from generator.schema import Sample, load_config  # noqa: E402
from generator.spec import PRESET_ORDER, make_spec, sample_knobs  # noqa: E402

CFG = load_config()


def _build(seed, preset, qtype, tmp):
    kn = sample_knobs(CFG, preset, np.random.default_rng(seed))
    return build_sample(CFG, kn, preset, seed, qtype, Path(tmp), f"t-{seed}-{qtype}")


def test_deterministic_same_seed(tmp_path):
    a = _build(123, "hard", "argmax", tmp_path / "a")
    b = _build(123, "hard", "argmax", tmp_path / "b")
    assert a.spec.values == b.spec.values and a.question == b.question and a.answer == b.answer
    ha = hashlib.sha256(Path(tmp_path / "a" / "t-123-argmax.png").read_bytes()).hexdigest()
    hb = hashlib.sha256(Path(tmp_path / "b" / "t-123-argmax.png").read_bytes()).hexdigest()
    assert ha == hb                                   # byte-identical image


def test_different_seed_differs(tmp_path):
    a, b = _build(1, "easy", "argmax", tmp_path), _build(2, "easy", "argmax", tmp_path)
    assert a.spec.values != b.spec.values


def test_schema_roundtrip(tmp_path):
    s = _build(5, "medium", "pairwise", tmp_path)
    s2 = Sample.model_validate_json(s.model_dump_json())
    assert s2 == s
    top = set(s.model_dump())
    assert top == {"id", "image", "spec", "question", "answer", "answer_type", "type", "preset",
                   "knobs", "seed", "verified", "gate_results"}


def test_values_integer_and_in_range():
    for seed in range(30):
        kn = sample_knobs(CFG, PRESET_ORDER[seed % 4], np.random.default_rng(seed))
        sp = make_spec(CFG, kn, seed)
        for s in sp.series:
            assert len(sp.values[s]) == kn.n_categories
            for v in sp.values[s]:
                assert float(v).is_integer() and 10 <= v <= 95


def test_preset_knob_ranges():
    for p in PRESET_ORDER:
        for seed in range(20):
            kn = sample_knobs(CFG, p, np.random.default_rng(seed))
            assert kn.n_categories in CFG["presets"][p]["n_categories"]
    assert all(sample_knobs(CFG, "extreme", np.random.default_rng(i)).truncated_axis for i in range(10))
    assert all(sample_knobs(CFG, "easy", np.random.default_rng(i)).show_labels for i in range(10))


def test_answers_match_bruteforce():
    cats = ["A", "B", "C", "D"]
    vals = {"2025": [10, 50, 30, 40], "2026": [20, 45, 30, 90]}
    assert compute_answer(cats, vals, "argmax", {"year": "2026"}) == "D"
    assert compute_answer(cats, vals, "argmin", {"year": "2025"}) == "A"
    assert compute_answer(cats, vals, "pairwise", {"year": "2025", "a": "A", "b": "C"}) == "C"
    assert compute_answer(cats, vals, "difference", {"year": "2026", "a": "D", "b": "B"}) == "45"
    assert compute_answer(cats, vals, "count_rose", {}) == "2"           # A and D rose, C equal
    assert compute_answer(cats, vals, "biggest_change", {}) == "D"
    assert compute_answer(cats, vals, "threshold_count", {"year": "2026", "threshold": 40}) == "2"


def test_every_question_type_generates(tmp_path):
    for i, q in enumerate(QTYPES):
        s = _build(300 + i, "medium", q, tmp_path)
        assert s.type == q and s.answer != "" and s.question.endswith("?")
        rng = np.random.default_rng(1)
        _, ans, _, qp = make_question(s.spec.categories, s.spec.values, q, rng, s.knobs.tick_step)
        assert compute_answer(s.spec.categories, s.spec.values, q, qp) == ans
