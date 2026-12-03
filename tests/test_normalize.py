import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.cache import DiskCache, make_key  # noqa: E402
from eval.normalize import is_correct, normalize_category, normalize_number, parse_response  # noqa: E402

CATS = ["Wheat", "Rice", "Tomato"]


def test_parse_strict_and_loose():
    assert parse_response("ANSWER: Wheat") == ("Wheat", True)
    assert parse_response("some text\nanswer:  **Rice** ") == ("Rice", True)
    assert parse_response("It is Rice") == ("It is Rice", False)
    assert parse_response("") == ("", False)


def test_category_normalisation():
    assert normalize_category("  wheat. ", CATS) == "Wheat"
    assert normalize_category("The answer is Tomato", CATS) == "Tomato"
    assert normalize_category("Wheat or Rice", CATS) is None        # ambiguous
    assert normalize_category("Banana", CATS) is None


def test_number_normalisation():
    assert normalize_number("Rs. 28/kg") == 28
    assert normalize_number("28.5 rupees") == 28.5
    assert normalize_number("1,200") == 1200
    assert normalize_number("three") == 3
    assert normalize_number("n/a") is None


def test_is_correct_rules():
    assert is_correct("wheat", "Wheat", "category", CATS) is True
    assert is_correct("Rice", "Wheat", "category", CATS) is False
    assert is_correct("gibberish", "Wheat", "category", CATS) is None
    assert is_correct("27", "28", "number", CATS, abs_tol=1.0) is True
    assert is_correct("30", "28", "number", CATS, abs_tol=1.0) is False
    assert is_correct("4", "4", "integer", CATS) is True
    assert is_correct("4.5", "4", "integer", CATS) is False


def test_cache_roundtrip(tmp_path):
    c = DiskCache(tmp_path)
    k = make_key("m", "h", "q", "v1", False)
    assert c.get(k) is None
    c.set(k, {"text": "ANSWER: 3"})
    assert c.get(k) == {"text": "ANSWER: 3"}
    assert make_key("m", "h", "q", "v1", True) != k                  # blind differs


def test_run_eval_pipeline_with_mock_client(tmp_path):
    """End-to-end eval loop with a fake model: rows written, errors recorded, cache used."""
    import csv
    from eval import run_eval
    from eval.clients import Reply
    from generator.build_dataset import build_sample
    from generator.schema import load_config
    from generator.spec import make_knobs

    cfg = load_config()
    cfg["paths"]["cache_dir"] = str(tmp_path / "cache")
    kn = make_knobs(cfg)
    samples = [build_sample(cfg, kn, "ctrl_x", 900 + i, "argmax", tmp_path / "img", f"m{i}")
               for i in range(4)]

    class Fake:
        calls = 0

        async def ask(self, prompt, image):
            Fake.calls += 1
            if Fake.calls == 2:
                return Reply(error="http_429")
            return Reply(text=f"ANSWER: {samples[0].spec.categories[0]}", served_model="fake")

    out = tmp_path / "r.csv"
    asyncio.run(run_eval.run(cfg, samples, {"fake": Fake()}, out, blind=False))
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 4 and sum(1 for r in rows if r["error"]) == 1
    # resume: only the errored row is retried
    before = Fake.calls
    asyncio.run(run_eval.run(cfg, samples, {"fake": Fake()}, out, blind=False))
    assert Fake.calls - before <= 1 + 0   # cached successes are skipped via done-set
