"""Async evaluation runner. Writes one CSV row after EVERY call (crash-safe, resumable).

  python -m eval.run_eval                      # all verified tasks, all enabled models
  python -m eval.run_eval --limit 50 --models gemini-flash
  python -m eval.run_eval --blind ...          # same questions WITHOUT the image (Gate 1)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import time
from pathlib import Path

from dotenv import load_dotenv

from eval.cache import DiskCache, image_sha, make_key
from eval.clients import build_clients
from eval.normalize import is_correct, normalize, parse_response
from eval.prompts import PROMPT_VERSION, build_prompt
from generator.schema import ROOT, Sample, abs_path, load_config, read_jsonl

log = logging.getLogger("eval")
COLS = ["id", "model", "served_model", "type", "preset", "answer_type", "gold", "raw_response",
        "parsed", "correct", "format_ok", "error", "latency_s", "cached", "blind",
        "prompt_version", "timestamp"]


def load_done(path: Path, blind: bool) -> set[tuple[str, str]]:
    """(id, model) pairs already answered successfully -> skipped on resume."""
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r["error"] and r["blind"] == ("1" if blind else "0"):
                    done.add((r["id"], r["model"]))
    return done


async def run(cfg: dict, samples: list[Sample], clients: dict, out: Path, blind: bool) -> None:
    ecfg = cfg["eval"]
    cache = DiskCache(abs_path(cfg["paths"]["cache_dir"]))
    sem = asyncio.Semaphore(ecfg["concurrency"])
    lock = asyncio.Lock()
    new_file = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new_file:
        w.writeheader()
    done = load_done(out, blind)
    total = sum(1 for s in samples for m in clients if (s.id, m) not in done)
    counter = {"n": 0}

    async def one(s: Sample, mname: str) -> None:
        if (s.id, mname) in done:
            return
        prompt = build_prompt(s.question, s.answer_type, blind, s.spec.categories)
        img_path = abs_path(s.image)
        ih = image_sha(img_path)
        key = make_key(mname, ih, s.question, ecfg["prompt_version"], blind)
        hit = cache.get(key)
        async with sem:
            if hit:
                text, err, served, lat, cached = hit["text"], "", hit["served"], hit["lat"], 1
            else:
                rep = await clients[mname].ask(prompt, None if blind else img_path.read_bytes())
                text, err, served, lat, cached = rep.text, rep.error, rep.served_model, rep.latency_s, 0
                if text and not err:
                    cache.set(key, {"text": text, "served": served, "lat": lat})
        raw, fmt_ok = parse_response(text) if text else ("", False)
        corr = is_correct(raw, s.answer, s.answer_type, s.spec.categories,
                          ecfg["numeric_abs_tol"]) if not err else None
        parsed = normalize(raw, s.answer_type, s.spec.categories) if not err else None
        row = {"id": s.id, "model": mname, "served_model": served, "type": s.type,
               "preset": s.preset, "answer_type": s.answer_type, "gold": s.answer,
               "raw_response": text.replace("\n", " \\n ")[:400], "parsed": parsed if parsed is not None else "",
               "correct": "" if corr is None else int(corr), "format_ok": int(fmt_ok),
               "error": err, "latency_s": round(lat, 2), "cached": cached, "blind": int(blind),
               "prompt_version": PROMPT_VERSION, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        async with lock:                      # write + flush after every call
            w.writerow(row)
            fh.flush()
            counter["n"] += 1
            if counter["n"] % 20 == 0 or counter["n"] == total:
                log.info("%d/%d done", counter["n"], total)

    try:
        await asyncio.gather(*[one(s, m) for s in samples for m in clients])
    finally:
        fh.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None,
                    help="random subset of N tasks (seeded, covers all types/presets/controls)")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--all", action="store_true", help="include unverified tasks")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    load_dotenv(ROOT / ".env")
    cfg = load_config(a.config)
    samples = read_jsonl(abs_path(a.input or cfg["paths"]["dataset"]))
    if not a.all:
        samples = [s for s in samples if s.verified]
    if a.sample and a.sample < len(samples):
        import random
        samples = sorted(random.Random(cfg["generation"]["base_seed"]).sample(samples, a.sample),
                         key=lambda x: x.id)
    if a.limit:
        samples = samples[: a.limit]
    clients = build_clients(cfg, a.models)
    if not clients:
        raise SystemExit("No usable models: add API keys to .env (see .env.example).")
    out = abs_path(a.out or f"{cfg['paths']['results_dir']}/{'blind_results' if a.blind else 'eval_results'}.csv")
    log.info("%d tasks x %d models -> %s", len(samples), len(clients), out)
    asyncio.run(run(cfg, samples, clients, out, a.blind))


if __name__ == "__main__":
    main()
