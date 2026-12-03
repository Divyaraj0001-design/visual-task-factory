"""Gradio demo: generate a chart, see the question, the verified answer, the knob settings,
the gate verdicts, and each model's answer next to the verified answer.

  python -m demo.app
"""
from __future__ import annotations

import asyncio
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
from dotenv import load_dotenv

from eval.clients import build_clients
from eval.normalize import is_correct, normalize, parse_response
from eval.prompts import build_prompt
from generator.build_dataset import build_sample
from generator.questions import QTYPES
from generator.schema import ROOT, Sample, load_config
from generator.spec import PRESET_ORDER, sample_knobs
from verify.gate2_evidence import check_gate2
from verify.gate3_cv import check_gate3

load_dotenv(ROOT / ".env")
CFG = load_config()
TMP = Path(tempfile.mkdtemp(prefix="vtf_demo_"))
YN = ["auto", "yes", "no"]


def _opt(v: str):
    return None if v == "auto" else v == "yes"


def generate(preset, qtype, seed, labels, trunc, tight, legend, rot, grid, ncat):
    seed = int(seed)
    knobs = sample_knobs(CFG, preset, np.random.default_rng(seed))
    upd = {}
    for k, v in [("show_labels", _opt(labels)), ("truncated_axis", _opt(trunc)),
                 ("tight_values", _opt(tight)), ("legend_overlap", _opt(legend))]:
        if v is not None:
            upd[k] = v
    if rot != "auto":
        upd["rotation"] = int(rot)
    if grid != "auto":
        upd["grid"] = grid
        upd["tick_step"] = float(CFG["generation"]["tick_steps"][grid])
    if ncat and int(ncat) > 0:
        upd["n_categories"] = int(ncat)
    knobs = knobs.model_copy(update=upd)
    s = build_sample(CFG, knobs, preset, seed, qtype, TMP, f"demo-{seed}")
    ok2, r2 = check_gate2(s, CFG)
    ok3, r3 = check_gate3(s, CFG)
    gates = (f"**Gate 2 (evidence):** {'PASS' if ok2 else 'FAIL ' + ', '.join(r2)}  \n"
             f"**Gate 3 (classical-CV re-derivation):** {'PASS' if ok3 else 'FAIL ' + ', '.join(r3)}")
    return (s.image, s.question, f"{s.answer}  ({s.answer_type})", s.knobs.model_dump(), gates,
            s.model_dump_json(), [])


async def _ask_all(s: Sample):
    clients = build_clients(CFG)
    prompt = build_prompt(s.question, s.answer_type)
    img = Path(s.image).read_bytes()
    names = list(clients)
    reps = await asyncio.gather(*[clients[n].ask(prompt, img) for n in names])
    rows = []
    for n, r in zip(names, reps):
        if r.error:
            rows.append([n, r.served_model, f"ERROR: {r.error}", "", "-", s.answer])
            continue
        raw, _ = parse_response(r.text)
        ok = is_correct(raw, s.answer, s.answer_type, s.spec.categories, CFG["eval"]["numeric_abs_tol"])
        parsed = normalize(raw, s.answer_type, s.spec.categories)
        rows.append([n, r.served_model, r.text.strip()[:80], "" if parsed is None else str(parsed),
                     "correct" if ok else ("unparseable" if ok is None else "WRONG"), s.answer])
    return rows


_ASKS: list[float] = []
MAX_ASKS_PER_HOUR = 30  # public Space: protects the shared free Gemini quota


def ask_models(state_json):
    if not state_json:
        return []
    now = time.time()
    _ASKS[:] = [t for t in _ASKS if now - t < 3600]
    if len(_ASKS) >= MAX_ASKS_PER_HOUR:
        return [["(demo quota reached, try again in a few minutes)", "", "", "", "-", ""]]
    _ASKS.append(now)
    s = Sample.model_validate_json(state_json)
    rows = asyncio.run(_ask_all(s))
    return rows or [["(no API keys in .env)", "", "", "", "", s.answer]]


with gr.Blocks(title="Visual Task Factory") as demo:
    gr.Markdown("# Visual Task Factory - mandi price chart tasks\n"
                "Answers are computed **from the chart spec**, re-derived by classical CV (no ML), "
                "never taken from a model.")
    with gr.Row():
        with gr.Column(scale=1):
            preset = gr.Dropdown(PRESET_ORDER, value="medium", label="Difficulty preset")
            qtype = gr.Dropdown(QTYPES, value="argmax", label="Question type")
            seed = gr.Number(value=2026, label="Seed (reproducible)", precision=0)
            with gr.Accordion("Override knobs (auto = from preset)", open=False):
                labels = gr.Dropdown(YN, value="auto", label="Data labels shown")
                trunc = gr.Dropdown(YN, value="auto", label="Truncated y-axis")
                tight = gr.Dropdown(YN, value="auto", label="Small gaps (tight values)")
                legend = gr.Dropdown(YN, value="auto", label="Legend overlap")
                rot = gr.Dropdown(["auto", "0", "45", "90"], value="auto", label="X label rotation")
                grid = gr.Dropdown(["auto", "none", "sparse", "dense"], value="auto", label="Gridlines")
                ncat = gr.Number(value=0, label="# crops (0 = from preset)", precision=0)
            btn = gr.Button("Generate chart", variant="primary")
            ask = gr.Button("Ask the models")
        with gr.Column(scale=2):
            img = gr.Image(label="Generated chart", type="filepath")
            q = gr.Textbox(label="Question", interactive=False)
            a = gr.Textbox(label="Verified answer (by construction)", interactive=False)
            gates = gr.Markdown()
            knobs_out = gr.JSON(label="Knob settings")
    table = gr.Dataframe(headers=["model", "served by", "raw reply", "parsed", "verdict", "verified answer"],
                         label="Model answers vs verified answer", interactive=False)
    state = gr.State("")
    btn.click(generate, [preset, qtype, seed, labels, trunc, tight, legend, rot, grid, ncat],
              [img, q, a, knobs_out, gates, state, table])
    ask.click(ask_models, [state], [table])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
