"""Run all gates over data/dataset.jsonl and write the verified flags back.

Order: Gate 2 + Gate 3 (cheap, local) -> Gate 1 on the survivors (API calls) -> verified.
Also writes results/gate_reasons.csv, results/funnel.json and the human-audit CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict

from generator.schema import GateResults, abs_path, load_config, read_jsonl, write_jsonl
from verify.audit_export import export_audit
from verify.gate1_blind import run_blind
from verify.gate2_evidence import check_gate2
from verify.gate3_cv import check_gate3

log = logging.getLogger("verify")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gate1", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    ds_path = abs_path(cfg["paths"]["dataset"])
    samples = read_jsonl(ds_path)
    res_dir = abs_path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)

    reasons_rows = []
    for s in samples:
        ok2, r2 = check_gate2(s, cfg)
        ok3, r3 = check_gate3(s, cfg)
        s.gate_results = GateResults(gate1=None, gate2=ok2, gate3=ok3)
        if r2 or r3:
            reasons_rows.append([s.id, s.type, s.preset, ";".join(r2), ";".join(r3)])
    log.info("gate2 pass %d/%d | gate3 pass %d/%d", sum(s.gate_results.gate2 for s in samples),
             len(samples), sum(s.gate_results.gate3 for s in samples), len(samples))

    # Gate 1 on survivors of 2+3 (main dataset only; controls inherit family verdicts).
    survivors = [s for s in samples if s.gate_results.gate2 and s.gate_results.gate3]
    fam = None
    if cfg["verify"]["gate1"]["enabled"] and not a.skip_gate1:
        fam = run_blind(survivors, cfg)
        if fam is None:
            log.warning("Gate 1 skipped: no API keys found (gate1 stays null). Add keys and rerun.")
        else:
            log.info("Gate 1 families: %s", json.dumps(fam, indent=1))
    for s in samples:
        if fam is not None and s.type in fam and fam[s.type]["flagged"] is not None:
            s.gate_results.gate1 = not fam[s.type]["flagged"]
        # verified = passes gate2 & gate3 and is not flagged by gate1 (None = gate1 not run)
        s.verified = bool(s.gate_results.gate2 and s.gate_results.gate3
                          and s.gate_results.gate1 is not False)
    write_jsonl(ds_path, samples)

    with open(res_dir / "gate_reasons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "preset", "gate2_reasons", "gate3_reasons"])
        w.writerows(reasons_rows)
    by = defaultdict(lambda: Counter())
    for s in samples:
        by[s.type]["raw"] += 1
        by[s.type]["verified"] += s.verified
    funnel = {"raw": len(samples), "gate2": sum(bool(s.gate_results.gate2) for s in samples),
              "gate3": sum(bool(s.gate_results.gate3) for s in samples),
              "verified": sum(s.verified for s in samples),
              "gate1_run": fam is not None, "gate1_families": fam,
              "per_type": {t: dict(c) for t, c in by.items()}}
    (res_dir / "funnel.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    log.info("VERIFIED %d / %d raw", funnel["verified"], funnel["raw"])
    if funnel["verified"]:
        log.info("audit sheet -> %s", export_audit(cfg))


if __name__ == "__main__":
    main()
