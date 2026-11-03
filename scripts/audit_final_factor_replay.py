"""Write-once development-only replay evidence; no holdout or returns read."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha import pku_data
from certalpha.factor_postprocess import replay_postprocessed_factor
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("Evidence must be written to a new path")
    source = pku_data.provenance()
    if pd.Timestamp(source["date_range"][1]) >= pd.Timestamp(pku_data.FINAL_VAL_START):
        raise ValueError("Use an explicitly development-only prepared dataset")
    # Selection rule fixed before values: first 160 sessions and first 32 codes
    # in lexical order. No return/IC-dependent sample or formula selection.
    close = pku_data.load_panel("train", "close")
    codes = sorted(close.columns)[:32]
    close = close.iloc[:160].loc[:, codes]
    amount = pku_data.load_panel("train", "amount").reindex_like(close)
    panel = pd.concat({"close": close, "amount": amount}, axis=1)
    cfg = SimpleNamespace(winsorize=True, neutralize_amount=True,
                          winsorize_lower=.01, winsorize_upper=.99, seed=20261023)
    spec = FactorSpec(factor_id="prefix-replay-diagnostic", hypothesis="fixed diagnostic only",
                      economic_rationale="not an efficacy test", expression="close/delay(close,5)-1")
    def rebuild(p):
        return compile_expression(spec, p)(p)
    _, _, report = replay_postprocessed_factor(rebuild, panel, cfg, [40, 80, 120, 159])
    report.update({"source": str(pku_data.DATA), "prepared_manifest_sha256": pku_data.batch_data_manifest_hash(),
                   "source_date_range": source["date_range"], "sample_date_range": [str(close.index[0]), str(close.index[-1])],
                   "codes": list(codes), "expression": spec.expression, "holdout_values_read": False,
                   "independent_sample": False, "efficacy_claim": False,
                   "end_to_end_no_lookahead_certified": False})
    report["code_sha256"] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
        "certalpha/factor_postprocess.py", "certalpha/full_pipeline_lookahead.py",
        "certalpha/orchestrator.py", "certalpha/neutralize.py", "certalpha/pku_data.py",
        "scripts/audit_final_factor_replay.py")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"verdict": report["verdict"], "points": len(report["points"]),
                      "out": str(out), "errors": report["errors"]}, ensure_ascii=False))
    return 0 if report["verdict"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
