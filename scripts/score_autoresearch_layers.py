"""Reconstruct two diagnostics from verified, already completed development studies."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.autoresearch_benchmark import verify
from certalpha.autoresearch_layers import build, review_file, digest, GATE, BUY, SELL, H, K
from certalpha.autoresearch_web import folder
from certalpha import exposure_review
from run_bounded_factor_research import inputs, sha, PROTOCOL, P, load
from certalpha.factor_diagnostics import Period


def validate(p, dates):
    s = p["source"]
    bucket = {PROTOCOL["universe"]:0, "CSMAR daily members, code modulo 17 equals one":1}[s["universe"]]
    expected = ["2022-01-01","2023-08-07"] if bucket else ["2021-01-01","2021-12-31"]
    fields = dict(panel=P.name, warmup_days=120, buy=BUY, sell=SELL, holding=H, top=K,
                  timing="next_open", blend="50% trend60 + 50% candidate", invalid_entry="cash",
                  invalid_exit="exclude entire cycle", pandas=pd.__version__, audit=expected)
    if (dates != expected or p["search"] != ["2019-01-01","2020-12-31"]
            or any(s.get(k)!=v for k,v in fields.items())
            or p["gate"] != {k:getattr(GATE,k) for k in ("min_pairs","min_coverage","min_net_gain","max_ic_loss")}):
        raise ValueError("unsupported evaluation protocol")
    for name in ("factor_diagnostics", "factor_repair", "panel_loader", "orchestrator",
                 "prescreen", "bounded_factor_research", "holdout"):
        k = "certalpha/"+name+".py"
        if s["code"][k] != sha(ROOT/k):
            raise ValueError("source changed: "+k)
    key = "scripts/run_branch_ablation.py"
    if s["code"][key] != sha(ROOT/key) or s["files"] != inputs():
        raise ValueError("source panel mismatch")
    if p.get("contract_version") in ("v2.17","v2.18"):
        from research_sources import CLOCK
        if s.get("report_clock")!=CLOCK:
            raise ValueError("unexpected report availability rule")
        for key in ("scripts/research_sources.py","certalpha/research_v218.py","certalpha/factor_contract.py"):
            if s["code"].get(key)!=sha(ROOT/key):
                raise ValueError("changed source scorer: "+key)
        if not s.get("extra_files"):
            raise ValueError("unbound additional sources")
    return bucket


def run_review(directory, *, exposure_only=False):
    directory = Path(directory).resolve()
    if directory != folder(directory.name).resolve():
        raise ValueError("only workspace studies are supported")
    proof = verify(directory)
    summary = json.loads((directory/"summary.json").read_bytes())
    if proof["tail"] != summary["tail"]:
        raise ValueError("study changed")
    bucket = validate(summary["protocol"], summary["audit"])
    def period(dates):
        if summary["protocol"]["contract_version"] in ("v2.17","v2.18"):
            from research_sources import period as expanded
            return expanded(dates,bucket,expected=summary["protocol"]["source"]["extra_files"])
        start,end = dates
        warm = str((pd.Timestamp(start)-pd.Timedelta(days=120)).date())
        return Period(load(warm,end,bucket=bucket),start,end)
    if exposure_review.eligible(summary):
        for name in ("research_v216","research_v215","economic_hypotheses","mechanism_stress"):
            key="certalpha/"+name+".py"
            if summary["protocol"]["source"]["code"][key]!=sha(ROOT/key):
                raise ValueError("screen source changed: "+key)
        data=exposure_review.build(directory,summary,proof,period(summary["protocol"]["search"]))
        if verify(directory)["tail"] != data["tail"]:
            raise ValueError("journal changed")
        write_result(exposure_review.path_for(directory),data)
        if exposure_only:
            return data
    elif exposure_only:
        raise ValueError("requires V2.15 with exposure sources bound")
    data = build(directory,summary,period)
    if verify(directory)["tail"] != data["tail"]:
        raise ValueError("journal changed")
    write_result(review_file(directory),data)
    return data


def write_result(path,data):
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps(dict(data=data,digest=digest(data)),ensure_ascii=False,allow_nan=False,
                         separators=(",",":"))
    with tempfile.NamedTemporaryFile("w",encoding="utf8",dir=path.parent,delete=False) as f:
        f.write(payload)
    os.replace(f.name,path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",nargs="+")
    parser.add_argument("--exposure-only", action="store_true")
    args=parser.parse_args()
    for study in args.study:
        d = run_review(folder(study),exposure_only=args.exposure_only)
        print(study,d["schema"],len(d["rows"]),"candidates",flush=True)

