"""Freeze supplemental inputs separately from the unchanged previous execution panel."""
import argparse
import json
from pathlib import Path

import pandas as pd

from certalpha.csmar_loader import load_finance_panels_b
from certalpha.pit_data import get_panel
from scripts.prepare_mf_cost_study import digest

BASE = Path("outputs/mf_cost_1212/input")
ROOT = Path("outputs/mf_opt_1212")
END = "2026-09-22"
START = "2024-12-09"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def checked_base():
    for name, sha in read(BASE/"manifest.json")["files"].items():
        if digest(BASE/name) != sha:
            raise ValueError("old study input drift: "+name)
    return pd.read_parquet(BASE/"panel.parquet").loc[:END]


def prepare(kind, root):
    root.mkdir(parents=True, exist_ok=True)
    dst = root/f"{kind}.parquet"
    if dst.exists():
        raise FileExistsError(dst)
    if kind == "finance":
        market = checked_base()
        fin, meta = load_finance_panels_b(market.index, market["close"].columns, quarantine_invalid=True, pit_version="legacy_v1")
        # Avoid assuming that a filing date implies availability before that close.
        data = pd.concat({k:fin[k].shift(1) for k in ("roe","equity_parent","ocf")},axis=1)
        meta.update(extra_trading_day_lag=1, market_sha256=digest(BASE/"panel.parquet"))
    else:
        hs = kind=="hs300"
        pit = get_panel(fields=["close","open","volume","universe_member","industry"],
            start="2022-11-01" if hs else "2024-10-08", end="2024-12-06" if hs else END,
            universe=kind, asof_rule="after_close", adjustment="csmar_total_return",
            classification_id="P0218", pit_version="legacy_v1")
        meta = pit.metadata
        data = pd.DataFrame(pit.data,copy=False)
        print(meta["universe_coverage"]["status"],flush=True)
    data.to_parquet(dst)
    meta["file_sha256"] = digest(dst)
    (root/f"{kind}.json").write_text(json.dumps(meta,default=str),encoding="utf8")
    print(kind,data.shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["finance","hs300","zz1000"])
    p.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args()
    prepare(args.kind,args.root)
