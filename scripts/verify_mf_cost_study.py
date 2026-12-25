"""Independent ledger and matched-experiment checks, including the daily NAV identity."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.trade_journal import validate_journal
from scripts.prepare_mf_cost_study import digest


def verify(out):
    run = json.loads((out/"run.json").read_text(encoding="utf8"))
    for filename, expected in run["files"].items():
        if digest(Path(filename)) != expected:
            raise ValueError("changed file: " + filename)
    nav = pd.read_csv(out/"nav.csv", index_col="date")
    signals = pd.read_csv(out/"signals.csv")
    stats = pd.read_csv(out/"summary.csv", index_col="method")
    index = nav[run["benchmark"]]
    baseline, audit = None, []
    for key, r in stats.iterrows():
        with gzip.open(out/f"{key}.json.gz","rt", encoding="utf8") as f:
            obj = json.load(f)
        journal = obj["trade_journal"]
        validate_journal(journal)
        ident = {k:v for k,v in journal["identity"].items() if k != "factor_hash"}
        if baseline is None:
            baseline = ident
        if (ident != baseline or obj["execution_data_quality"]["problems"]
                or obj["execution_evidence"]["state_uncertainties"] or obj["execution_evidence"]["state_conflicts"]):
            raise ValueError(key+" input mismatch or unknown states")
        initial = journal["initial_cash_cents"]
        days = pd.DataFrame(journal["daily"]).set_index("date")
        if not days.index.equals(nav.index[1:]) or journal["initial_date"] != nav.index[0]:
            raise ValueError("date mismatch")
        np.testing.assert_array_equal(days.cash_cents+days.market_value_cents, days.equity_cents)
        np.testing.assert_allclose(nav[key].iloc[1:], days.equity_cents/initial, rtol=0, atol=1e-12)
        orders = {order["order_id"]:order for order in journal["orders"]}.values()
        unfilled = sum((o["outstanding_qty"]+o["cancelled_qty"])*o["ref_price_cents"] for o in orders)
        intent = sum(o["intent_qty"]*o["ref_price_cents"] for o in orders)
        trades = pd.DataFrame(journal["trades"])
        total = trades[["commission_cents","stamp_tax_cents","slippage_cents","impact_cents"]].sum().sum()
        turnover = (trades.fill_qty*trades.ref_price_cents).sum()/initial
        n = nav[key].to_numpy()
        b = index.to_numpy()
        active = n[1:]/n[:-1]-b[1:]/b[:-1]
        ic = signals.loc[signals.method == key].set_index("date")
        calculated = [n[-1]-1, n[-1]-b[-1], (n/np.maximum.accumulate(n)-1).min(),
                      np.sqrt(252)*active.mean()/active.std(ddof=1), turnover,
                      unfilled/intent, total/100, len(trades), ic.ic.mean()/ic.ic.std()]
        np.testing.assert_allclose(calculated,[r.net_return,r.index_excess,r.mdd,r.index_ir,
                                   r.turnover,r.unfilled_weight,r.total_cny,r.fills,r.icir],
                                   atol=1e-9,rtol=0)
        targets = {d["signal_date"]:"|".join(t["instrument"] for t in sorted(
            d["targets"],key=lambda t:t["rank"])) for d in journal["days"] if d["targets"]}
        if targets != ic.target.to_dict():
            raise ValueError(key+" ranks differ on "+str([d for d in ic.index if targets.get(d)!=ic.at[d,"target"]][:5]))
        if key.endswith(("_cap","_limit")):
            if (ic[["w_a","w_b"]].max().max() > .7000000001 or
                (key.endswith("_limit") and np.abs(np.diff(np.r_[.5,ic.w_a])).max()>.1000000001)):
                raise ValueError("constraint violation")
        audit.append(dict(method=key, periods=len(targets), days=len(days), fills=len(trades),
                          actual_notional_cny=trades.notional_cents.sum()/100,
                          missing_states=r.uncertain, status="PASS"))
        print("verified", key, flush=True)
    pd.DataFrame(audit).to_csv(out/"verified.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    verify(parser.parse_args().out)
