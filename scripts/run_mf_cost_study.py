"""Run with python -m scripts.run_mf_cost_study INPUT OUTPUT [--workers 2]."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.score_store import read_scores, write_scores

from certalpha.mf_cost_study import PAIRS, make_scores, relative, paired_net
from certalpha.multifactor_comparison import paired_delta
from certalpha.portfolio_execution import run_portfolio_execution
from scripts.prepare_mf_cost_study import digest

REGISTRY = Path("profiles/pku_certalpha/evaluation_protocol_registry_v1.json")
POLICY = dict(capital_cny=1_000_000, participation_rate=.01, rebalance_days=5,
              top_n=30, protocol_ref="portfolio_execution@6.0.0")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


_WORKER_PANEL = None


def _prepare_worker(src):
    global _WORKER_PANEL
    _WORKER_PANEL = (src, pd.read_parquet(src / "panel.parquet"))


def replay(args):
    src, out, key = args
    panel = (_WORKER_PANEL[1] if _WORKER_PANEL and _WORKER_PANEL[0] == src
             else pd.read_parquet(src / "panel.parquet"))
    scores = read_scores(out / "scores.parquet", key)
    start = panel.index.get_loc(scores.index[0])
    end = panel.index.get_loc(scores.index[-1])+5
    book = panel.iloc[start:end+1]
    book.attrs["universe_coverage"] = read(src / "pit.json")["universe_coverage"]
    if not book.index[:-1:5].equals(scores.index):
        raise ValueError("execution calendar differs")
    events = [row for row in read(src/"actions.json")["rows"]
              if book.index[0] < pd.Timestamp(row["ex_date"]) <= book.index[-1]]
    result = run_portfolio_execution(scores.reindex(book.index), book,
        history_panel=panel.iloc[start-20:start], corporate_actions=events,
        protocol_registry_path=str(REGISTRY), **POLICY)
    if result["execution_data_quality"]["problems"] or result["execution_evidence"]["state_uncertainties"]:
        raise ValueError("execution evidence unavailable")
    journal = result["trade_journal"]
    daily = pd.DataFrame(journal["daily"])
    equity = np.r_[journal["initial_cash_cents"], daily.equity_cents.to_numpy()]
    nav = pd.Series(equity/equity[0], index=book.index, name=key)
    if (not journal["complete"] or daily.date.tolist() != book.index[1:].strftime("%Y-%m-%d").tolist()
            or not np.isclose(nav.iloc[-1]-1, result["summary"]["net_return"], atol=1e-10, rtol=0)):
        raise ValueError("journal mismatch")
    with gzip.open(out/f"{key}.json.gz", "wt", encoding="utf8", compresslevel=2) as f:
        json.dump(result, f, ensure_ascii=False, default=str)
    ev = result["execution_evidence"]
    record = dict(method=key, **result["summary"], **result["cost_detail"],
                  mdd=(nav/nav.cummax()-1).min(), fills=len(journal["trades"]),
                  partial=result["portfolio"]["partial_order_count"],
                  conflicts=len(ev["state_conflicts"]), uncertain=len(ev["state_uncertainties"]),
                  stale=len(ev["stale_signal_valuations"]), journal_sha256=journal["sha256"])
    print("finished", key, record["net_return"], flush=True)
    return record, nav


def summarize(src, out, results, signals):
    bench = pd.read_csv(src/"benchmark.csv", parse_dates=["date"], index_col="date").iloc[:,0]
    records, curves = zip(*results)
    nav = pd.concat(curves, axis=1)
    bench = bench.loc[:nav.index[-1]]
    if not bench.index.equals(nav.index):
        raise ValueError("primary benchmark must span the entire experiment")
    nav[bench.name] = bench/bench.iloc[0]
    nav.to_csv(out/"nav.csv", index_label="date")
    by_day = signals.pivot(index="date", columns="method", values="ic")
    for r in records:
        key = r["method"]
        data = signals.loc[signals.method.eq(key)]
        r.update(icir=data.ic.mean()/data.ic.std(), mean_ic=data.ic.mean(),
                 min_stocks=data.n_score.min(), max_factor=data[["w_a","w_b","w_c"]].max().max(),
                 max_change=data.w_a.diff().abs().max(), mean_change=data.w_a.diff().abs().mean(),
                 **{k:data[k].mean() for k in ("industry_tv","abs_size","abs_vol")})
        for prefix, base in [("index", bench), ("equal", nav.equal)]:
            r.update({prefix+"_"+k:v for k,v in relative(nav[key],base).items()})
        r["index_end"] = bench.index[-1].date()
        r["net_at_index_end"] = nav.loc[bench.index[-1], key]-1
    pd.DataFrame(records).set_index("method").to_csv(out/"summary.csv")
    pairs = []
    for key, base in PAIRS.items():
        a, b = nav[key], nav[base]
        pairs.append(dict(after=key, before=base, **paired_delta(by_day[key], by_day[base]),
                          **relative(a,b), **paired_net(a,b)))
    pd.DataFrame(pairs).to_csv(out/"paired.csv", index=False)
    paths = [REGISTRY, src/"manifest.json", Path(__file__), Path("certalpha/mf_cost_study.py"),
             Path("certalpha/portfolio_execution.py"), Path("certalpha/multifactor_comparison.py"),
             Path("scripts/prepare_mf_cost_study.py"), Path("certalpha/score_store.py"), *out.iterdir()]
    (out/"run.json").write_text(json.dumps(dict(policy=POLICY, benchmark=bench.name,
        index_end=str(bench.index[-1].date()), industry="P0218", change=.1, cap=.70,
        files={str(p):digest(p) for p in paths if p.is_file()}),indent=2), encoding="utf8")


def main(src, out, workers, through="2026-09-22"):
    meta = read(src/"manifest.json")
    for name, expected in meta["files"].items():
        if digest(src/name) != expected:
            raise ValueError(f"input changed: {name}")
    out.mkdir(parents=True, exist_ok=False)
    panel = pd.read_parquet(src/"panel.parquet")
    reference = pd.read_csv(src/"reference.csv", parse_dates=["date"], index_col="date")
    scores, signals = make_scores(panel, reference, meta["payload"], pd.read_parquet(src/"industry.parquet"))
    from certalpha.execution_data_quality import require_execution_panel
    start = panel.index.get_loc(reference.index[0])
    end = panel.index.get_loc(pd.Timestamp(through))
    if (end-start) % 5 or end <= start or end > panel.index.get_loc(reference.index[-1])+5:
        raise ValueError("end must be a complete five-session valuation boundary")
    sample = panel.iloc[start:end+1]
    benchmark = pd.read_csv(src/"benchmark.csv", parse_dates=["date"], index_col="date").iloc[:,0]
    relative(pd.Series(1., index=sample.index), benchmark.loc[:through])
    if not sample.index.equals(benchmark.loc[:through].index):
        raise ValueError("missing benchmark dates")
    quality = require_execution_panel(sample)
    (out/"quality.json").write_text(json.dumps(quality, indent=2), encoding="utf8")
    scores = {k:v.loc[sample.index[:-1:5]] for k,v in scores.items()}
    signals = signals.loc[signals.date < sample.index[-1]].copy()
    signals.to_csv(out/"signals.csv", index=False)
    write_scores(out/"scores.parquet", scores)
    print("verified", len(signals.date.unique()), "dates,", len(scores), "methods", flush=True)
    jobs = [(src, out, key) for key in scores]
    with ProcessPoolExecutor(max_workers=workers, initializer=_prepare_worker, initargs=(src,)) as pool:
        results = list(pool.map(replay, jobs))
    summarize(src, out, results, signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--through", default="2026-09-22")
    args = parser.parse_args()
    main(args.src, args.out, args.workers, args.through)
