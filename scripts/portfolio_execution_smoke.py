# -*- coding: utf-8 -*-
"""用真实 PIT 数据生成组合执行层的可复核冒烟证据。

该脚本只验证执行链能在真实面板上完成同池同窗的 IC→gross→cost→net→capacity
计算，不把示例 20 日动量的表现解释为有效因子证据。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha.pit_data import get_corporate_actions, get_panel
from certalpha.portfolio_execution import REQUIRED_FIELDS, run_portfolio_execution


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="hs300", choices=("hs300", "a500", "zz1000", "all"))
    ap.add_argument("--start", default="2022-01-04")
    ap.add_argument("--end", default="2022-06-30")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--participation", type=float, default=0.01)
    ap.add_argument("--out", default=str(
        REPO / "certalpha_runs" / "audits" /
        "portfolio_execution_v6_smoke.json"))
    args = ap.parse_args()
    if Path(args.out).exists():
        raise ValueError('output exists; use a new run artifact')
    def source_snapshot():
        paths = sorted((REPO / 'certalpha').rglob('*.py')) + [
            Path(__file__).resolve(),
            REPO / 'profiles/pku_certalpha/evaluation_protocol_registry_v1.json']
        return {str(p.relative_to(REPO)).replace('\\', '/'): _sha256(p) for p in paths}
    frozen_sources = source_snapshot()

    pit = get_panel(
        fields=sorted(REQUIRED_FIELDS | {"limit_status_known"}), universe=args.universe,
        start=args.start, end=args.end, asof_rule="after_close",
        adjustment="csmar_total_return", availability_lag=0)
    scores = pit.field("close").pct_change(20)
    actions = get_corporate_actions(
        codes=pit.bundle.codes,
        start=str(pit.data.index.min().date()),
        end=str(pit.data.index.max().date()))
    result = run_portfolio_execution(
        scores, pit.data, corporate_actions=actions["rows"],
        top_n=args.top_n, rebalance_days=5,
        capital_cny=args.capital, participation_rate=args.participation)
    if source_snapshot() != frozen_sources:
        raise RuntimeError('source inventory/content changed during execution; evidence rejected')

    sources = [
        REPO / "scripts" / "portfolio_execution_smoke.py",
        REPO / "certalpha" / "portfolio_execution.py",
        REPO / "certalpha" / "execution_core.py",
        REPO / "certalpha" / "execution_schema.py",
        REPO / "certalpha" / "execution_metrics.py",
        REPO / "certalpha" / "pit_data.py",
        REPO / "profiles" / "pku_certalpha" / "evaluation_protocol_registry_v1.json",
    ]
    payload = {
        "schema": "certalpha.portfolio-execution-smoke-evidence/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "real-data execution integration smoke; not factor efficacy evidence",
        "configuration": {
            "universe": args.universe, "start": args.start, "end": args.end,
            "score": "20-trading-day adjusted-close momentum",
            "top_n": args.top_n, "rebalance_days": 5,
            "capital_cny": args.capital,
            "participation_rate": args.participation,
            "asof_rule": "after_close", "adjustment": "csmar_total_return",
        },
        "data": {
            "stocks": len(pit.bundle.codes), "days": len(pit.data.index),
            "query_hash": pit.metadata["query_hash"],
            "contract_hash": pit.metadata["contract_hash"],
            "source_manifest_anchor": pit.metadata["source_manifest_anchor"],
            "corporate_actions": actions["metadata"],
            "corporate_action_rows": len(actions["rows"]),
        },
        "source_sha256": frozen_sources,
        "result": result,
        "interpretation": (
            "This artifact proves the registered execution pipeline ran on the bound PIT "
            "window and produced reconciled execution metrics. It does not prove the smoke "
            "factor is economically valid or will perform out of sample."
        ),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    digest = _sha256(out)
    sidecar = out.with_suffix(out.suffix + ".sha256")
    side_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    side_tmp.write_text(f"{digest}  {out.name}\n", encoding="ascii")
    side_tmp.replace(sidecar)
    print(json.dumps({
        "status": result["status"], "out": str(out),
        "sha256": digest,
        "protocol_ref": result["protocol_ref"],
        "query_hash": pit.metadata["query_hash"],
        "summary": result["summary"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
