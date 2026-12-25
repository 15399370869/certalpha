"""Replay archived workspace prescreens without registering a new trial or editing the report."""

import argparse
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from certalpha._paths import RUNS_DIR
from certalpha.holdout import MINING_END
from certalpha.orchestrator import compile_expression
from certalpha.portfolio_execution import safe_portfolio_execution
from certalpha.spec import FactorSpec
from certalpha.style_evidence import for_run, for_snapshot, unavailable
from certalpha.task_control import atomic_write_text
from certalpha.trade_journal import validate_journal
from scripts._ws_run_factor import _real_panel
from certalpha.factor_contract import DATA_SOURCE_FIELDS
from certalpha.factor_window import SIGNAL_VERSION, signal_window


@lru_cache(maxsize=1)
def _panel(start, end, universe, extra_fields):
    return _real_panel(
        "csmar", start, end, universe, "+".join(("close", *extra_fields))
    )


def replay(snap):
    original = snap.get("portfolio_execution") or {}
    journal = original.get("trade_journal") or {}
    factor = snap["factor"]
    data = snap.get("data") or {}
    if (
        not snap.get("evaluated")
        or snap.get("demo")
        or snap.get("evaluation_only")
        or factor.get("data_source") != "csmar"
        or original.get("status") != "COMPUTED"
        or not journal.get("complete")
        or not data.get("start")
        or not data.get("end")
        or data["end"] > MINING_END
    ):
        raise ValueError("缺少可重放的开发期 CSMAR 数据、区间或完整原始成交账本")
    validate_journal(journal)
    expr = factor["expression"]
    fields = {
        node.id
        for node in ast.walk(ast.parse(expr, mode="eval"))
        if isinstance(node, ast.Name)
    }
    extras = tuple(
        sorted(
            (fields & set(DATA_SOURCE_FIELDS["csmar"]))
            - {"open", "high", "low", "close", "volume", "amount"}
        )
    )
    bundle, panel, _ = _panel(data["start"], data["end"], data["universe"], extras)
    params = factor.get("params") or {}
    spec = FactorSpec("replay", "历史原式", "复核归档因子", expr, params=params)
    scores = archived_signal(spec, panel, original, data)
    history = (panel.loc[panel.index < scores.index[0]].tail(20)
               if data.get("signal_window") is not None else None)
    panel = panel.loc[scores.index]
    scores = scores * (-1 if params.get("direction") == -1 else 1)
    design = params.get("trading_design")
    prior = safe_portfolio_execution(
        scores, panel, corporate_actions=bundle.corporate_actions, trading_design=design,
        history_panel=history
    )
    new = prior.get("trade_journal") or {}
    if prior.get("status") != "COMPUTED":
        raise ValueError(
            "原始组合重放失败：" + str(prior.get("reason", "执行证据不足"))
        )
    checks = {
        "信号": prior["factor_hash"] == original.get("factor_hash"),
        "协议": prior["protocol_hash"] == original.get("protocol_hash"),
        "逐日账本": journal["daily"] == new["daily"],
    }
    checks.update(
        {k: new["identity"].get(k) == v for k, v in journal["identity"].items()}
    )
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("历史原组合重放不一致：" + "、".join(failed))
    return for_run(scores, panel, bundle.corporate_actions, design, original, "csmar",
                   history_panel=history)


def archived_signal(spec, panel, original, data):
    """Reconstruct only the recorded semantics, never retry another version on mismatch."""
    window = data.get("signal_window")
    if window is None:
        # Historical v2.4 formulas were recomputed on the clipped, union roster.
        # Drop membership only for this legacy expression, never for execution.
        legacy = panel.loc[original["date_start"]:original["date_end"]].drop(
            columns="universe_member", level=0)
        return compile_expression(spec, legacy)(legacy)
    if window.get("version") != SIGNAL_VERSION:
        raise ValueError("未知的历史信号计算版本")
    scores, actual = signal_window(compile_expression(spec, panel)(panel), panel)
    if (actual != window or actual["evaluation_start"] != original["date_start"]
            or str(scores.index[-1])[:10] != original["date_end"]):
        raise ValueError("预热或评价区间与归档不一致")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_ids", nargs="*")
    args = ap.parse_args()
    root = Path(RUNS_DIR) / "workspace"
    rows = [
        json.loads(s)
        for s in (root / "history.jsonl").read_bytes().splitlines()
        if s.strip()
    ]
    ids = {r["runId"] for r in rows if r.get("kind") == "prescreen"}
    for rid in sorted(
        ids.intersection(args.run_ids) if args.run_ids else ids, reverse=True
    ):
        path = root / rid / "report_snapshot.json"
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            snap = json.loads(raw)
            if not isinstance(snap, dict):
                raise ValueError("历史快照格式错误")
        except (OSError, ValueError, RecursionError) as exc:
            print(rid, "跳过无法读取的历史快照", type(exc).__name__, flush=True)
            continue
        if snap.get("kind") != "prescreen" or not snap.get("evaluated"):
            continue
        old = for_snapshot(path, raw, snap) or {}
        if old.get("status") == "computed":
            continue
        digest = hashlib.sha256(raw).hexdigest()
        target = path.with_name("style_attribution.json")
        print(rid, "读取归档并复核原始成交账本", flush=True)
        try:
            result = replay(snap)
        except (ValueError, KeyError, OSError, ArithmeticError) as exc:
            result = unavailable(str(exc))
        except Exception as exc:
            print(rid, "归因重放失败，保留原归档", type(exc).__name__, flush=True)
            continue
        if ((old.get("status") == "partial" and result["status"] != "computed")
                or (target.exists() and result["status"] == "unavailable")):
            print(rid, "未取得更完整证据，保留原归档", result.get("reason", ""), flush=True)
            continue
        atomic_write_text(
            target,
            json.dumps(
                {"snapshot_sha256": digest, "result": result},
                ensure_ascii=False,
                allow_nan=False,
            ),
        )
        print(rid, result["status"], result.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
