"""Build decision-close execution forecasts for the multifactor runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.multifactor_runner import file_hash
from certalpha.portfolio_execution import _field, _fields


def build_forecasts(
    panel: pd.DataFrame,
    *,
    capital_cny: float,
    participation_rate: float,
    linear_cost_bps: float,
    impact_bps_at_capacity: float,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Use trailing traded amounts and states observable at each decision close."""
    parameters = (capital_cny, participation_rate, linear_cost_bps, impact_bps_at_capacity)
    if not all(np.isfinite(parameters)) or not (
        capital_cny > 0 and 0 < participation_rate <= 1
        and linear_cost_bps >= 0 and impact_bps_at_capacity >= 0
    ):
        raise ValueError("资金、参与率和成本参数超出有效范围")
    dates = panel.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.tz is not None
            or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing
            or not dates.equals(dates.normalize())):
        raise ValueError("行情日期必须为非空、严格递增的本地交易日")
    required = {"amount", "is_listed", "is_delisted", "is_suspended", "has_market_row", "universe_member"}
    missing = required - _fields(panel)
    if missing:
        raise ValueError(f"行情缺少交易额度字段 {sorted(missing)}")
    amount = _field(panel, "amount").astype(float)
    if amount.shape[1] == 0:
        raise ValueError("行情没有证券列")
    states = {}
    for name in sorted(required - {"amount"}):
        frame = _field(panel, name)
        if not frame.columns.equals(amount.columns):
            raise ValueError(f"{name} 证券轴与 amount 不一致")
        if not frame.isin([True, False]).to_numpy().all():
            raise ValueError(f"{name} 含缺失或非布尔状态")
        states[name] = frame.astype(bool)
    listed = states["is_listed"] & ~states["is_delisted"]
    tradable = listed & ~states["is_suspended"] & states["has_market_row"]
    values = amount.to_numpy()
    if np.isinf(values).any() or (amount < 0).to_numpy().any():
        raise ValueError("成交额含无穷值或负值")
    if (amount.isna() & tradable).to_numpy().any():
        raise ValueError("存在可交易但成交额缺失的股票日期")
    # A zero-volume, prelisting or suspended row does not establish liquidity.
    adv = amount.where(tradable & amount.gt(0)).rolling(20, min_periods=5).mean()
    cap = (adv * (participation_rate / capital_cny)).clip(upper=1)
    sell = cap.where(tradable, 0.).fillna(0.)
    buy = sell.where(states["universe_member"], 0.)
    # At the estimated capacity, quadratic cost per unit traded equals the
    # specified impact rate. When both directions are blocked, cost is unused.
    quadratic = (impact_bps_at_capacity / 10000 / sell.where(sell.gt(0))).fillna(0.)
    if not np.isfinite(quadratic.to_numpy()).all():
        raise ValueError("流动性过低或冲击参数过大，二次成本系数溢出")
    linear = pd.DataFrame(linear_cost_bps / 10000, index=dates, columns=amount.columns)
    return {
        "trade:buy_capacity": buy, "trade:sell_capacity": sell,
        "trade:linear_cost": linear, "trade:quadratic_cost": quadratic,
    }, {
        "rows": len(dates), "securities": len(amount.columns),
        "tradable_cells_without_capacity": int((tradable & sell.eq(0)).to_numpy().sum()),
        "buy_capacity_positive_cells": int(buy.gt(0).to_numpy().sum()),
        "sell_capacity_positive_cells": int(sell.gt(0).to_numpy().sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-version", required=True)
    parser.add_argument("--capital-cny", required=True, type=float)
    parser.add_argument("--participation-rate", required=True, type=float)
    parser.add_argument("--linear-cost-bps", required=True, type=float)
    parser.add_argument("--impact-bps-at-capacity", required=True, type=float)
    args = parser.parse_args()

    panel_path = args.panel.resolve()
    source_hash = file_hash(panel_path)
    panel = pd.read_parquet(panel_path)
    if file_hash(panel_path) != source_hash:
        raise ValueError("读取期间源行情发生变化")
    if not args.data_version.strip():
        raise ValueError("必须记录数据版本")
    parameters = {
        "capital_cny": args.capital_cny, "participation_rate": args.participation_rate,
        "linear_cost_bps": args.linear_cost_bps,
        "impact_bps_at_capacity": args.impact_bps_at_capacity,
    }
    frames, coverage = build_forecasts(panel, **parameters)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    hashes = {}
    for key, frame in frames.items():
        path = output / (key.split(":", 1)[1] + ".parquet")
        frame.to_parquet(path)
        inputs[key] = str(path)
        hashes[key] = file_hash(path)
    receipt = {
        "schema": "multifactor-execution-forecasts-v1",
        "data_version": args.data_version,
        "source_panel": str(panel_path), "source_sha256": source_hash,
        "builder_sha256": file_hash(Path(__file__)),
        "start": panel.index[0].date().isoformat(), "end": panel.index[-1].date().isoformat(),
        "asof": "decision_close", "adv_window": 20, "adv_min_observations": 5,
        "parameters": parameters, "coverage": coverage,
        "inputs": inputs, "sha256": hashes,
    }
    temporary = output / "receipt.json.tmp"
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.rename(output / "receipt.json")
    print(output / "receipt.json")


if __name__ == "__main__":
    main()
