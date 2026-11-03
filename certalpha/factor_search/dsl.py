# -*- coding: utf-8 -*-
"""受限因子 DSL: 模板臂 (arms) + 离散参数空间 + 实例化。

字段词表锚定实证: 既有 factory 池 120 候选只用 open/high/low/close/volume/amount,
算子只用 ts_mean/delay/corr/ts_std/ts_max/ts_delta/ts_min/ts_rank/ts_sum/rank/abs/resi。
本 DSL 在同一词表上开模板, 不引入新算子 (扩展算子 = 协议变更, 另行裁定)。
方向 direction ∈ {+1,-1} 与 post_transform ∈ {identity,rank} 为 TPE 参数 (裁定文档 §二)。
"""
import random
from typing import Callable

W = (5, 10, 20, 40, 60)
W_PAIR = ((5, 20), (5, 40), (5, 60), (10, 20), (10, 40), (10, 60), (20, 40), (20, 60))
DIRECTION = (1, -1)
TRANSFORM = ("identity", "rank")
PX = ("close", "open")
VOL = ("volume", "amount")


def _wrap(f: str, d: int, t: str) -> str:
    e = f"({f})" if f[0] == "-" or " " in f else f
    if t == "rank":
        e = f"rank({e})"
    return f"-({e})" if d == -1 else e


def _mk(name: str, space: dict, fn: Callable[[dict], str]) -> dict:
    sp = dict(space)
    sp["direction"] = list(DIRECTION)
    sp["transform"] = list(TRANSFORM)
    return {"name": name, "space": sp,
            "build": lambda p, _fn=fn: _wrap(_fn(p), int(p["direction"]),
                                             str(p["transform"]))}


ARMS = [
    _mk("mom_vs_center", {"X": PX, "w": W},
        lambda p: f"{p['X']} / ts_mean({p['X']}, {p['w']}) - 1"),
    _mk("mom_vs_extreme", {"X": PX, "w": W, "mode": ("max", "min")},
        lambda p: f"{p['X']} / ts_{p['mode']}({p['X']}, {p['w']}) - 1"),
    _mk("mom_delta", {"X": PX, "w": W},
        lambda p: f"ts_delta({p['X']}, {p['w']}) / delay({p['X']}, {p['w']})"),
    _mk("mom_rank_ret", {"X": PX, "w": W},
        lambda p: f"ts_rank({p['X']} / delay({p['X']}, 1) - 1, {p['w']})"),
    _mk("vol_level", {"X": PX, "w": W},
        lambda p: f"ts_std({p['X']} / delay({p['X']}, 1) - 1, {p['w']})"),
    _mk("vol_ratio", {"X": PX, "wp": W_PAIR},
        lambda p: (f"ts_std({p['X']}, {p['wp'][0]}) / "
                   f"(ts_std({p['X']}, {p['wp'][1]}) + 1e-9)")),
    _mk("pv_corr", {"X": PX, "V": VOL, "w": W},
        lambda p: f"corr(rank({p['X']}), rank({p['V']}), {p['w']})"),
    _mk("flow_activity", {"V": VOL, "w": W},
        lambda p: (f"ts_mean({p['V']}, {p['w']}) / "
                   f"delay(ts_mean({p['V']}, {p['w']}), {p['w']}) - 1")),
    _mk("amp_range", {"w": W},
        lambda p: f"ts_mean((high - low) / (open + 1e-9), {p['w']})"),
    _mk("range_position", {"w": W},
        lambda p: (f"(ts_max(high, {p['w']}) - close) / "
                   f"(ts_max(high, {p['w']}) - ts_min(low, {p['w']}) + 1e-9)")),
    _mk("resi_norm", {"X": PX, "w": W},
        lambda p: f"resi({p['X']}, {p['w']}) / (ts_mean({p['X']}, {p['w']}) + 1e-9)"),
    _mk("flow_shock", {"w": W},
        lambda p: (f"ts_sum(abs(ts_delta(close, 1)) * volume, {p['w']}) / "
                   f"(ts_sum(amount, {p['w']}) + 1e-9)")),
    _mk("price_vol_ratio", {"X": PX, "w": W},   # v1.1: 原 ts_sharpe 深度超限
        lambda p: (f"ts_mean({p['X']}, {p['w']}) / "
                   f"(ts_std({p['X']}, {p['w']}) + 1e-9)")),
    _mk("ts_sum_ret", {"X": PX, "w": W},
        lambda p: f"ts_sum({p['X']} / delay({p['X']}, 1) - 1, {p['w']})"),
    # v1.1 扩臂 (首跑前协议修订, 全部走校验器白名单算子)
    _mk("hl_range_ratio", {"w": W},
        lambda p: (f"(ts_max(high, {p['w']}) - ts_min(low, {p['w']})) / "
                   f"(ts_mean(close, {p['w']}) + 1e-9)")),
    _mk("corr_change", {"X": PX, "V": VOL, "wp": W_PAIR},
        lambda p: (f"corr(rank({p['X']}), rank({p['V']}), {p['wp'][0]}) - "
                   f"corr(rank({p['X']}), rank({p['V']}), {p['wp'][1]})")),
    _mk("low_pos", {"w": W},
        lambda p: (f"(close - ts_min(low, {p['w']})) / "
                   f"(ts_max(high, {p['w']}) - ts_min(low, {p['w']}) + 1e-9)")),
    _mk("abs_ret_sum", {"w": W},
        lambda p: f"ts_sum(abs(close / delay(close, 1) - 1), {p['w']})"),
    _mk("vol_concentration", {"w": W},
        lambda p: (f"ts_max(volume, {p['w']}) / "
                   f"(ts_sum(volume, {p['w']}) + 1e-9)")),
    _mk("wma_gap", {"w": W},
        lambda p: f"wma(close, {p['w']}) / (close + 1e-9) - 1"),
]

ARM_INDEX = {a["name"]: i for i, a in enumerate(ARMS)}
N_ARMS = len(ARMS)


def sample_params(arm: dict, rng: random.Random) -> dict:
    return {k: rng.choice(list(v)) for k, v in arm["space"].items()}


def build(arm_name: str, params: dict) -> str:
    return ARMS[ARM_INDEX[arm_name]]["build"](params)
