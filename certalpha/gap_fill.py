"""行情短缺口 PCHIP 填补（保形分段三次 Hermite）。

只填补每只股票、每个字段内部连续 1–max_gap 个交易日的缺口；缺口两侧
都必须有有效观测。缺口过长、位于序列两端或插值结果非正时保留缺失。
填补值逐格记录在 ``pchip_fill_mask``，原始数据不改写。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

DEFAULT_FIELDS = ("open", "high", "low", "close", "volume", "amount")
_PRICE_FIELDS = {"open", "high", "low", "close"}


def _fill_column(values: pd.Series, max_gap: int,
                 blocked: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    n = len(arr)
    valid = np.isfinite(arr)
    filled = arr.copy()
    mask = np.zeros(n, dtype=bool)
    runs: list[int] = []
    if valid.sum() < 2:
        return filled, mask, runs

    pos = 0
    while pos < n:
        if valid[pos]:
            pos += 1
            continue
        start = pos
        while pos < n and not valid[pos]:
            pos += 1
        end = pos - 1
        length = end - start + 1
        if length > max_gap:
            continue
        if blocked is not None and blocked[start:end + 1].any():
            continue
        before = np.flatnonzero(valid[:start])
        after = np.flatnonzero(valid[end + 1:]) + end + 1
        if not len(before) or not len(after):
            continue
        xs = np.concatenate([before[-2:], after[:2]])
        ys = arr[xs]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        if len(xs) < 2 or not np.isfinite(ys).all():
            continue
        try:
            estimate = PchipInterpolator(xs, ys)(np.arange(start, end + 1))
        except (ValueError, FloatingPointError):
            continue
        if not np.isfinite(estimate).all():
            continue
        if (estimate <= 0).any():
            continue
        filled[start:end + 1] = estimate
        mask[start:end + 1] = True
        runs.append(length)
    return filled, mask, runs


def _enforce_ohlc(panel: pd.DataFrame, mask: pd.DataFrame,
                  codes: list[str]) -> int:
    adjusted = 0
    for code in codes:
        touched = None
        for field in _PRICE_FIELDS:
            if (field, code) not in mask.columns:
                touched = None
                break
            col = mask[(field, code)].to_numpy(dtype=bool)
            touched = col if touched is None else (touched | col)
        if touched is None or not touched.any():
            continue
        try:
            o = panel[("open", code)].to_numpy(dtype=float)
            h = panel[("high", code)].to_numpy(dtype=float)
            l = panel[("low", code)].to_numpy(dtype=float)
            c = panel[("close", code)].to_numpy(dtype=float)
        except KeyError:
            continue
        floor = np.maximum.reduce([o, c])
        ceiling = np.minimum.reduce([o, c])
        new_h = h.copy()
        new_l = l.copy()
        bad_h = touched & np.isfinite(h) & np.isfinite(floor) & (h < floor)
        bad_l = touched & np.isfinite(l) & np.isfinite(ceiling) & (l > ceiling)
        new_h[bad_h] = floor[bad_h]
        new_l[bad_l] = ceiling[bad_l]
        if bad_h.any():
            panel.loc[bad_h, ("high", code)] = new_h[bad_h]
            adjusted += int(bad_h.sum())
        if bad_l.any():
            panel.loc[bad_l, ("low", code)] = new_l[bad_l]
            adjusted += int(bad_l.sum())
    return adjusted


def fill_panel_gaps(panel: pd.DataFrame, *, fields=DEFAULT_FIELDS,
                    max_gap: int = 3, block_mask=None,
                    suspend_mask=None) -> tuple[pd.DataFrame, dict]:
    """对 MultiIndex(field, code) 面板做短缺口 PCHIP 填补。

    返回 ``(filled_panel, report)``；``filled_panel.attrs["pchip_fill_mask"]``
    保存与面板同轴的逐格布尔掩码。
    """
    if panel is None or not isinstance(panel, pd.DataFrame):
        raise TypeError("panel 必须是 MultiIndex(field, code) 的 DataFrame")
    if not 1 <= int(max_gap) <= 3:
        raise ValueError("max_gap 仅支持 1–3 个连续交易日")
    max_gap = int(max_gap)
    fields = tuple(fields or ())
    if not fields:
        return panel, {"method": "pchip", "max_gap": max_gap, "filled_cells": 0,
                       "fields": [], "by_field": {}, "stocks": 0,
                       "gap_length_counts": {}, "longest_gap": 0,
                       "examples": [], "unfilled_cells": 0,
                       "remaining_missing": {}, "ohlc_adjusted_cells": 0,
                       "suspended_cells": 0, "cells": [],
                       "cells_truncated": False}

    panel = panel.copy()
    mask = pd.DataFrame(False, index=panel.index, columns=panel.columns)
    by_field: dict[str, int] = {}
    gap_counts: dict[str, int] = {}
    examples: list[dict] = []
    detail: list[dict] = []
    detail_limit = 20000
    detail_truncated = False
    filled_codes: set[str] = set()
    longest = 0

    for field in fields:
        if field not in panel.columns.get_level_values(0):
            continue
        frame = panel[field].copy()
        field_mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
        for code in frame.columns:
            blocked = None
            if isinstance(block_mask, pd.DataFrame) and code in block_mask.columns:
                blocked = block_mask[code].fillna(False).to_numpy(dtype=bool)
            values, column_mask, runs = _fill_column(frame[code], max_gap, blocked)
            if not runs:
                continue
            frame[code] = values
            field_mask[code] = column_mask
            filled_codes.add(str(code))
            count = int(column_mask.sum())
            by_field[field] = by_field.get(field, 0) + count
            for run in runs:
                key = str(run)
                gap_counts[key] = gap_counts.get(key, 0) + 1
                longest = max(longest, run)
            if len(examples) < 12:
                positions = np.flatnonzero(column_mask)
                for pos in positions[:2]:
                    examples.append({
                        "field": field, "code": str(code),
                        "date": str(pd.Timestamp(frame.index[pos]).date()),
                        "value": round(float(values[pos]), 6),
                    })
            for pos in np.flatnonzero(column_mask):
                if len(detail) >= detail_limit:
                    detail_truncated = True
                    break
                detail.append({
                    "field": field, "code": str(code),
                    "date": str(pd.Timestamp(frame.index[pos]).date()),
                    "value": round(float(values[pos]), 6),
                })
        panel[field] = frame
        for code in frame.columns:
            mask[(field, code)] = field_mask[code].to_numpy(dtype=bool)

    ohlc_adjusted = _enforce_ohlc(panel, mask, sorted(filled_codes)) if filled_codes else 0
    suspended_cells = 0
    if isinstance(suspend_mask, pd.DataFrame):
        for field in fields:
            if field not in panel.columns.get_level_values(0):
                continue
            blocked = suspend_mask.reindex(
                index=panel.index, columns=panel[field].columns
            ).fillna(False).astype(bool)
            suspended_cells += int((mask[field] & blocked).to_numpy().sum())
            for item in detail:
                if item["field"] != field:
                    continue
                date = pd.Timestamp(item["date"])
                if item["code"] in blocked.columns and date in blocked.index:
                    item["suspended"] = bool(blocked.at[date, item["code"]])
    filled_cells = int(mask.to_numpy(dtype=bool).sum())
    remaining = {}
    unfilled = 0
    for field in fields:
        if field not in panel.columns.get_level_values(0):
            continue
        missing = int(panel[field].isna().to_numpy().sum())
        remaining[field] = missing
        unfilled += missing

    report = {
        "method": "pchip",
        "max_gap": max_gap,
        "fields": [f for f in fields if f in panel.columns.get_level_values(0)],
        "filled_cells": filled_cells,
        "stocks": len(filled_codes),
        "by_field": by_field,
        "gap_length_counts": dict(sorted(gap_counts.items())),
        "longest_gap": longest,
        "examples": examples,
        "unfilled_cells": unfilled,
        "remaining_missing": remaining,
        "ohlc_adjusted_cells": ohlc_adjusted,
        "suspended_cells": suspended_cells,
        "cells": detail,
        "cells_truncated": detail_truncated,
        "rule": "仅填补两侧均有有效观测的连续 1–3 日缺口；端点和更长缺口保持缺失",
    }
    panel.attrs["pchip_fill"] = report
    panel.attrs["pchip_fill_mask"] = mask
    return panel, report
