#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 protocol v1.2 scenario_enumeration 程序化派生场景清单 (E3).

单一来源 = docs/execution_protocol_v1.2.json 的 scenario_enumeration 节;
清单禁手写。纯函数确定性: 无时间戳/无随机, 重建字节幂等 (--check 供测试/CI)。

面板 (用户裁定 2026-09-28):
  primary_capacity_matrix     64 = 4资金×4参与×4滑点 @固定Top10%
  width_sensitivity_matrix    16 = 4宽度×4滑点 @固定1000万/5% (含与主矩阵重叠4格)
  top1_concentration_stress    4 = absolute_top_n=1 单票×4滑点 @固定1000万/5%
  逻辑报告格 84; 唯一执行格 80 (64+16−4+4); 三折 240 fold-scenario 单元。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "docs" / "execution_protocol_v1.2.json"
OUT = REPO / "docs" / "execution_scenario_manifest_v1.json"
SCHEMA = "execution-scenario-manifest-v1"


class BuildError(RuntimeError):
    """派生失败 (fail-loud, 不产出半成品清单)."""


def _token(token_map: dict[str, Any], value: Any, what: str) -> str:
    """协议 id_rule token 表 → 值查 token (float 键容错: '0.10'↔0.1)."""
    hits = [tok for k, tok in token_map.items() if float(k) == float(value)]
    if len(hits) != 1:
        raise BuildError(f"{what} token 解析失败 value={value!r} hits={hits}")
    return hits[0]


def _new_cell(sid: str, *, width_mode: str, capital_cny: int,
              participation_rate: float, slippage_bps: int,
              width_value: float | None = None,
              top_n: int | None = None) -> dict[str, Any]:
    """格点只带身份维度; eligible 旗标在全面板建成后由 membership 统一派生."""
    cell: dict[str, Any] = {
        "scenario_id": sid,
        "panel_membership": [],
        "width_mode": width_mode,
        "capital_cny": capital_cny,
        "participation_rate": participation_rate,
        "slippage_bps": slippage_bps,
    }
    if width_mode == "percentile":
        if width_value is None:
            raise BuildError(f"{sid}: percentile 格缺 width_value")
        cell["width_value"] = width_value
    elif width_mode == "absolute_top_n":
        if top_n is None:
            raise BuildError(f"{sid}: absolute_top_n 格缺 top_n")
        cell["top_n"] = top_n
    else:
        raise BuildError(f"{sid}: 未知 width_mode {width_mode!r}")
    return cell


def build_manifest(protocol: dict[str, Any]) -> dict[str, Any]:
    """协议 scenario_enumeration → 清单 dict (确定性; 内置计数/重叠断言)."""
    try:
        e = protocol["scenario_enumeration"]
        idr = e["id_rule"]
        primary = e["primary_capacity_matrix"]
        widthp = e["width_sensitivity_matrix"]
        top1p = e["top1_concentration_stress"]
        dedup = e["deduplication"]
    except KeyError as exc:
        raise BuildError(f"协议缺 scenario_enumeration 节: {exc}") from exc

    w_tok, c_tok = idr["width_tokens"], idr["capital_tokens"]
    p_tok, s_tok = idr["participation_tokens"], idr["slippage_tokens"]

    cells: dict[str, dict[str, Any]] = {}
    panels: dict[str, dict[str, Any]] = {}

    def _join(sid: str, cell: dict[str, Any], panel: str) -> None:
        """同 id 格点两面板共用 (dedup: 禁分别重算)."""
        old = cells.get(sid)
        if old is None:
            cell["panel_membership"].append(panel)
            cells[sid] = cell
            return
        # 重叠格: 除 membership 外逐字段全等, 否则 fail-loud
        diffs = {k: (old.get(k), v) for k, v in cell.items()
                 if k != "panel_membership" and old.get(k) != v}
        if diffs:
            raise BuildError(f"重叠格 {sid} 字段冲突 (dedup 违例): {diffs}")
        if panel not in old["panel_membership"]:
            old["panel_membership"].append(panel)

    # --- 主矩阵 64 (迭代序=协议列表序, 确定性) ---
    pw = primary["width"]["value"]
    main_ids: list[str] = []
    for cap in primary["capital_cny"]:
        for part in primary["participation_rate"]:
            for slip in primary["slippage_bps_per_side"]:
                sid = (f"{_token(w_tok, pw, 'width')}_"
                       f"{_token(c_tok, cap, 'capital')}_"
                       f"{_token(p_tok, part, 'participation')}_"
                       f"{_token(s_tok, slip, 'slippage')}")
                _join(sid, _new_cell(
                    sid, width_mode="percentile", width_value=float(pw),
                    capital_cny=int(cap), participation_rate=float(part),
                    slippage_bps=int(slip)),
                    "primary_capacity_matrix")
                main_ids.append(sid)
    panels["primary_capacity_matrix"] = {
        "purpose": primary["purpose"],
        "cell_ids": main_ids,
        "logical_cells": primary["logical_cells"],
    }

    # --- 宽度敏感性 16 (重叠4格 join 同 id) ---
    w_ids: list[str] = []
    for wv in widthp["width"]["values"]:
        for slip in widthp["slippage_bps_per_side"]:
            sid = (f"{_token(w_tok, wv, 'width')}_"
                   f"{_token(c_tok, widthp['capital_cny'], 'capital')}_"
                   f"{_token(p_tok, widthp['participation_rate'], 'participation')}_"
                   f"{_token(s_tok, slip, 'slippage')}")
            _join(sid, _new_cell(
                sid, width_mode="percentile", width_value=float(wv),
                capital_cny=int(widthp["capital_cny"]),
                participation_rate=float(widthp["participation_rate"]),
                slippage_bps=int(slip)),
                "width_sensitivity_matrix")
            w_ids.append(sid)
    panels["width_sensitivity_matrix"] = {
        "purpose": widthp["purpose"],
        "cell_ids": w_ids,
        "logical_cells": widthp["logical_cells"],
    }

    # --- Top1 股票压力 4 (absolute_top_n=1; ≠ 0.01 百分位) ---
    t_ids: list[str] = []
    tn = top1p["width"]["value"]
    for slip in top1p["slippage_bps_per_side"]:
        sid = (f"top1_{_token(c_tok, top1p['capital_cny'], 'capital')}_"
               f"{_token(p_tok, top1p['participation_rate'], 'participation')}_"
               f"{_token(s_tok, slip, 'slippage')}")
        _join(sid, _new_cell(
            sid, width_mode="absolute_top_n", top_n=int(tn),
            capital_cny=int(top1p["capital_cny"]),
            participation_rate=float(top1p["participation_rate"]),
            slippage_bps=int(slip)),
            "top1_concentration_stress")
        t_ids.append(sid)
    panels["top1_concentration_stress"] = {
        "purpose": top1p["purpose"],
        "cell_ids": t_ids,
        "logical_cells": top1p["logical_cells"],
    }

    # --- eligible 旗标 = membership 派生 (重叠格天然继承主矩阵资格) ---
    for c in cells.values():
        is_primary = "primary_capacity_matrix" in c["panel_membership"]
        c["eligible_as_primary"] = is_primary
        c["eligible_for_selection"] = is_primary  # 选格资格只随主矩阵; Top1/宽度仅披露

    # --- 计数/重叠核对 (派生 vs 协议冻结值) ---
    logical = sum(len(p["cell_ids"]) for p in panels.values())
    overlap_ids = [sid for sid, c in cells.items()
                   if len(c["panel_membership"]) > 1]
    if logical != dedup["logical_report_cells"]:
        raise BuildError(f"逻辑格 {logical} != 协议 {dedup['logical_report_cells']}")
    if len(cells) != dedup["unique_execution_cells"]:
        raise BuildError(f"唯一格 {len(cells)} != 协议 {dedup['unique_execution_cells']}")
    expect_overlap = widthp["overlap_with_primary"]
    if len(overlap_ids) != expect_overlap:
        raise BuildError(f"重叠格 {len(overlap_ids)} != 协议 {expect_overlap}")
    if any(sid not in main_ids for sid in overlap_ids):
        raise BuildError(f"重叠格必须同时在主矩阵: {overlap_ids}")
    fold_units = len(cells) * 3
    if fold_units != dedup["fold_scenario_units"]:
        raise BuildError(f"fold-scenario {fold_units} != 协议 {dedup['fold_scenario_units']}")

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_from": {
            "path": f"docs/{PROTOCOL.name}",
            "protocol_id": protocol.get("protocol_id"),
            "sha256": None,  # build_from_file() 以协议文件原始字节回填
        },
        "id_rule": idr,
        "fixed_economics": e["fixed_economics"],
        "slippage_zero_note": e["slippage_zero_note"],
        "consistency_gates": e["consistency_gates"],
        "deduplication": {
            **dedup,
            "computed_logical_report_cells": logical,
            "computed_unique_execution_cells": len(cells),
            "computed_overlap_cells": len(overlap_ids),
            "computed_fold_scenario_units": fold_units,
        },
        "panels": panels,
        "overlap": {
            "rule": e["consistency_gates"]["overlap_byte_identical"],
            "cell_ids": overlap_ids,
        },
        "cells": cells,
    }
    return manifest


def build_from_file(protocol_path: Path = PROTOCOL) -> tuple[dict, bytes]:
    """读协议文件字节 → (清单, 协议原始字节) — sha 按文件字节, 不按重序列化."""
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    manifest = build_manifest(protocol)
    manifest["generated_from"]["sha256"] = hashlib.sha256(raw).hexdigest()
    return manifest, raw


def render(manifest: dict) -> bytes:
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成/校验 execution scenario manifest")
    ap.add_argument("--check", action="store_true",
                    help="只校验现档 == 现场重派生 (字节等), 不写盘")
    args = ap.parse_args(argv)
    manifest, _ = build_from_file()
    blob = render(manifest)
    if args.check:
        if not OUT.exists():
            print(f"CHECK-FAIL: {OUT} 不存在")
            return 1
        cur = OUT.read_bytes()
        if cur == blob:
            print(f"CHECK-PASS: {OUT.name} 字节幂等 ({len(blob)} bytes)")
            return 0
        print("CHECK-FAIL: 现档 != 现场重派生")
        return 1
    OUT.write_bytes(blob)
    print(f"WROTE {OUT.name}: {len(blob)} bytes, "
          f"unique={manifest['deduplication']['computed_unique_execution_cells']} "
          f"overlap={manifest['deduplication']['computed_overlap_cells']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
