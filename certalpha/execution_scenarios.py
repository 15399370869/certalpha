# -*- coding: utf-8 -*-
"""E3 场景清单装载/校验 + 格点 → ExecutionPolicy 映射.

单一来源链 (禁手写清单):
  protocol v1.2 scenario_enumeration
    → scripts/build_execution_scenario_manifest.py (派生, 字节幂等)
    → docs/execution_scenario_manifest_v1.json
    → load_scenario_manifest (本模块, fail-closed 全闸)
    → policy_for_cell (格点 → ExecutionPolicy; policy_id == scenario_id)

闸 (全部 ExecutionInputError fail-closed):
  结构/缺键/JSON 坏               E002_MISSING_FIELD
  类型/单位/id 重派生失败         E004_UNIT
  域成员外 (资金/参与/滑点/宽度)   E008_UNKNOWN_STATE
  协议 sha/protocol_id 钉失配     E022_HASH_MISMATCH
  面板覆盖/计数/重叠一致性违例    E018_IDENTITY
  格点 id 不存在                  E016_MISSING_KEY

纪律: Top1 (absolute_top_n=1) ≠ Top1% (percentile 0.01) — 两种 width_mode
互斥字段, 装载时逐格断言 (协议 v1.2 consistency_gates.top1_vs_top1pct)。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from .execution_schema import (DEFAULT_POLICY_VALUES, ExecutionInputError,
                               ExecutionPolicy, ErrorCode)

SCHEMA = "execution-scenario-manifest-v1"
PANEL_PRIMARY = "primary_capacity_matrix"
PANEL_WIDTH = "width_sensitivity_matrix"
PANEL_TOP1 = "top1_concentration_stress"
PANELS = (PANEL_PRIMARY, PANEL_WIDTH, PANEL_TOP1)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_json(path: Path, what: str) -> tuple[Any, bytes]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                  f"{what} 不可读: {path} ({exc})") from exc
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError as exc:
        raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                  f"{what} JSON 坏: {path} ({exc})") from exc


def _need(obj: Mapping[str, Any], keys: tuple[str, ...], what: str) -> None:
    missing = sorted(k for k in keys if k not in obj)
    if missing:
        raise ExecutionInputError(ErrorCode.E002_MISSING_FIELD,
                                  f"{what} 缺键 {missing}")


def _rev_token(token_map: Mapping[str, Any], value: Any, what: str) -> str:
    hits = [tok for k, tok in token_map.items() if float(k) == float(value)]
    if len(hits) != 1:
        raise ExecutionInputError(
            ErrorCode.E004_UNIT, f"{what} token 解析失败 value={value!r} hits={hits}")
    return hits[0]


def _derive_id(cell: Mapping[str, Any], idr: Mapping[str, Any]) -> str:
    """格点身份维度 → canonical scenario_id (与清单所载比对, E004)."""
    parts = [
        ("top1" if cell["width_mode"] == "absolute_top_n"
         else _rev_token(idr["width_tokens"], cell["width_value"], "width")),
        _rev_token(idr["capital_tokens"], cell["capital_cny"], "capital"),
        _rev_token(idr["participation_tokens"], cell["participation_rate"],
                   "participation"),
        _rev_token(idr["slippage_tokens"], cell["slippage_bps"], "slippage"),
    ]
    return "_".join(parts)


def _check(cond: bool, code: ErrorCode, msg: str) -> None:
    if not cond:
        raise ExecutionInputError(code, msg)


def load_scenario_manifest(path: str | Path) -> dict[str, Any]:
    """装载 + 全闸校验 (协议钉/计数/面板覆盖/域成员/id 重派生/Top1 语义)."""
    p = Path(path)
    obj, _ = _load_json(p, "scenario manifest")
    _check(isinstance(obj, dict), ErrorCode.E004_UNIT,
           f"scenario manifest 须为对象, 得 {type(obj).__name__}")
    _check(obj.get("schema") == SCHEMA, ErrorCode.E004_UNIT,
           f"schema 须 {SCHEMA}, 得 {obj.get('schema')!r}")
    _need(obj, ("generated_from", "id_rule", "fixed_economics", "consistency_gates",
                "deduplication", "panels", "overlap", "cells"), "scenario manifest")

    # --- 协议钉: 文件字节 sha + protocol_id ---
    gf = obj["generated_from"]
    _need(gf, ("path", "protocol_id", "sha256"), "generated_from")
    proto_path = p.parent / Path(gf["path"]).name   # 清单与协议同居 docs/
    _check(proto_path.exists(), ErrorCode.E002_MISSING_FIELD,
           f"协议文件不存在: {proto_path}")
    proto, proto_raw = _load_json(proto_path, "protocol v1.2")
    _check(_sha256(proto_raw) == gf["sha256"], ErrorCode.E022_HASH_MISMATCH,
           f"协议 sha 钉失配: 钉 {gf['sha256'][:16]}… 现场 {_sha256(proto_raw)[:16]}…")
    _check(proto.get("protocol_id") == gf["protocol_id"], ErrorCode.E022_HASH_MISMATCH,
           f"protocol_id 失配: 清单 {gf['protocol_id']!r} 协议 {proto.get('protocol_id')!r}")
    _need(proto, ("scenario_enumeration",), "protocol")
    e = proto["scenario_enumeration"]
    _need(e, ("primary_capacity_matrix", "width_sensitivity_matrix",
              "top1_concentration_stress", "deduplication", "id_rule",
              "fixed_economics", "consistency_gates"), "scenario_enumeration")
    idr = obj["id_rule"]
    _check(idr == e["id_rule"], ErrorCode.E018_IDENTITY, "id_rule != 协议")
    _check(obj["fixed_economics"] == e["fixed_economics"], ErrorCode.E018_IDENTITY,
           "fixed_economics != 协议")
    _check(obj["consistency_gates"] == e["consistency_gates"],
           ErrorCode.E018_IDENTITY, "consistency_gates != 协议")
    dedup = e["deduplication"]
    cells: Mapping[str, Any] = obj["cells"]
    _check(isinstance(cells, dict) and cells, ErrorCode.E002_MISSING_FIELD,
           "cells 须非空对象")

    # --- 面板覆盖: 三面板 id 并集 == cells 键集, 尺寸 == 协议 logical_cells ---
    _need(obj["panels"], PANELS, "panels")
    seen: list[str] = []
    for name in PANELS:
        panel = obj["panels"][name]
        _need(panel, ("cell_ids", "logical_cells"), f"panels.{name}")
        ids = panel["cell_ids"]
        _check(len(ids) == len(set(ids)), ErrorCode.E001_DUP_KEY,
               f"面板 {name} id 重复")
        _check(len(ids) == panel["logical_cells"] == e[name]["logical_cells"],
               ErrorCode.E018_IDENTITY,
               f"面板 {name} 尺寸 {len(ids)} != 声明 {panel['logical_cells']}")
        seen.extend(ids)
    _check(set(seen) == set(cells), ErrorCode.E018_IDENTITY,
           f"面板并集 != cells 键集 (差: {set(seen) ^ set(cells)})")
    _check(len(seen) == dedup["logical_report_cells"], ErrorCode.E018_IDENTITY,
           f"逻辑格 {len(seen)} != 协议 {dedup['logical_report_cells']}")
    _check(len(cells) == dedup["unique_execution_cells"], ErrorCode.E018_IDENTITY,
           f"唯一格 {len(cells)} != 协议 {dedup['unique_execution_cells']}")

    # --- 重叠: 恰为多面板 membership 的格, 且 == overlap.cell_ids ---
    _need(obj["overlap"], ("cell_ids", "rule"), "overlap")
    multi = sorted(sid for sid, c in cells.items()
                   if len(c.get("panel_membership", ())) > 1)
    _check(multi == sorted(obj["overlap"]["cell_ids"]), ErrorCode.E018_IDENTITY,
           f"重叠格集合失配: 计算 {multi} vs 声明 {sorted(obj['overlap']['cell_ids'])}")
    _check(len(multi) == e["width_sensitivity_matrix"]["overlap_with_primary"],
           ErrorCode.E018_IDENTITY, f"重叠数 {len(multi)} != 协议")

    # --- 协议域集合 ---
    prim, widp, top1p = (e["primary_capacity_matrix"], e["width_sensitivity_matrix"],
                         e["top1_concentration_stress"])
    _check(prim["slippage_bps_per_side"] == widp["slippage_bps_per_side"]
           == top1p["slippage_bps_per_side"], ErrorCode.E004_UNIT,
           "三面板滑点档不一致 (协议内不一致)")
    slips = set(prim["slippage_bps_per_side"])
    caps_p, parts_p = set(prim["capital_cny"]), set(prim["participation_rate"])
    widths = set(widp["width"]["values"])
    prim_w = float(prim["width"]["value"])

    # --- 逐格: 字段/类型/域/id 重派生/Top1 语义/旗标 ---
    for sid, c in cells.items():
        _need(c, ("scenario_id", "panel_membership", "width_mode", "capital_cny",
                  "participation_rate", "slippage_bps",
                  "eligible_as_primary", "eligible_for_selection"), f"cell {sid}")
        _check(c["scenario_id"] == sid, ErrorCode.E004_UNIT,
               f"cell 键 != scenario_id ({sid})")
        mem = c["panel_membership"]
        _check(mem and all(m in PANELS for m in mem), ErrorCode.E008_UNKNOWN_STATE,
               f"{sid} membership 非法: {mem}")
        _check(len(set(mem)) == len(mem), ErrorCode.E001_DUP_KEY,
               f"{sid} membership 重复")
        _check(c["capital_cny"] in caps_p, ErrorCode.E008_UNKNOWN_STATE,
               f"{sid} capital 出枚举: {c['capital_cny']}")
        _check(c["participation_rate"] in parts_p, ErrorCode.E008_UNKNOWN_STATE,
               f"{sid} participation 出枚举: {c['participation_rate']}")
        _check(c["slippage_bps"] in slips, ErrorCode.E008_UNKNOWN_STATE,
               f"{sid} slippage 出枚举: {c['slippage_bps']}")
        mode = c["width_mode"]
        _check(mode in ("percentile", "absolute_top_n"), ErrorCode.E008_UNKNOWN_STATE,
               f"{sid} width_mode 出枚举: {mode!r}")
        if mode == "percentile":
            _check("top_n" not in c, ErrorCode.E004_UNIT,
                   f"{sid} percentile 格禁带 top_n (Top1≠Top1%)")
            wv = c.get("width_value")
            _check(isinstance(wv, (int, float)) and not isinstance(wv, bool),
                   ErrorCode.E004_UNIT, f"{sid} width_value 非数: {wv!r}")
            if PANEL_PRIMARY in mem:
                _check(float(wv) == prim_w, ErrorCode.E008_UNKNOWN_STATE,
                       f"{sid} 主矩阵宽度须 {prim_w}, 得 {wv}")
            if PANEL_WIDTH in mem:
                _check(float(wv) in widths, ErrorCode.E008_UNKNOWN_STATE,
                       f"{sid} 宽度面板宽度出网格: {wv}")
        else:
            _check("width_value" not in c, ErrorCode.E004_UNIT,
                   f"{sid} absolute_top_n 格禁带 width_value (禁 0.01 实现单票)")
            _check(c.get("top_n") == top1p["width"]["value"] == 1,
                   ErrorCode.E008_UNKNOWN_STATE,
                   f"{sid} top_n 须 1 (协议冻结), 得 {c.get('top_n')!r}")
            _check(mem == [PANEL_TOP1], ErrorCode.E018_IDENTITY,
                   f"Top1 格 membership 须 [{PANEL_TOP1!r}], 得 {mem}")
        # 旗标语义: 主矩阵成员才有资格; Top1/宽度仅披露
        is_primary = PANEL_PRIMARY in mem
        _check(c["eligible_as_primary"] == is_primary, ErrorCode.E018_IDENTITY,
               f"{sid} eligible_as_primary 与 membership 不符")
        if mode == "absolute_top_n":
            _check(not c["eligible_as_primary"]
                   and not c["eligible_for_selection"], ErrorCode.E018_IDENTITY,
                   f"{sid} Top1 格须双 false (eligible 诊断-only)")
        # id 重派生
        expect = _derive_id(c, idr)
        _check(expect == sid, ErrorCode.E004_UNIT,
               f"id 重派生失败: 现场 {expect} != 清单 {sid}")

    # --- fixed_economics ↔ DEFAULT_POLICY_VALUES 单源交叉核对 ---
    fx = obj["fixed_economics"]
    d = DEFAULT_POLICY_VALUES
    _check(float(fx["impact_k"]) == d["impact_k"], ErrorCode.E018_IDENTITY,
           "fixed_economics.impact_k != DEFAULT_POLICY_VALUES")
    _check(float(fx["impact_cap_bps"]) == d["impact_cap_bps"],
           ErrorCode.E018_IDENTITY, "fixed_economics.impact_cap_bps != DEFAULT")
    _check(float(fx["commission_rate_bps"]) == d["commission_rate_bps"],
           ErrorCode.E018_IDENTITY, "fixed_economics.commission != DEFAULT")
    _check(int(fx["minimum_commission_cny"]) * 100 == d["minimum_commission_cents"],
           ErrorCode.E018_IDENTITY, "fixed_economics 最低佣金 != DEFAULT (分)")

    obj["_protocol_path"] = str(proto_path)      # 供绑定/诊断, 不入序列化比较
    obj["_manifest_path"] = str(p)
    return obj


def iter_cells(manifest: Mapping[str, Any], panel: str | None = None) -> Iterator[str]:
    """确定性格点序 (面板内=清单顺序; 全量=cells 插入序=协议迭代序)."""
    if panel is None:
        yield from manifest["cells"]
        return
    if panel not in PANELS:
        raise ExecutionInputError(ErrorCode.E008_UNKNOWN_STATE,
                                  f"未知面板: {panel!r}")
    yield from manifest["panels"][panel]["cell_ids"]


def policy_for_cell(manifest: Mapping[str, Any], scenario_id: str) -> ExecutionPolicy:
    """格点 → ExecutionPolicy (policy_id == scenario_id; 固定经济学取自 DEFAULT
    单源, 已在装载期与协议 fixed_economics 交叉核对)."""
    cells = manifest["cells"]
    if scenario_id not in cells:
        raise ExecutionInputError(ErrorCode.E016_MISSING_KEY,
                                  f"格点不存在: {scenario_id!r}")
    c = cells[scenario_id]
    rec = dict(DEFAULT_POLICY_VALUES)
    rec["policy_id"] = scenario_id
    rec["capital_cents"] = int(c["capital_cny"]) * 100
    rec["participation_rate"] = float(c["participation_rate"])
    rec["slippage_bps"] = float(c["slippage_bps"])
    if c["width_mode"] == "absolute_top_n":
        rec["top_n"] = int(c["top_n"])            # 单票模式: k=min(top_n, N)
        # top_percentile 在 top_n 模式不生效 (保留默认 0.10, 供非 top_n 路径单源)
    else:
        rec["top_percentile"] = float(c["width_value"])
    return ExecutionPolicy.from_record(rec)


__all__ = ["SCHEMA", "PANELS", "PANEL_PRIMARY", "PANEL_WIDTH", "PANEL_TOP1",
           "load_scenario_manifest", "iter_cells", "policy_for_cell"]
