# -*- coding: utf-8 -*-
"""市场数据物理路径旁路门禁。模型产物/证书 parquet 不在禁止范围。"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re

PROTECTED_MARKERS = (
    "data_csmar", "panel_train", "panel_test", "exp_data", "akshare_cache",
    "TRD_Dalyr", "IDX_Samples", "FS_Com", "STK_MKT_DALYR",
)
DATA_ADAPTERS = {
    "certalpha/pit_data.py", "certalpha/csmar_loader.py", "certalpha/panel_loader.py",
    "certalpha/pit_cache.py", "certalpha/industry_pit.py", "certalpha/fund_loader.py",
    "certalpha/value_loader.py", "scripts/ingest_csmar.py",
}
# 这两份脚本属于旧赛题冻结证据链，其源码 SHA 已写入历史证据索引；原地改写会
# 让已发布证据失真。它们只能消费已封存 retired_source 面板，不得作为新 PIT 研究入口。
# 新网站与新增研究必须走 pit_data.get_panel；下一证据 era 重放时再迁移并换 run-id。
FROZEN_HISTORICAL_READERS = set()


@dataclass(frozen=True)
class Bypass:
    path: str
    line: int
    expression: str
    reason: str


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ""


def scan_market_data_bypasses(root: str | Path,
                              files: list[str | Path] | None = None) -> list[Bypass]:
    """静态扫描业务文件直接读取受保护市场数据 parquet 的行为。"""
    root = Path(root).resolve()
    paths = ([Path(p) for p in files] if files is not None else
             list((root / "certalpha").rglob("*.py")) +
             list((root / "scripts").glob("*.py")))
    marker_re = re.compile("|".join(map(re.escape, PROTECTED_MARKERS)), re.I)
    out = []
    for path in paths:
        path = path if path.is_absolute() else root / path
        try:
            rel = path.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        if rel in DATA_ADAPTERS or rel in FROZEN_HISTORICAL_READERS or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or _call_name(node) != "read_parquet":
                continue
            start = max(0, node.lineno - 4)
            end = min(len(lines), getattr(node, "end_lineno", node.lineno) + 2)
            context = "\n".join(lines[start:end])
            if marker_re.search(context):
                expr = ast.get_source_segment(text, node) or "read_parquet(...)"
                out.append(Bypass(rel, node.lineno, expr[:240],
                                  "市场数据物理路径只能由 PIT 数据适配器读取"))
    return out


def assert_no_market_data_bypasses(root: str | Path,
                                   files: list[str | Path] | None = None) -> None:
    hits = scan_market_data_bypasses(root, files)
    if hits:
        detail = "\n".join(f"- {x.path}:{x.line} {x.expression}" for x in hits)
        raise RuntimeError("发现绕开 get_panel 的市场数据读取:\n" + detail)

