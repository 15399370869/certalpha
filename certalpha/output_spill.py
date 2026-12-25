# -*- coding: utf-8 -*-
"""超大工具结果落盘（移植自 deepseek-harness 的 spill-policy 语义）。

模型只看到首尾两段和一条提示；完整原文按 UTF-8 保存到仓库内
`certalpha_runs/spill/`，可用 `read_project_source` 回读或续读。
写盘失败时保留原结果，绝不因为落盘问题丢内容。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_INLINE_CHARS = 12_000
HEAD_CHARS = 6_000
TAIL_CHARS = 5_000


def _spill_dir(root: Path) -> Path:
    return root / "certalpha_runs" / "spill" / datetime.now().strftime("%Y%m%d")


def _safe_action(action: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", action or "tool")[:40] or "tool"


def spill_if_large(text: str, action: str, *, root: Path | None = None,
                   max_inline: int = MAX_INLINE_CHARS) -> str:
    """Replace an oversized tool result with head + notice + tail.

    The full body stays on disk under the repository, so the model can read it
    back with `read_project_source`; the returned text never silently drops
    content without naming a recovery path.
    """
    if not isinstance(text, str) or len(text) <= max_inline:
        return text
    base = Path(root) if root is not None else REPO_ROOT
    digest = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:12]
    target = _spill_dir(base) / f"{_safe_action(action)}-{digest}.txt"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(text, encoding="utf-8")
        rel = target.relative_to(base).as_posix()
    except (OSError, ValueError):
        return text
    omitted = len(text) - HEAD_CHARS - TAIL_CHARS
    notice = (f"\n\n[...中间省略约 {max(omitted, 0):,} 字符；完整结果已保存：{rel}"
              f"（{len(text.encode('utf-8')):,} 字节）。"
              f"续读用 read_project_source(path=\"{rel}\", start_line=N, max_lines=200)，"
              "或在其中检索关键词。]\n\n")
    return text[:HEAD_CHARS] + notice + text[-TAIL_CHARS:]
