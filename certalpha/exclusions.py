"""回测排除规则：按证券、日期区间或两者组合排除数据。

支持写法::

    "002015"                          # 该证券全部日期
    "002015@2015-06-26"               # 该证券单日
    "002015@2015-06-26:2015-06-30"    # 该证券区间
    "2015-06-26:2015-06-30"           # 全部证券的区间
    {"code": "002015", "start": "2015-06-26", "end": "2015-06-30"}

排除只影响研究口径（成分资格、可交易状态与公司行动事件），不修改原始数据。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

import pandas as pd

_CODE_RE = re.compile(r"^(\d{1,6})(?:\.[A-Za-z]+)?$")


@dataclass(frozen=True)
class Exclusion:
    code: str | None
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    raw: str

    def matches(self, code, date) -> bool:
        if self.code is not None:
            if code is None:
                return False
            text = str(code).strip().split(".", 1)[0]
            if not text.isdigit():
                return False
            if text.zfill(6) != self.code:
                return False
        if self.start is None and self.end is None:
            return True
        try:
            ts = pd.Timestamp(date)
        except (TypeError, ValueError):
            return False
        if pd.isna(ts):
            return False
        if self.start is not None and ts < self.start:
            return False
        if self.end is not None and ts > self.end:
            return False
        return True

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "start": self.start.date().isoformat() if self.start is not None else None,
            "end": self.end.date().isoformat() if self.end is not None else None,
        }


def _parse_date(value, field: str) -> pd.Timestamp | None:
    if value in (None, ""):
        return None
    try:
        ts = pd.Timestamp(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"exclude 的 {field} 不是有效日期: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"exclude 的 {field} 不是有效日期: {value!r}")
    return ts.normalize()


def _parse_code(value) -> str | None:
    if value in (None, ""):
        return None
    text = str(value).strip()
    match = _CODE_RE.match(text)
    if not match:
        raise ValueError(f"exclude 的证券代码无效: {value!r}（应为 1-6 位数字）")
    return match.group(1).zfill(6)


def _parse_range(text: str) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    text = text.strip()
    if not text:
        return None, None
    if ".." in text:
        left, right = text.split("..", 1)
    elif ":" in text:
        left, right = text.split(":", 1)
    else:
        left = right = text
    start, end = _parse_date(left, "start"), _parse_date(right, "end")
    if start is not None and end is not None and end < start:
        raise ValueError(f"exclude 区间结束早于开始: {text!r}")
    return start, end


def _parse_one(item) -> Exclusion:
    if isinstance(item, dict):
        code = _parse_code(item.get("code") or item.get("symbol") or item.get("instrument"))
        date = item.get("date")
        start = _parse_date(item.get("start") or item.get("from"), "start")
        end = _parse_date(item.get("end") or item.get("to"), "end")
        if date not in (None, ""):
            start = end = _parse_date(date, "date")
        if code is None and start is None and end is None:
            raise ValueError("exclude 条目为空；至少给出证券代码或日期")
        raw = json.dumps(item, ensure_ascii=False, sort_keys=True)
        return Exclusion(code, start, end, raw)

    if not isinstance(item, str):
        raise ValueError(f"exclude 条目须为字符串或对象: {item!r}")
    text = item.strip()
    if not text:
        raise ValueError("exclude 条目不能为空")

    if "@" in text:
        left, right = text.split("@", 1)
        code = _parse_code(left)
        start, end = _parse_range(right)
    else:
        match = _CODE_RE.match(text)
        if match:
            code = match.group(1).zfill(6)
            start = end = None
        else:
            code = None
            start, end = _parse_range(text)

    if code is None and start is None and end is None:
        raise ValueError(f"exclude 条目没有可排除的证券或日期: {item!r}")
    return Exclusion(code, start, end, text)


def parse_exclusions(value) -> list[Exclusion]:
    """把字符串、对象或列表规范化为 Exclusion 列表。"""
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith(("[", "{")):
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"exclude JSON 无法解析: {exc}") from exc
        else:
            value = [text]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("exclude 须为字符串、对象或列表")

    out: list[Exclusion] = []
    seen = set()
    for item in value:
        exclusion = _parse_one(item)
        key = (exclusion.code, exclusion.start, exclusion.end)
        if key in seen:
            continue
        seen.add(key)
        out.append(exclusion)
    return out


def filter_events(frame: pd.DataFrame, exclusions: list[Exclusion], *,
                  code_col: str | None = None, date_col: str | None = None) -> pd.DataFrame:
    """剔除命中排除规则的公司行动事件行。"""
    if frame is None or frame.empty or not exclusions:
        return frame
    code_col = code_col or ("code" if "code" in frame.columns else "Stkcd")
    date_col = date_col or ("ex_date" if "ex_date" in frame.columns else "Exdistdt")
    if code_col not in frame.columns or date_col not in frame.columns:
        return frame
    keep = []
    for code, date in frame[[code_col, date_col]].itertuples(index=False, name=None):
        keep.append(not any(ex.matches(code, date) for ex in exclusions))
    return frame.loc[keep].copy()


def mask_panel(panel, exclusions: list[Exclusion]) -> int:
    """把命中排除规则的 (日期, 证券) 标为非成分、不可交易；返回屏蔽单元格数。"""
    if not exclusions or panel is None:
        return 0
    data = getattr(panel, "data", None)
    if data is None:
        return 0
    masked = 0
    for field in ("universe_member", "is_tradable"):
        if field not in data.columns.get_level_values(0):
            continue
        frame = data[field].copy()
        index = pd.DatetimeIndex(pd.to_datetime(frame.index))
        for exclusion in exclusions:
            columns = [c for c in frame.columns
                       if exclusion.code is None
                       or str(c).strip().split(".", 1)[0].zfill(6) == exclusion.code]
            if not columns:
                continue
            date_mask = pd.Series(True, index=frame.index)
            if exclusion.start is not None:
                date_mask &= index >= exclusion.start
            if exclusion.end is not None:
                date_mask &= index <= exclusion.end
            if not date_mask.any():
                continue
            frame.loc[date_mask.to_numpy(), columns] = False
            masked += int(date_mask.sum()) * len(columns)
        data[field] = frame
    return masked
