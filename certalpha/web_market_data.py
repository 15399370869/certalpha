"""Bounded live A-share snapshots for the web research assistant."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import requests

SHANGHAI = ZoneInfo("Asia/Shanghai")


def api_key():
    for key in ("HITHINK_FINANCE_API_KEY", "FUYAO_TOKEN"):
        if os.environ.get(key):
            return os.environ[key].strip()
    path = Path(os.environ.get("APPDATA", "")) / "hithink-finance/credentials.env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == "HITHINK_FINANCE_API_KEY":
                return value.strip().strip("\"'")
    raise ValueError("同花顺网页取数尚未配置用户级凭据")


def validate_snapshot(envelope, codes, day, *, now=None):
    clock = now or datetime.now(timezone.utc)
    if envelope.get("code") != 0 or not isinstance(envelope.get("data"), dict):
        raise ValueError("同花顺业务请求未成功，错误码=" + str(envelope.get("code")))
    data = envelope["data"]
    stamp = data.get("timestamp")
    if not isinstance(stamp, (int, float)):
        raise ValueError("快照没有供应商就绪时间")
    ready = datetime.fromtimestamp(stamp / 1000, timezone.utc)
    if ready.astimezone(SHANGHAI).date().isoformat() != day:
        raise ValueError("供应商快照日期与请求交易日不一致")
    age = (clock - ready).total_seconds()
    if age < -60 or age > 900:
        raise ValueError("快照就绪时间超过 15 分钟或位于未来")
    items = data.get("item")
    if not isinstance(items, list) or len(items) != len(codes):
        raise ValueError("快照证券数与请求不一致")
    if [r.get("thscode") for r in items] != codes or len(set(codes)) != len(codes):
        raise ValueError("快照证券身份或顺序不一致")
    checks = []
    for row in items:
        def number(name):
            try:
                value = Decimal(str(row[name]))
            except (KeyError, InvalidOperation) as error:
                raise ValueError("快照价格字段缺失") from error
            if not value.is_finite():
                raise ValueError("快照价格为非有限值")
            return value
        last, prev, high, low, opening = [number(k) for k in
            ("last_price", "prev_price", "high_price", "low_price", "open_price")]
        if min(last, prev, high, low, opening) <= 0 or not low <= min(last, opening) <= max(last, opening) <= high:
            raise ValueError("快照价格无效或高低价关系不一致，须核对停牌/未开盘状态")
        change = last - prev
        pct = (last / prev - 1) * 100
        if abs(change - number("price_change")) > Decimal(".011"):
            raise ValueError("涨跌额与最新价、前收不一致")
        if abs(pct - number("price_change_ratio_pct")) > Decimal(".00001"):
            raise ValueError("涨跌幅百分比单位或数值不一致")
        checks.append({"thscode": row["thscode"], "computed_change": float(change),
                       "computed_change_pct": float(pct), "status": "PASS"})
    return {"status": "PASS", "requested_date": day, "provider_ready_at": ready.isoformat(),
            "timestamp_scope": "供应商整批就绪时间；未提供逐证券成交时间",
            "provider_age_seconds": age, "items": items, "checks": checks,
            "independent_cross_source_verified": False, "price_adjustment": "raw",
            "units": {"price": "CNY", "turnover": "CNY", "volume": "shares",
                      "price_change_ratio_pct": "percent"},
            "request_id": envelope.get("request_id")}


def snapshot(codes, day, *, output_dir):
    codes = codes.split(",") if isinstance(codes, str) else codes
    if (not isinstance(codes, list) or not 1 <= len(codes) <= 10
            or any(not isinstance(c, str) or not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", c) for c in codes)):
        raise ValueError("请提供 1 至 10 个已确认的带交易所后缀 A 股代码")
    now = datetime.now(timezone.utc)
    if day != now.astimezone(SHANGHAI).date().isoformat():
        raise ValueError("即时快照仅校验今天；历史某一时点需当时已留存的原始快照")
    key = api_key()
    try:
        response = requests.get("https://fuyao.aicubes.cn/api/a-share/prices/snapshot",
                                params={"thscodes": ",".join(codes)},
                                headers={"X-api-key": key}, timeout=25)
        response.raise_for_status()
        envelope = response.json()
    except (requests.RequestException, ValueError):
        raise ValueError("同花顺远端请求失败；尚未取得可核验快照") from None
    received = datetime.now(timezone.utc)
    result = validate_snapshot(envelope, codes, day, now=received)
    directory = Path(output_dir) / "market_snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = directory / (received.strftime("%Y%m%dT%H%M%S%fZ") + "_" + digest[:12] + ".json")
    path.write_bytes(raw)
    result.update(requested_at=now.isoformat(), received_at=received.isoformat(),
                  source="Hithink Finance REST; same vendor as Hithink MCP",
                  raw_sha256=digest, evidence_file=str(path))
    return result
