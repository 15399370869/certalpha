# -*- coding: utf-8 -*-
"""收盘后自动推进所有观察中的模拟账户。

设计：
- 只推进 WAITING_DATA / OBSERVING 状态的账户；PAUSED 与代码漂移账户跳过；
- 每个交易日只跑一次（默认 15:40 之后，周末不跑），服务晚启动会补跑当天；
- 推进被数据门拒绝时不重试、不掩盖，把原因写入状态文件，页面直接展示；
- 与 PaperTrading.advance 的审计一致：拒绝会额外落一条 ADVANCE_REJECTED。

状态文件：certalpha_runs/paper_trading/auto_advance.json
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "certalpha_runs" / "paper_trading" / "auto_advance.json"
ADVANCEABLE = ("WAITING_DATA", "OBSERVING")


def _now() -> datetime:
    return datetime.now().astimezone()


def state() -> dict:
    if not STATE_PATH.is_file():
        return {"enabled": None, "at": "15:40", "last_run_date": None,
                "last_run_at": None, "results": []}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"enabled": None, "at": "15:40", "last_run_date": None,
            "last_run_at": None, "results": []}


def _write(data: dict) -> dict:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE_PATH)
    return data


def mark_disabled(reason: str) -> dict:
    data = state()
    data.update({"enabled": False, "disabled_reason": reason})
    return _write(data)


class PaperAdvanceScheduler(threading.Thread):
    def __init__(self, at: str = "15:40", interval: int = 60):
        super().__init__(daemon=True, name="paper-auto-advance")
        self.at = at
        self.interval = max(10, int(interval))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        _write({**state(), "enabled": True, "at": at, "disabled_reason": None})

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 — 调度线程不能死
                data = state()
                data["last_error"] = f"{type(exc).__name__}: {exc}"
                _write(data)
            self._stop.wait(self.interval)

    def _due(self, now_dt: datetime) -> bool:
        if now_dt.weekday() >= 5:
            return False
        hh, mm = (int(x) for x in self.at.split(":"))
        if (now_dt.hour, now_dt.minute) < (hh, mm):
            return False
        return state().get("last_run_date") != now_dt.date().isoformat()

    def tick(self) -> dict:
        if not self._due(_now()):
            return state()
        return self.run_once()

    def run_once(self, store=None, advance=None) -> dict:
        """推进所有可推进账户；store/advance 可注入以便测试。"""
        from .paper_trading import PaperTrading, api_request

        if not self._lock.acquire(blocking=False):
            return state()  # 上一轮还在跑
        try:
            store = store or PaperTrading()
            advance = advance or (lambda ident: api_request("advance", ident))
            now_dt = _now()
            results = []
            for account in store.listing():
                ident = account["id"]
                if account.get("status") not in ADVANCEABLE:
                    status = account.get("status")
                    reason = ({"BLOCKED_CODE_DRIFT": "代码版本已变，账户冻结；需新建策略版本再观察",
                               "PAUSED": "账户已暂停"}.get(status) or f"状态 {status} 不推进")
                    results.append({"id": ident, "name": account.get("name"),
                                    "outcome": "SKIPPED", "status": status, "reason": reason})
                    continue
                try:
                    out = advance(ident)
                    advanced = int((out or {}).get("advanced") or 0)
                    results.append({
                        "id": ident, "name": account.get("name"),
                        "outcome": "ADVANCED" if advanced else "NO_NEW_DATA",
                        "advanced": advanced,
                    })
                except Exception as exc:  # noqa: BLE001 — 单个账户失败不影响其他账户
                    results.append({
                        "id": ident, "name": account.get("name"),
                        "outcome": "REJECTED", "reason": f"{type(exc).__name__}: {exc}"[:400],
                    })
            data = state()
            data.update({
                "enabled": True, "at": self.at,
                "last_run_at": now_dt.isoformat(),
                "last_run_date": now_dt.date().isoformat(),
                "results": results,
                "last_error": None,
            })
            return _write(data)
        finally:
            self._lock.release()
