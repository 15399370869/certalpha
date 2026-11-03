"""实时落盘器 — 因子回测结果逐条即时写本地 (追加+flush+fsync).

职责: 在 run_agent_loop 闭环中, 每个 API 数据就绪事件 / 每个因子回测
完成的瞬间, 把结果同步写到 workdir 下的两个文件, 供外部进程
(webapp/streamlit/live_report.py --watch) 随时增量读取:

    live_results.jsonl  append-only 事件流 (data_ready / factor_result / finish)
    live_status.json    原子写(tmp+os.replace)的进度快照 (总尝试/入池/淘汰计数...)

铁律: 本模块只做"搬运", 不修改 record 任何数值; 写盘失败静默降级,
绝不阻塞/改变回测主链 (与 trial_ledger 同等容错纪律)。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class LiveFeed:
    """逐因子实时流式落盘。orch.live_feed 挂载后由 run_agent_loop 驱动。"""

    def __init__(self, workdir: str, n_rounds_expected: int = 0):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.results_path = self.workdir / "live_results.jsonl"
        self.status_path = self.workdir / "live_status.json"
        self.n_rounds_expected = int(n_rounds_expected)
        self._counts = {"total": 0, "passed": 0, "rejected": 0,
                        "needs_revision": 0, "propose_failed": 0, "skipped_done": 0}
        self._t0 = time.time()

    # ------------------------------------------------------------------
    def _append_event(self, event: dict):
        """追加一条事件并立即刷盘; 失败静默(不阻塞主链)。"""
        try:
            event.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(self.results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception:  # noqa: BLE001
            pass

    def _write_status(self, **extra):
        """原子写进度快照 (tmp + os.replace)。"""
        try:
            snap = {
                "status": extra.pop("status", "running"),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S",
                                            time.localtime(self._t0)),
                "elapsed_s": round(time.time() - self._t0, 1),
                "n_rounds_expected": self.n_rounds_expected,
                "counts": dict(self._counts),
                "pid": os.getpid(),
            }
            snap.update(extra)
            tmp = str(self.status_path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.status_path)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _classify(record: dict) -> str:
        return str(record.get("status", "unknown"))

    # ------------------------------------------------------------------
    def data_ready(self, payload: dict):
        """API/数据源就绪事件 (面板形状/数据源/QC 统计)。"""
        self._append_event({"event": "data_ready", "payload": payload})
        self._write_status(data_ready=payload)

    def round_start(self, seq: int):
        self._write_status(current_round=int(seq))

    def emit(self, record: dict):
        """单个因子回测完成 → 结果即时落盘 + 进度快照更新。"""
        status = self._classify(record)
        if status in self._counts:
            self._counts[status] += 1
        self._counts["total"] += 1
        self._append_event({
            "event": "factor_result",
            "seq": self._counts["total"],
            "factor_id": record.get("factor_id")
                         or (record.get("proposed") or {}).get("factor_id", "?"),
            "status": status,
            "elapsed_s": record.get("stages", {}).get("elapsed_s"),
            "record": record,
        })
        self._write_status(last_factor_id=record.get("factor_id", "?"),
                           last_status=status)

    def finish(self, summary: dict | None = None):
        self._append_event({"event": "finish", "summary": summary or {}})
        self._write_status(status="finished", summary=summary or {})

    # ------------------------------------------------------------------
    def load_results(self) -> list[dict]:
        """只读: 增量读取已落盘的事件流 (外部监控端也可直接读文件)。"""
        rows = []
        if self.results_path.exists():
            with open(self.results_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows
