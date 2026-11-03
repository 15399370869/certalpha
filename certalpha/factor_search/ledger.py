# -*- coding: utf-8 -*-
"""双账本 (裁定 §八): candidate_ledger.jsonl (每个尝试的完整事实) +
decision_trace.jsonl (每批 AI 为什么选)。

``candidate_ledger`` 必须包含静态失败、重复、前视失败、经济失败和晋级候选；
任何只导出幸存者的视图都不得作为预算、多重检验或成功率的分母。
"""
import json
import os
import time
import uuid
from pathlib import Path


class Ledger:
    def __init__(self, campaign_dir: Path):
        self.dir = Path(campaign_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        # A campaign is a single-writer journal.  A stale lock is deliberately
        # fail-closed: deleting it is an explicit recovery decision, rather
        # than silently interleaving candidate ids and decision traces.
        self.lock_p = self.dir / ".ledger.lock"
        self._lock_token = uuid.uuid4().hex
        try:
            fd = os.open(str(self.lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise RuntimeError(
                f"ledger already locked: {self.lock_p}; refuse concurrent writer. "
                "If the prior run crashed, inspect and explicitly remove the stale lock."
            ) from e
        with os.fdopen(fd, "w", encoding="utf-8") as lock:
            lock.write(json.dumps({"pid": os.getpid(), "token": self._lock_token,
                                   "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
            lock.flush()
            os.fsync(lock.fileno())
        self.cand_p = self.dir / "candidate_ledger.jsonl"
        self.dec_p = self.dir / "decision_trace.jsonl"
        self._cand = self.cand_p.open("a", encoding="utf-8")
        self._dec = self.dec_p.open("a", encoding="utf-8")
        self.done_hashes: set[str] = set()
        self.records: list[dict] = []
        if self.cand_p.is_file():
            for line in self.cand_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                self.records.append(rec)
                if rec.get("canonical_hash"):
                    self.done_hashes.add(rec["canonical_hash"])

    def add_candidate(self, rec: dict) -> None:
        rec.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S+08:00"))
        self._cand.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._cand.flush()
        os.fsync(self._cand.fileno())
        if rec.get("canonical_hash"):
            self.done_hashes.add(rec["canonical_hash"])
        self.records.append(rec)

    def add_decision(self, rec: dict) -> None:
        rec.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S+08:00"))
        self._dec.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._dec.flush()
        os.fsync(self._dec.fileno())

    def close(self) -> None:
        if not self._cand.closed:
            self._cand.close()
        if not self._dec.closed:
            self._dec.close()
        # Never remove a lock that no longer belongs to this process.
        try:
            meta = json.loads(self.lock_p.read_text(encoding="utf-8"))
            if meta.get("token") == self._lock_token:
                self.lock_p.unlink()
        except FileNotFoundError:
            pass

    def export_metrics(self) -> "pd.DataFrame":  # noqa: F821
        """经济上可评价的候选视图；禁止把它当作完整搜索分母。"""
        import pandas as pd
        rows = [r for r in self.records if r.get("status") in
                ("mine_passed", "mine_rejected")]
        return pd.DataFrame(rows)

    def export_all_attempts(self) -> "pd.DataFrame":  # noqa: F821
        """完整尝试账本，供预算、FDR、失败率和搜索治理报告使用。"""
        import pandas as pd
        return pd.DataFrame(self.records)
