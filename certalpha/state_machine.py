"""因子级状态机 — 显式转移表 + 全程历史留痕（"全链路可复现"的证据链）.

线性主径:
    REGISTERED → LOOKAHEAD_PASSED → SCREENED → FULLCHECKED → IN_POOL
任一阶段可跳到对应失败终态(failed_*); 失败终态与 IN_POOL 均为终态。
非法跳跃(如 REGISTERED 直达 IN_POOL)会抛 InvalidTransition——
这保证任何入池因子必然留下四道闸门的完整通过记录。
"""
from __future__ import annotations

from enum import Enum
from typing import Optional


class FactorState(str, Enum):
    REGISTERED = "registered"
    LOOKAHEAD_PASSED = "lookahead_passed"
    SCREENED = "screened"
    FULLCHECKED = "fullchecked"
    IN_POOL = "in_pool"
    FAILED_COMPILE = "failed_compile"
    FAILED_LOOKAHEAD = "failed_lookahead"
    FAILED_PRESCREEN = "failed_prescreen"
    FAILED_FULLCHECK = "failed_fullcheck"
    FAILED_HOLDOUT = "failed_holdout"     # P0-3: 一次性封存终审未过(fullcheck 之后)
    FAILED_POOL = "failed_pool"


TERMINAL_OK = {FactorState.IN_POOL}
TERMINAL_FAIL = {s for s in FactorState if s.value.startswith("failed_")}
SKIPPED = "skipped_done"          # 幂等跳过标记(非枚举成员: 表示无新工作)

LEGAL_TRANSITIONS: dict[FactorState, set[FactorState]] = {
    FactorState.REGISTERED: {
        FactorState.LOOKAHEAD_PASSED,
        FactorState.FAILED_COMPILE,
        FactorState.FAILED_LOOKAHEAD,
    },
    FactorState.LOOKAHEAD_PASSED: {
        FactorState.SCREENED,
        FactorState.FAILED_PRESCREEN,
    },
    FactorState.SCREENED: {
        FactorState.FULLCHECKED,
        FactorState.FAILED_FULLCHECK,
    },
    FactorState.FULLCHECKED: {
        FactorState.IN_POOL,
        FactorState.FAILED_POOL,
        FactorState.FAILED_HOLDOUT,
    },
}


class InvalidTransition(RuntimeError):
    pass


def status_of(state: Optional["FactorState"]) -> str:
    """粗粒度状态字符串(兼容旧版 process 返回值契约)。"""
    if state is None:
        return "unknown"
    if state == FactorState.IN_POOL:
        return "passed"
    if state in TERMINAL_FAIL:
        return "rejected"
    return "in_progress"


class StateTracker:
    """单因子状态轨迹: 当前态 + 带时间戳的历史(写进台账证书)。"""

    def __init__(
        self,
        factor_id: str,
        initial: FactorState = FactorState.REGISTERED,
        history: Optional[list[dict]] = None,
    ):
        self.factor_id = factor_id
        self.current = initial
        self.history: list[dict] = history or []

    # ------------------------------------------------------------------
    def advance(self, new: FactorState, note: str = "") -> None:
        legal = LEGAL_TRANSITIONS.get(self.current, set())
        if new not in legal:
            raise InvalidTransition(
                f"{self.factor_id}: 非法状态转移 {self.current.value} → {new.value} "
                f"(合法目标: {sorted(s.value for s in legal)})")
        import time
        self.history.append({
            "from": self.current.value,
            "to": new.value,
            "note": note[:200],
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.current = new

    # ------------------------------------------------------------------
    def history_payload(self) -> list[dict]:
        return list(self.history)

    @classmethod
    def from_resume(cls, factor_id: str, last_state_value: str,
                    history: Optional[list[dict]] = None) -> "StateTracker":
        """断点续跑恢复: 从台账最近记录重建轨迹。"""
        try:
            st = FactorState(last_state_value)
        except ValueError:
            st = FactorState.REGISTERED
        return cls(factor_id, initial=st,
                   history=list(history or []))
