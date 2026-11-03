"""因子池 — 幸存因子的注册表 + 去重硬闸(评审修正#3的截面相关约束).

规则(formulaic-alpha-mining 第5步):
  新因子与池内任一因子 |RankIC序列相关| > 0.6 → 直接弃, 不进池。
  族哈希相同(表达式归一化) → 视为重复。
池内因子全部携带完整 FactorSpec JSON 证书 —— "证书不齐不放行"。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from .prescreen import daily_rank_ic
from .spec import FactorSpec

CORR_HARD_LIMIT = 0.6


@dataclass
class PoolAdmission:
    admitted: bool
    reason: str = ""
    max_abs_corr: float = 0.0
    corr_with: str = ""


@dataclass
class FactorPool:
    max_size: int = 50
    entries: list[dict] = field(default_factory=list)   # {spec_json, ic_series}

    # ------------------------------------------------------------------
    @staticmethod
    def _family_hash(expression: str, params: dict) -> str:
        """表达式 AST 归一化 + 参数排序 → 族哈希(近重复检测的第一层)。

        F10: 用 ast.unparse 归一化(消除空白/括号差异, 识别代数等价但写法不同的
        表达式), 退化到空白归一化(ast 失败时)。仍以 |corr|>0.6 硬闸兜底。
        """
        import ast as _ast
        import hashlib
        import re as _re
        try:
            norm = _ast.unparse(_ast.parse(expression, mode="eval"))
        except Exception:  # noqa: BLE001
            norm = expression
        norm = _re.sub(r"\s+", "", norm).lower()
        sorted_params = "&".join(f"{k}={params[k]}" for k in sorted(params))
        return hashlib.sha1((norm + "|" + sorted_params).encode()).hexdigest()[:12]

    # ------------------------------------------------------------------
    def try_admit(
        self,
        spec: FactorSpec,
        ic_series: pd.Series,
        factor_panel: pd.DataFrame | None = None,
        registry_path: str | None = None,
    ) -> PoolAdmission:
        """尝试入池。任何一层失败都返回不可入池+结构化原因。"""
        if len(self.entries) >= self.max_size:
            return PoolAdmission(False, "pool_full")

        # 合同校验必须全绿 + verdict=passed 才有资格入池
        problems = spec.validate()
        if problems:
            return PoolAdmission(False, "spec_invalid: " + "; ".join(problems))
        if spec.verdict != "passed":
            return PoolAdmission(False, f"verdict={spec.verdict} (须先过审查关)")

        # 确证门禁(2026-10-17 裁定 07 双轨): 晋升入池 = 晋升确证证据,
        # 无有效冻结合同 + 入口留痕 → fail-closed 拒绝(探索结果留在运行工件,
        # 不进正式池). 现场指纹不符同样阻断(原因机器可读 confirm_gate:*).
        from . import dual_track as _dt
        ok, why = _dt.promotion_gate(
            hyp_id=getattr(spec, "hyp_id", None),
            contract_sha256=getattr(spec, "contract_sha256", None),
            registry_path=registry_path,
            live_fingerprints_=_dt.live_fingerprints(),
        )
        if not ok:
            return PoolAdmission(False, why)

        fh = self._family_hash(spec.expression, spec.params)
        for e in self.entries:
            other = FactorSpec.from_json(e["spec_json"])
            if self._family_hash(other.expression, other.params) == fh:
                return PoolAdmission(False, "family_duplicate",
                                     corr_with=other.factor_id)

        # 截面相关硬闸: 与池内因子 RankIC 序列相关 > 0.6 → 弃
        for e in self.entries:
            raw = e["ic_series"]
            other_ic = pd.Series(raw)
            # 键可能已被 JSON 化为 str(时间戳); 统一解析回 DatetimeIndex 保证对齐
            if len(other_ic.index) and isinstance(other_ic.index[0], str):
                parsed = pd.to_datetime(other_ic.index, errors="coerce")
                if parsed.notna().all():
                    other_ic.index = parsed
                else:
                    continue
            joined = pd.concat([ic_series, other_ic], axis=1, join="inner").dropna()
            if len(joined) < 30:
                continue
            c = float(joined.corr().iloc[0, 1])
            if abs(c) > CORR_HARD_LIMIT:
                other = FactorSpec.from_json(e["spec_json"])
                return PoolAdmission(False, "corr_duplicate",
                                     max_abs_corr=round(abs(c), 4),
                                     corr_with=other.factor_id)

        self.entries.append({
            "spec_json": spec.to_json(),
            "ic_series": {str(k): float(v) for k, v in ic_series.dropna().items()},
        })
        return PoolAdmission(True, "admitted", corr_with=fh)

    # ------------------------------------------------------------------
    def to_ledger(self, path: str) -> int:
        with open(path, "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps({
                    "spec_json": e["spec_json"],
                    "ic_series": e["ic_series"],
                }, ensure_ascii=False) + "\n")
        return len(self.entries)

    @classmethod
    def from_ledger(cls, path: str) -> "FactorPool":
        pool = cls()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    pool.entries.append(json.loads(line))
        return pool

    def ids(self) -> list[str]:
        return [FactorSpec.from_json(e["spec_json"]).factor_id for e in self.entries]
