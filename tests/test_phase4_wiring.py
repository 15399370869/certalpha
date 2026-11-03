# -*- coding: utf-8 -*-
"""阶段4 接线回归: §7.2 确认路径平台复刻股票池参数 + §8.3 A/C 同选臂序。

夹具为合成面板/合成搜索器 —— 不读真实数据, 不产生任何检验结论。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import platform_style_metrics
from certalpha.factor_search.v2_arms import STRAT_A, STRAT_C, make_searcher

ROOT = Path(__file__).resolve().parents[1]


# ── 合成面板: 30 码 × 60 日, 排除码暴涨信号+暴跌收益 ──────────
def _mk_panel():
    dates = pd.bdate_range("2025-01-01", periods=60)
    codes = [f"c{i:02d}" for i in range(30)]
    # 排除码(前14个): open 每日腰斩 → r_oo = -0.5; 保留码: 每日 +1%
    open_ = pd.DataFrame(100.0, index=dates, columns=codes)
    for i, c in enumerate(codes):
        t = np.arange(len(dates))
        if i < 14:
            open_[c] = 100.0 * (0.5 ** t)
        else:
            open_[c] = 100.0 * (1.01 ** t)
    close = open_.shift(1).fillna(100.0)          # close 仅作存在性/无泄漏
    amount = pd.DataFrame(1e7, index=dates, columns=codes)
    panel = pd.concat({"open": open_, "close": close, "amount": amount}, axis=1)
    panel.columns = pd.MultiIndex.from_product(
        [["open", "close", "amount"], codes])
    # 因子信号: 前 14 码最高 (若不掩码, Top-3 必全落在暴跌码)
    factor = pd.DataFrame(
        np.tile(np.arange(30, 0, -1, dtype=float), (len(dates), 1)),
        index=dates, columns=codes)
    mask = pd.DataFrame(True, index=dates, columns=codes)
    mask[codes[:14]] = False                       # 池掩码剔除 14 暴跌码
    return panel, factor, mask


def test_platform_metrics_universe_mask_changes_pool():
    """§7.2 行为级: 掩码必须改变选股池 → 掩码后收益显著优于未掩码。

    未掩码时 Top-3 全落暴跌码(日 -50%); 掩码后只从保留码(+1%)选 ——
    两结果差证明参数真实生效(而非被忽略)。
    """
    panel, factor, mask = _mk_panel()
    unmasked = platform_style_metrics(factor, panel, top_n=3, impact_k=0.0)
    masked = platform_style_metrics(factor, panel, top_n=3, impact_k=0.0,
                                    universe_mask=mask)
    assert "error" not in unmasked and "error" not in masked, (unmasked, masked)
    assert masked["n_periods"] >= 20 and unmasked["n_periods"] >= 20
    assert unmasked["total_ret"] < -0.5            # 暴跌码组合腰斩以上
    assert masked["total_ret"] > unmasked["total_ret"] + 0.5
    assert masked["total_ret"] > -0.1              # 保留码组合大体保住净值


def test_platform_metrics_mask_na_semantics():
    """掩码外票因子置 NaN: 不进 nlargest 候选 (docstring L617-619 语义)。"""
    panel, factor, mask = _mk_panel()
    all_false = pd.DataFrame(False, index=factor.index, columns=factor.columns)
    out = platform_style_metrics(factor, panel, top_n=3, universe_mask=all_false)
    # 池内 0 票 → ok.sum()=0 < top_n+10 → 逐期跳过 → 样本不足(如实报错, 不伪造)
    assert out.get("error") == "样本不足"


def test_confirm_path_source_passes_universe_mask():
    """接线合同: 确认路径(orchestrator.process)平台复刻必须传 universe_mask。

    钉死 2026-10-15 §7.2 修复 —— 此处若回退(删参), 测试即红。
    """
    src = (ROOT / "certalpha" / "orchestrator.py").read_text(encoding="utf-8")
    m = re.search(r"_psm = platform_style_metrics\((.*?)\)\s*\n", src, re.S)
    assert m, "未找到 platform_style_metrics 调用点"
    call = m.group(1)
    assert "universe_mask" in call, (
        "确认路径平台复刻未传 universe_mask —— §7.2 缺口回归!")
    # 预筛路径同参 (scripts/_ws_run_factor.py) 双保险
    src2 = (ROOT / "scripts" / "_ws_run_factor.py").read_text(encoding="utf-8")
    m2 = re.search(r"_psm = platform_style_metrics\((.*?)\)\s*\n", src2, re.S)
    assert m2 and "universe_mask" in m2.group(1)


def test_A_and_C_share_arm_order():
    """§8.3: A 与 C 使用协议要求的相同选臂顺序 (同 seed 逐步同臂)。

    C 的**参数**由 TPE 决定 (可与 A 不同), 但臂序必须逐位一致 ——
    否则 A/C 比较混入臂分布差异, 对照不公平。
    """
    kw = dict(seed=101, budget=480, cold=40, batch_size=40,
              n_batches=12, top_arms=4)
    a = make_searcher(STRAT_A, **kw)
    c = make_searcher(STRAT_C, **kw)
    for t in range(kw["budget"]):
        arm_a, _, _ = a.next(t)
        arm_c, _, _ = c.next(t)
        assert arm_a == arm_c, f"step {t}: A臂{arm_a} != C臂{arm_c} —— 选臂序失配"
        # 不 observe: 臂序不应依赖反馈 (C 是 TPE-only 选参, 不反馈改臂)


def test_A_arm_order_independent_of_feedback():
    """A 无反馈 (stratified cycle): observe 与否臂序不变。"""
    kw = dict(seed=7, budget=200, cold=40, batch_size=40,
              n_batches=5, top_arms=4)
    a1 = make_searcher(STRAT_A, **kw)
    a2 = make_searcher(STRAT_A, **kw)
    seq1 = [a1.next(t)[0] for t in range(kw["budget"])]     # 零反馈
    seq2 = []
    for t in range(kw["budget"]):                           # 逐轮喂满反馈
        arm = a2.next(t)[0]
        seq2.append(arm)
        a2.observe(t, arm, {}, {"status": "mine_passed", "reward": 1.0})
    assert seq1 == seq2                                     # 反馈不得改臂序


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

