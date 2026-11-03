# -*- coding: utf-8 -*-
"""P0 回归测试(2026-10-16 独立复验后修复): 字段身份保持 + DSR 频率一致口径。

A. P0-1 CSMAR 面板字段错位: 旧 load_price_bundle 在贴标签前
   .sort_index(axis=1) 把块序排成字母序, 再按 fields 顺序按位置重贴标签
   → close 位实际装 amount。本测试用互不相同的构造数值走**真实装载路径**
   (monkeypatch _load_table), 断言宽表每个字段块与 bundle 独立源表逐格一致,
   且关键格等于构造输入。旧实现下本测试判红。
B. P0-2 DSR 年化/日度频率混用: 旧实现把年化 SR 代入含 sqrt(n_daily-1) 与
   日度高阶矩的公式 → prob 虚高(复验反例: 旧 1.0000 vs 日频一致 0.6245,
   跨过 0.95 阈值)。本测试以**独立参考实现**(statistics.NormalDist, 不复用
   生产代码的 _norm_cdf/_norm_ppf)对拍日频一致口径, 并断言:
   ①与参考一致; ②prob<0.95 且 !=1.0(旧实现该断言失败); ③展示口径仍为年化。
C. n_trials=1: 旧实现 norm_ppf(0) 抛 ValueError; 现按 fail-closed 返回
   prob=0.0, 不给通过证据。
"""
import json
import math
import sys
import unittest
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from certalpha import csmar_loader as wl            # noqa: E402
from certalpha.fullcheck import deflated_sharpe    # noqa: E402

FIELDS = ["close", "open", "high", "low", "volume", "amount"]


def _synthetic_trd() -> pd.DataFrame:
    """构造字段值互不相同的 TRD_Dalyr 替身:
    Dretwd=0 → close≡PreClosePrice(链恒等), open=Opnprc(因 PreClose 恒定),
    volume=100, amount=1000 —— 任一字段错位都会被断言抓住。"""
    rows = []
    for code, p0 in [("000001", 10.0), ("000002", 50.0)]:
        for d in ("2020-01-02", "2020-01-03"):
            rows.append({
                "Stkcd": code, "Trddt": d,
                "PreClosePrice": p0,
                "Opnprc": p0 - 1.0, "Hiprc": p0 + 1.0, "Loprc": p0 - 2.0,
                "Clsprc": p0, "Dretwd": 0.0,
                "Dnshrtrd": 100.0, "Dnvaltrd": 1000.0,
                "LimitStatus": "0", "Trdsta": "1",
            })
    return pd.DataFrame(rows)


def _daily_series(seed: int = 20261016, n: int = 252,
                  mean: float = 0.001, sd: float = 0.02) -> np.ndarray:
    """精确均值/方差锚定的日频序列(与独立复验反例同口径:
    sr_ann = 0.001/0.02*sqrt(252) = 0.7937); 随机形状固定, 数值可复现。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, n)
    return (x - x.mean()) / x.std(ddof=1) * sd + mean


def _ref_daily_prob(x: np.ndarray, n_trials: int, icir_series) -> float:
    """DSR 日频一致口径的独立参考实现(与生产实现不同代码路径)。"""
    nd = NormalDist()
    m = float(x.mean())
    sd = float(x.std(ddof=1))
    sr = m / sd
    eul = 0.5772156649
    z1 = nd.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    arr = np.asarray(icir_series, dtype=float)
    trials_std_ann = float(arr.std(ddof=1)) * math.sqrt(252.0)
    sr0_ann = trials_std_ann * ((1.0 - eul) * z1 + eul * z2)
    sr0 = sr0_ann / math.sqrt(252.0)
    c = x - m
    skew = float((c ** 3).mean() / sd ** 3)
    kurt = float((c ** 4).mean() / sd ** 4)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    return float(nd.cdf((sr - sr0) * math.sqrt(len(x) - 1) / denom))


class TestCSMARPanelFieldIdentity(unittest.TestCase):
    """P0-1: 宽表字段身份 = 独立源表字段身份。"""

    def setUp(self):
        self._orig = wl._load_table
        wl._load_table = self._stub

    @staticmethod
    def _stub(name, year_lo=None, year_hi=None):
        if name == "AF_Co":
            return pd.DataFrame({"Stkcd": ["000001", "000002"],
                                 "Listdt": ["1991-04-03", "1991-01-29"]})
        if name == "IDX_Samples":   # PIT 成分事件(universe_mask_from_events 用)
            return pd.DataFrame({
                "Indexcd": ["000852", "000852"],
                "Chgsmp01": ["2019-12-31", "2019-12-31"],
                "Chgsmp02": ["000001", "000002"],
                "Chgsmp04": [1, 1],
                "Chgsmp06": ["2019-12-20", "2019-12-20"],
            })
        return _synthetic_trd()

    def tearDown(self):
        wl._load_table = self._orig

    def test_panel_blocks_equal_independent_sources(self):
        b = wl.load_price_bundle(start="2020-01-01", end="2020-12-31")
        pairs = [("close", b.close), ("open", b.open_), ("high", b.high),
                 ("low", b.low), ("volume", b.volume), ("amount", b.amount)]
        for f, src in pairs:
            blk = b.panel[f]
            self.assertTrue(
                blk.reindex(index=src.index, columns=src.columns).equals(src),
                msg=f"P0-1: 字段 {f} 宽表块与独立源表逐格不一致(字段身份错位)")
        # 关键格 == 构造输入(旧实现 close 位拿到 amount=1000, 此断言必红)
        t0 = pd.Timestamp("2020-01-02")
        self.assertEqual(float(b.close.loc[t0, "000001"]), 10.0)
        self.assertEqual(float(b.open_.loc[t0, "000001"]), 9.0)
        self.assertEqual(float(b.high.loc[t0, "000001"]), 11.0)
        self.assertEqual(float(b.low.loc[t0, "000001"]), 8.0)
        self.assertEqual(float(b.volume.loc[t0, "000001"]), 100.0)
        self.assertEqual(float(b.amount.loc[t0, "000001"]), 1000.0)
        # 面板按标签取值 == 独立源表(跨层对拍)
        self.assertEqual(float(b.panel[("close", "000001")].loc[t0]), 10.0)
        self.assertEqual(float(b.panel[("open", "000001")].loc[t0]), 9.0)
        self.assertEqual(float(b.panel[("volume", "000001")].loc[t0]), 100.0)
        self.assertEqual(float(b.panel[("amount", "000001")].loc[t0]), 1000.0)
        # 身份保持与列排序无关: 每个 (字段,代码) 格的值都必须等于对应源列
        for f, src in pairs:
            for code in src.columns:
                a = b.panel[(f, code)].reindex(src.index)
                pd.testing.assert_series_equal(
                    a, src[code], check_names=False,
                    obj=f"P0-1: 面板 ({f},{code}) 与源列")

    def test_identity_check_rejects_permuted_panel(self):
        """校验器本身必须能抓住错位(负向对照: 手工把标签贴错 → 必须拒载)。"""
        b = wl.load_price_bundle(start="2020-01-01", end="2020-12-31")
        perm = b.panel.copy()
        # 模拟旧缺陷: 标签按位置错贴(close 块标成 amount, amount 块标成 close)
        lvl0 = list(perm.columns.get_level_values(0))
        swapped = ["amount" if v == "close" else ("close" if v == "amount" else v)
                   for v in lvl0]
        perm.columns = pd.MultiIndex.from_tuples(
            [(swapped[i], perm.columns[i][1]) for i in range(len(perm.columns))])
        src = b.close
        blk = perm["close"]  # 现在装的是 amount 的值
        self.assertFalse(
            blk.reindex(index=src.index, columns=src.columns).equals(src),
            msg="负向对照失效: 错位面板未被身份校验抓住")


class TestDSRFrequencyConsistency(unittest.TestCase):
    """P0-2: DSR 概率必须用与样本量、高阶矩同频的日频口径计算。"""

    def test_daily_consistent_matches_reference_and_old_value_fails(self):
        x = _daily_series(20261016)
        icir = [0.01, 0.02, 0.03, 0.04, 0.05]
        res = deflated_sharpe(pd.Series(x), n_trials=20,
                              trials_icir_series=icir)
        ref = _ref_daily_prob(x, 20, icir)
        # ① 与独立日频参考实现一致(生产实现保留 4 位小数)
        self.assertAlmostEqual(res.dsr_probability, round(ref, 4), places=3)
        # ② 修复锚: 日频一致口径显著低于旧年化混用值(旧=1.0000), 且不越过 0.95
        self.assertLess(res.dsr_probability, 0.95)
        self.assertNotEqual(res.dsr_probability, 1.0)
        # ③ 展示口径保持年化(对外可比性不变)
        sr_ann_ref = float(x.mean()) / float(x.std(ddof=1)) * math.sqrt(252.0)
        self.assertAlmostEqual(res.sr_annualized, round(sr_ann_ref, 4), places=3)
        self.assertTrue(res.sr_std_estimated)
        self.assertEqual(res.sr_std_source, "cross_sectional")
        self.assertEqual(res.n_trials_used, 20)

    def test_annualized_mix_would_differ(self):
        """量化旧缺陷方向: 年化混用必然放大 z → prob 更高。
        用日频参考值与"年化混用复算值"对比, 断言二者差距足以改变 0.95 裁决。"""
        x = _daily_series(20261016)
        icir = [0.01, 0.02, 0.03, 0.04, 0.05]
        ref_daily = _ref_daily_prob(x, 20, icir)
        # 复算旧口径(年化 SR + 日度 sqrt(n-1) + 年化 sr0 不换算)
        nd = NormalDist()
        m, sd = float(x.mean()), float(x.std(ddof=1))
        sr_ann = m / sd * math.sqrt(252.0)
        arr = np.asarray(icir, float)
        trials_std_ann = float(arr.std(ddof=1)) * math.sqrt(252.0)
        z1 = nd.inv_cdf(1 - 1 / 20)
        z2 = nd.inv_cdf(1 - 1 / (20 * math.e))
        sr0_ann = trials_std_ann * ((1 - 0.5772156649) * z1 + 0.5772156649 * z2)
        c = x - m
        skew = float((c ** 3).mean() / sd ** 3)
        kurt = float((c ** 4).mean() / sd ** 4)
        denom = math.sqrt(max(1e-12, 1 - skew * sr_ann + (kurt - 1) / 4 * sr_ann ** 2))
        old_like = float(nd.cdf((sr_ann - sr0_ann) * math.sqrt(len(x) - 1) / denom))
        self.assertGreaterEqual(old_like, 0.999)      # 旧口径≈1.0(虚高)
        self.assertLess(ref_daily, 0.95)              # 日频口径不过 0.95
        self.assertGreater(old_like - ref_daily, 0.3)  # 差距足以改变裁决

    def test_n_trials_1_fail_closed_no_exception(self):
        x = _daily_series(7)
        res = deflated_sharpe(pd.Series(x), n_trials=1)   # 旧实现: ValueError
        self.assertEqual(res.dsr_probability, 0.0)
        self.assertEqual(res.n_trials_used, 1)


if __name__ == "__main__":
    _suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    _res = unittest.TextTestRunner(verbosity=2).run(_suite)
    _ok = _res.testsRun - len(_res.failures) - len(_res.errors)
    print(f"\n== 汇总: {_ok} / {_res.testsRun}")
    print(json.dumps({"passed": _ok, "total": _res.testsRun,
                      "status": "pass" if _ok == _res.testsRun else "fail",
                      "static_only": False, "skipped": len(_res.skipped)},
                     ensure_ascii=False))
    sys.exit(0 if _ok == _res.testsRun else 1)
