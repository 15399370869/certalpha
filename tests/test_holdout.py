"""P0-3 holdout 一次性封存测试: 切分/seal纪律/终审闸/编排壳集成.

H1 切分: holdout_start 与 holdout_frac 两种模式, 边界校验
H2 seal: 首次写入即锁, 换起点重跑抛错(防选择性数据挖掘)
H3 终审: holdout_ic_check 的 |IC| 地板判定
H4 集成: Orchestrator 配 holdout_start 后, 闸门只在 train 标定,
         holdout 终审进 stages, 未过 → rejected(reason=holdout_fail)
H5 幂等: seal 已存在且起点一致时, 多因子共享同一封存, 不报错
"""
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

# G1/G5 隔离(2026-09-08): 本文件多个用例走真实 ensure_seal → 会读生产
# holdout_consumption_registry.json(09-07 已登记 2024-06-03 段), 重叠度判定
# 生效后 2024-01-01 与消耗段 100% 重叠被拒(旧精确匹配时代恰好躲过)。
# 测试单元不得接触生产登记: 进程级重定向 SEAL_DIR/REGISTRY_FP 到临时目录。
import certalpha.holdout as _H
_TMP_SEAL = tempfile.mkdtemp(prefix="test_holdout_seals_")
_H.SEAL_DIR = _TMP_SEAL
_H.REGISTRY_FP = os.path.join(_TMP_SEAL, "holdout_consumption_registry.json")

from certalpha.holdout import (split_dates, holdout_ic_check, sign_consistency,
                               ensure_seal, enforce_seal, read_seal,
                               seal_path_for, seal_key_for, DEFAULT_HOLDOUT_START)
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.prescreen import daily_rank_ic
from certalpha.spec import FactorSpec, LabelSpec, Source
import certalpha.trial_ledger as _tl_mod


@contextmanager
def _dsr_ready(cfg=None):
    """F1/R2: 隔离 trial ledger 并预填充 ICIR 横截面, 让 DSR 实测可 passed。

    预填充时用与 cfg 一致的 protocol_hash, 使 read_icir_series(protocol_hash=)
    能命中(否则 R2 的 campaign 隔离会把 seed 观测过滤掉)。
    """
    from certalpha.orchestrator import protocol_hash as _ph
    ph = _ph(cfg) if cfg is not None else ""
    with tempfile.TemporaryDirectory() as td_tl:
        old = (_tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE)
        _tl_mod.LOCKS_DIR = td_tl
        _tl_mod.TRIAL_LEDGER_FILE = str(Path(td_tl) / "trial_ledger.json")
        _tl_mod.TRIAL_EVENTS_FILE = str(Path(td_tl) / "trial_events.jsonl")
        for i in range(6):
            tid = _tl_mod.increment(factor_id=f"seed_{i}", protocol_hash=ph)
            _tl_mod.append_observation(f"seed_{i}", 0.10 + 0.05 * i, trial_id=tid,
                                       protocol_hash=ph)
        try:
            yield
        finally:
            _tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE = old

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


# ---- H1 切分 ----
dates = pd.bdate_range("2020-01-02", periods=500)
sp = split_dates(dates, holdout_start="2021-06-01")
check(f"H1a 日期起点切分(train={sp.n_train}, holdout={sp.n_holdout})",
      sp.n_train + sp.n_holdout == 500 and sp.n_holdout > 100
      and sp.holdout_dates(dates)[0].date().isoformat() == "2021-06-01")
sp2 = split_dates(dates, holdout_frac=0.2)
check(f"H1b 尾部占比切分(20%={sp2.n_holdout})",
      sp2.n_holdout == 100 and sp2.n_train == 400)
try:
    split_dates(dates, holdout_start="2099-01-01")
    check("H1c 切点超范围抛错", False)
except ValueError:
    check("H1c 切点超范围抛错", True)

# ---- H1d 边界 embargo/purge: train_eval 剔除最靠近切点的 embargo 天 ----
sp3 = split_dates(dates, holdout_start="2021-06-01", embargo=10)
n_dropped = sp3.n_train - sp3.n_train_eval
check(f"H1d embargo 剔除边界天(n_train={sp3.n_train}, eval={sp3.n_train_eval}, 删={n_dropped})",
      n_dropped == 10 and sp3.n_train_eval == sp3.n_train - 10)
# 被剔除的恰是 train 末尾(最靠近 holdout 切点)的 10 天
last_train = sp3.train_dates(dates)[-1]
check("H1d2 剔除发生在 train 末尾(最靠近切点)",
      not sp3.train_eval_mask[dates.get_indexer([last_train])[0]]
      and sp3.train_eval_dates(dates)[-1] < last_train)
check("H1d3 embargo=0 时 train_eval==train",
      split_dates(dates, holdout_start="2021-06-01").n_train_eval
      == split_dates(dates, holdout_start="2021-06-01").n_train)

# ---- H2 seal ----
with tempfile.TemporaryDirectory() as td:
    seal = Path(td) / "seal.json"
    s1 = ensure_seal(seal, "2024-01-01", td)
    check("H2a 首次写入seal", read_seal(seal) is not None and s1["holdout_start"] == "2024-01-01")
    try:
        ensure_seal(seal, "2023-06-01", td)
        check("H2b 换起点抛错", False)
    except ValueError:
        check("H2b 换起点抛错", True)
    s2 = ensure_seal(seal, "2024-01-01", td)      # 同起点复用, 不报错
    check("H2c 同起点复用", s2["holdout_start"] == "2024-01-01")

# ---- H2d seal 在 workdir 外, 清空 workdir 不影响封存(防重跑覆盖) ----
with tempfile.TemporaryDirectory() as td:
    wd = Path(td) / "runs" / "exp_a"
    wd.mkdir(parents=True)
    sp = seal_path_for(str(wd))
    ensure_seal(sp, "2024-01-01", str(wd))
    check("H2d1 seal 路径不在 workdir 内(防清空误删)",
          sp != str(wd / "x") and not str(sp).startswith(str(wd)))
    check("H2d2 seal 已写入", Path(sp).exists())
    # 模拟 d3_holdout_run 的 workdir 重置(只清 workdir 内文件, 不动 seal 目录)
    (wd / "ledger.jsonl").write_text("stale", encoding="utf-8")
    for p in wd.iterdir():
        if p.is_file():
            p.write_text("", encoding="utf-8")
    check("H2d3 清空 workdir 后 seal 仍在", Path(sp).exists())
    s3 = ensure_seal(sp, "2024-01-01", str(wd))    # 封存未被清空破坏, 同起点复用
    check("H2d4 清 workdir 后同起点仍可复用", s3["holdout_start"] == "2024-01-01")
    try:
        enforce_seal(sp, "2023-06-01")             # 仍禁止换切点(选择性数据挖掘)
        check("H2d5 清 workdir 后仍禁换切点", False)
    except ValueError:
        check("H2d5 清 workdir 后仍禁换切点", True)

# ---- H3 终审判定 ----
rng = np.random.default_rng(9)
idx = pd.bdate_range("2024-01-02", periods=120)
f = pd.DataFrame(rng.normal(0, 1, (120, 20)), index=idx,
                 columns=[f"c{i}" for i in range(20)])
fwd = pd.DataFrame(rng.normal(0, 0.01, (120, 20)), index=idx,
                   columns=f.columns)
r = holdout_ic_check(f, fwd, min_abs_ic=0.005)
check("H3a 纯噪声holdout被拒(|IC|≈0)", r["passed"] is False)
const_f = pd.DataFrame(1.0, index=idx, columns=f.columns)   # 零方差: IC无定义 → 必拒
r0 = holdout_ic_check(const_f, fwd, min_abs_ic=0.005)
check("H3a2 零方差因子被拒(IC无定义)", r0["passed"] is False)
strong_f = fwd + pd.DataFrame(np.random.default_rng(29).normal(0, 0.005, fwd.shape), index=fwd.index, columns=fwd.columns)
r2 = holdout_ic_check(strong_f, fwd, min_abs_ic=0.005, direction=1)
check(f"H3b 强信号holdout通过(IC={r2.get('mean_ic')}, z={r2.get('z')})",
      r2["passed"] is True)
check("H3c 方向一致性判定",
      sign_consistency(0.02, 0.01) and not sign_consistency(0.02, -0.01))

# ---- E-05 HAC 修正: 重叠标签自相关 → i.i.d. z 高估, HAC z 收缩 ----
# 构造自相关 IC 序列(AR(1) rho=0.9): HAC 标准误应显著大于 i.i.d., z_hac < z
from certalpha.holdout import _hac_se, _hac_lag_used
rng5 = np.random.default_rng(3)
n5 = 200
noise = rng5.normal(0, 1, n5)
ic_ar = pd.Series(np.zeros(n5), index=range(n5))
for t in range(1, n5):
    ic_ar.iloc[t] = 0.9 * ic_ar.iloc[t - 1] + 0.05 * noise[t]   # 高自相关弱信号
se_hac5 = _hac_se(ic_ar)
se_iiid5 = float(ic_ar.std(ddof=1) / np.sqrt(len(ic_ar)))
check(f"E5a HAC se 显著大于 i.i.d. se(se_hac={se_hac5:.4f} vs se_iiid={se_iiid5:.4f})",
      se_hac5 > 2.0 * se_iiid5)
# i.i.d. 序列: HAC 应接近 i.i.d.(无自相关可加)
ic_white = pd.Series(rng5.normal(0, 1, n5), index=range(n5))
se_hac_w = _hac_se(ic_white)
se_iiid_w = float(ic_white.std(ddof=1) / np.sqrt(len(ic_white)))
check("E5b 白噪声序列 HAC≈i.i.d.(比值<2)",
      se_hac_w < 2.0 * se_iiid_w)
# 端到端: 强自相关序列造出 i.i.d. 假阳性, 但 HAC 判 fail
mean_ar = float(ic_ar.mean())
z_ar_iiid = mean_ar / se_iiid5
z_ar_hac = mean_ar / se_hac5
check(f"E5c 自相关序列 i.i.d.|z|={abs(z_ar_iiid):.2f} 可≥2(假阳性), HAC|z|={abs(z_ar_hac):.2f} 收缩",
      abs(z_ar_iiid) >= 2.0 and abs(z_ar_hac) < 2.0)
# holdout_ic_check 三态: 短样本 n=40 → inconclusive
f_short = pd.DataFrame(rng5.normal(0, 1, (40, 10)),
                       index=pd.bdate_range("2024-01-02", periods=40),
                       columns=[f"c{i}" for i in range(10)])
fwd_short = pd.DataFrame(rng5.normal(0, 0.01, (40, 10)),
                         index=f_short.index, columns=f_short.columns)
r_short = holdout_ic_check(f_short, fwd_short, min_abs_ic=0.005)
check(f"E5d 短样本(n=40) → status=inconclusive(实际={r_short.get('status')})",
      r_short.get("status") == "inconclusive" and r_short["passed"] is False)

# ---- H4 编排壳集成(合成面板 + holdout) ----
rng = np.random.default_rng(42)
n_days, n_stk = 400, 30
dts = pd.bdate_range("2023-01-02", periods=n_days)
cols = [f"T{i:04d}" for i in range(n_stk)]
latent = rng.normal(0, 1, (n_days, n_stk))
for t in range(1, n_days):
    latent[t] += 0.8 * latent[t - 1]
mkt = rng.normal(0, 0.01, (n_days, 1))
idio = rng.normal(0, 0.02, (n_days, n_stk))
rets = pd.DataFrame(0.010 * latent / latent.std() + mkt * 0.5 + idio,
                    index=dts, columns=cols)
price = 50.0 * np.exp(rets.cumsum())
fwd5 = price.shift(-5) / price - 1

def spec_for(expr, fid):
    return FactorSpec(factor_id=fid, hypothesis="h", economic_rationale="r",
                      expression=expr, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["t"]))

_cfg4 = OrchestratorConfig(workdir="./__h4_placeholder__", holdout_start="2024-06-03",
                           holdout_min_abs_ic=0.005)
with _dsr_ready(_cfg4), tempfile.TemporaryDirectory() as td:
    _cfg4.workdir = td
    orch = Orchestrator(_cfg4)
    # 合法动量因子(train 侧能过闸) — 看它在封存段是否成立
    spec = spec_for("rank(close / delay(close, 21) - 1)", "h_mom")
    r4 = orch.process(spec, price, fwd5)
    st4 = r4.get("stages", {})
    hd = st4.get("holdout")
    check(f"H4a 旧IC横截面不能打开封存段({list(st4.keys())})",
          hd is None and "holdout_split" in st4 and r4["status"] == "needs_revision")
    check("H4b 净策略DSR证据缺失必须阻断终审",
          st4["fullcheck"]["gates"]["dsr_ok"] == "inconclusive"
          and st4["fullcheck"]["dsr"]["probability"] is None)
    # 闸门在 train_eval 标定(已隔离边界 embargo 天): 预筛 IC 应等于 embargo 后
    # train_eval 段 IC(独立复算核对)
    from certalpha.prescreen import daily_rank_ic as dric
    from certalpha.holdout import SEAL_DIR, read_frozen_shortlist_hash
    from certalpha.orchestrator import protocol_hash as _ph
    cut = pd.Timestamp("2024-06-03")
    embargo = 5 + 5                       # LabelSpec.horizon + purge
    train_all = dts[dts < cut]
    train_eval_dts = train_all[:-embargo] if len(train_all) > embargo else train_all
    fac = (price / price.shift(21) - 1).rank(axis=1)
    train_ic = float(dric(fac.loc[train_eval_dts], fwd5.loc[train_eval_dts]).mean())
    check(f"H4c 预筛IC=train_eval段IC({st4['prescreen']['mean_rankic']} vs {train_ic:.4f})",
          abs(st4["prescreen"]["mean_rankic"] - train_ic) < 1e-4)
    # R1: frozen_shortlist 已冻结 + campaign seal 落在稳定目录(不在 workdir)
    _froz = read_frozen_shortlist_hash(_ph(_cfg4))
    check("H4d R1 frozen_shortlist 已冻结(首次holdout前锁定候选集)", _froz != "")
    _seals = list(Path(SEAL_DIR).glob("campaign_*.json"))
    check("H4e R1 campaign seal 落在稳定目录(不在workdir)",
          len(_seals) >= 1 and all(not str(s).startswith(str(td)) for s in _seals))
    # E-04 fail-closed: 损坏 seal 读取抛错(不可当未封存重写)
    _bad = Path(td) / "bad_seal.json"
    _bad.write_text("{ not valid json", encoding="utf-8")
    try:
        read_seal(_bad)
        check("H4f 损坏seal读取抛错(fail-closed)", False)
    except RuntimeError:
        check("H4f 损坏seal读取抛错(fail-closed)", True)

# ---- H5 多因子共享封存(seal 同起点不冲突) ----
_cfg5 = OrchestratorConfig(workdir="./__h5_placeholder__", holdout_start="2024-06-03")
with _dsr_ready(_cfg5), tempfile.TemporaryDirectory() as td:
    _cfg5.workdir = td
    orch = Orchestrator(_cfg5)
    orch.process(spec_for("rank(close / delay(close, 21) - 1)", "h_a"), price, fwd5)
    orch2 = Orchestrator(_cfg5)
    r5 = orch2.process(spec_for("rank(close / delay(close, 22) - 1)", "h_b"), price, fwd5)
    check("H5 同起点多因子共享封存不冲突",
          r5.get("status") in ("passed", "rejected", "needs_revision"))

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
