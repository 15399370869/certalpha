"""集成测试: fullcheck(DSR主闸/条件PBO) + report + export_jq + 幂等续跑 + longhubang."""
import json, os, subprocess, sys, tempfile, time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from certalpha.fullcheck import full_check, cscv_pbo, deflated_sharpe
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec
from certalpha.report import render_markdown
from certalpha.export_jq import export_strategy

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

rng = np.random.default_rng(7)
n, k = 400, 25
dates = pd.bdate_range("2024-01-01", periods=n)
cols = [f"S{i:03d}" for i in range(k)]
latent = rng.normal(0, 1, (n, k))
for t in range(1, n):
    latent[t] += 0.85 * latent[t - 1]
rets = pd.DataFrame(0.010 * latent / latent.std() + rng.normal(0, 0.02, (n, k)), index=dates, columns=cols)
price = 100 * np.exp(rets.cumsum())
fwd = price.shift(-5) / price - 1
factor = pd.DataFrame(latent / latent.std(), index=dates, columns=cols)

# ---- D1: DSR 主闸 —— 强信号高尝试数仍应显著; 噪声低尝试数不应显著 ----
ics = factor.corrwith(fwd, axis=1, method="spearman") if hasattr(factor, "corrwith") else None
ics = pd.Series([float(pd.Series(factor.loc[d]).rank().corr(pd.Series(fwd.loc[d]).rank()))
                 for d in dates], index=dates)
d_strong = deflated_sharpe(ics, n_trials=50)
noise = pd.DataFrame(rng.normal(0, 1, (n, k)), index=dates, columns=cols)
ic_noise = pd.Series([float(pd.Series(noise.loc[d]).rank().corr(pd.Series(fwd.loc[d]).rank()))
                      for d in dates], index=dates).dropna()
d_noise = deflated_sharpe(ic_noise, n_trials=2)
check(f"D1a 强信号DSR显著 prob={d_strong.dsr_probability} (sr={d_strong.sr_annualized}, sr0={d_strong.sr0_threshold})",
      d_strong.dsr_probability >= 0.95)
check(f"D1b 噪声DSR不显著 prob={d_noise.dsr_probability}", d_noise.dsr_probability < 0.95)

# ---- D2: 条件 PBO —— 参数族(好配置 vs 拙配置)可算; 单配置被拒 ----
family = pd.DataFrame({
    "w10": (price.shift(11) / price.shift(31) - 1).iloc[:, 0] * rets.iloc[:, 0],
    "w30": (price.shift(31) / price.shift(61) - 1).iloc[:, 0] * rets.iloc[:, 0],
    "w60": (price.shift(61) / price.shift(121) - 1).iloc[:, 0] * rets.iloc[:, 0],
})
pbo_out = cscv_pbo(family.dropna(), n_blocks=8, n_perms=200)
check(f"D2a 参数族PBO可算 {pbo_out}", 0.0 <= pbo_out["pbo"] <= 1.0 and pbo_out["n_configs"] == 3)
# P0-6: 修复后 CSCV 应使用全部可用样本(旧实现仅用约半数≈0.48)
check(f"D2a2 CSCV样本利用率≈100% (frac_used={pbo_out['frac_used']}, 旧≈0.48)",
      pbo_out["frac_used"] >= 0.95)
try:
    cscv_pbo(family[["w10"]].dropna())
    check("D2b 单配置PBO被拒", False)
except ValueError as e:
    check(f"D2b 单配置PBO被拒 ({e})", True)

fc = full_check(factor, fwd, n_trials=50, param_family_returns=family.dropna(), n_segments=4)
check(f"D2c full_check组装完整 gates={fc['gates']}",
      set(fc["gates"]) >= {"wf_icir_ok", "worst_seg_ok", "dsr_ok", "pbo_ok"})

# ---- E-11: DSR trials_sr_std 横截面估计(未实测→inconclusive; 实测→bool 闸门) ----
check("D2d IC诊断不能提供净策略DSR证据",
      fc["gates"]["dsr_ok"] == "inconclusive"
      and fc["dsr"]["probability"] is None
      and fc["dsr"]["sr_std_estimated"] is False)
# 传入 ICIR 横截面(5+ 个候选) → 实测估计, dsr_ok 恢复 bool 闸门
_icir_list = [0.4, 0.1, 0.25, -0.05, 0.3, 0.15]   # 6 个候选的 ICIR 横截面
fc2 = full_check(factor, fwd, n_trials=50, n_segments=4,
                 trials_icir_series=_icir_list)
check("D2e 有ICIR横截面仍不能恢复净策略DSR闸门",
      fc2["gates"]["dsr_ok"] == "inconclusive"
      and fc2["dsr"]["probability"] is None
      and fc2["ic_dsr_diagnostic"]["sr_std_source"] == "cross_sectional")
check("D2f IC诊断与净策略证据分开标注",
      "IC 诊断不参与正式裁决" in fc2["dsr"]["note"]
      and "实测" in fc2["ic_dsr_diagnostic"]["note"])

# ---- E-10: tail portfolio 消费同一 net_forward(不再自造标签) ----
from certalpha.orchestrator import tail_portfolio_metrics
# 构造 MultiIndex(field, code) 面板(tail 要求; 普通 DataFrame 会被拒绝)
_panel_mi = pd.concat([price, price, price * 1e6], axis=1,
                      keys=["close", "open", "amount"])
_panel_mi.columns = pd.MultiIndex.from_tuples(
    [(f, c) for f in ["close", "open", "amount"] for c in cols])
tail_legacy = tail_portfolio_metrics(factor, _panel_mi, top_n=10, hold=5)   # 无 net_forward
tail_net = tail_portfolio_metrics(factor, _panel_mi, top_n=10, hold=5,
                                  net_forward=fwd)                          # 同一切片
check(f"E10a tail默认走 legacy_raw_panel({tail_legacy.get('label_source')})",
      tail_legacy.get("label_source") == "legacy_raw_panel")
check(f"E10b 传 net_forward 走 evaluation_slice(net)({tail_net.get('label_source')})",
      tail_net.get("label_source") == "evaluation_slice(net)")
# 处理过的收益(如全 NaN)应反映到 tail 结果(不可成交约束贯通)
fwd_nan = fwd.copy()
fwd_nan.iloc[0, 0] = np.nan
tail_nan = tail_portfolio_metrics(factor, _panel_mi, top_n=10, hold=5, net_forward=fwd_nan)
check("E10c net_forward 形状对齐可跑", tail_nan.get("n_periods", 0) >= 0)

# ---- E: 编排壳三态 verdict(F1) + 幂等 + 台账/报告/导出 ----
tmp = tempfile.mkdtemp()
logp = pd.DataFrame(np.log(price), index=dates, columns=cols)
spec = FactorSpec(factor_id="it_001", hypothesis="AR动量", economic_rationale="演示",
                  expression="rank(close / delay(close, 21) - 1)", params={"window": 21},
                  label=LabelSpec(type="next_5d_ret_rank", horizon=5))

# F1: 隔离 trial ledger 环境, 控制 DSR 横截面状态(不污染真实 .locks)
with tempfile.TemporaryDirectory() as td_tl:
    import certalpha.trial_ledger as _tl_mod
    _old = (_tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE)
    _tl_mod.LOCKS_DIR = td_tl
    _tl_mod.TRIAL_LEDGER_FILE = str(Path(td_tl) / "trial_ledger.json")
    _tl_mod.TRIAL_EVENTS_FILE = str(Path(td_tl) / "trial_events.jsonl")
    try:
        # E1a: 无 ICIR 横截面(首个因子) → needs_revision(DSR 证据不足, 不假装 passed)
        o1 = Orchestrator(OrchestratorConfig(workdir=str(Path(td_tl) / "run1")))
        r1 = o1.process(spec, logp, fwd)
        check(f"E1a 无ICIR横截面→needs_revision(DSR证据不足不假装passed, 实际={r1['status']})",
              r1["status"] == "needs_revision" and r1["verdict"] == "needs_revision"
              and "inconclusive" in (r1.get("reject_reason") or ""))
        # E1b: 幂等重跑跳过
        o2 = Orchestrator(OrchestratorConfig(workdir=str(Path(td_tl) / "run1")))
        r2 = o2.process(spec, logp, fwd)
        check(f"E1b 重跑幂等skipped_done(实际={r2.get('status')})",
              r2.get("status") == "skipped_done")
        # E1c: 预填充 >=5 个 ICIR 观测(与 o1c 同 protocol_hash) → DSR 实测, 强信号因子 passed
        from certalpha.orchestrator import protocol_hash as _ph
        _cfg_ok = OrchestratorConfig(workdir=str(Path(td_tl) / "run2"))
        _ph_ok = _ph(_cfg_ok)
        for i in range(6):
            tid = _tl_mod.increment(factor_id=f"seed_{i}", protocol_hash=_ph_ok)
            _tl_mod.append_observation(f"seed_{i}", 0.10 + 0.05 * i, trial_id=tid,
                                       protocol_hash=_ph_ok)
        spec_ok = FactorSpec(factor_id="it_ok", hypothesis="AR动量", economic_rationale="演示",
                             expression="rank(close / delay(close, 21) - 1)",
                             params={"window": 21}, label=LabelSpec(horizon=5))
        # 07 双轨门禁(2026-10-17 裁定): passed 必须经确证轨全链
        # (登记→冻结合同→入口留痕)才可入池; 同时充当 07② 入口门禁证据.
        from certalpha import dual_track as _dt
        _reg_it = str(Path(td_tl) / "hyp_registry.jsonl")
        _env_old_it = os.environ.get(_dt.ENV_REGISTRY)
        os.environ[_dt.ENV_REGISTRY] = _reg_it
        try:
            _dt.register_hypothesis(
                {"title": "E1c 集成演示", "hypothesis": "AR动量",
                 "expected_output": "DSR 真闸门 passed + 报告/导出"},
                track="confirm", registry_path=_reg_it, hyp_id="IT-OK-001")
            _frz_it = _dt.freeze_contract("IT-OK-001", {
                "hypothesis": "AR动量", "expected_sign": "+1",
                "expression": "rank(close / delay(close, 21) - 1)",
                "canonical_expression": "rank(close/delay(close,21)-1)",
                "universe": "集成测试合成面板",
                "sample_window": {"start": "2024-01-01", "periods": 400,
                                  "folds": "无(单段演示)"},
                "data_version": "synthetic_integration",
                "label_definition": "next_5d_ret_rank(h=5)",
                "preprocessing": "无(合成演示)",
                "cost_tradability": {"one_side": 0.00155},
                "metrics_thresholds": {"dsr": 0.95},
                "failure_criteria": ["dsr_fail"],
                "fingerprints": _dt.live_fingerprints() | {"config_sha256": "c" * 64,
                                                           "protocol_sha256": "p" * 64,
                                                           "input_sha256": "i" * 64},
                "allowed_manual_ops": ["无"],
                "run_id": "it_ok", "random_seed": 7},
                registry_path=_reg_it)
            _dt.assert_run_entry(
                run_id="it_ok",
                started_at=(_dt._parse_ts(_frz_it["registered_at"])
                            + timedelta(seconds=1)).isoformat(timespec="seconds"),
                track="confirm", hyp_id="IT-OK-001",
                contract_sha256=_frz_it["contract_sha256"], registry_path=_reg_it)
            spec_ok.hyp_id, spec_ok.contract_sha256 = "IT-OK-001", _frz_it["contract_sha256"]
            o1c = Orchestrator(_cfg_ok)
            r1c = o1c.process(spec_ok, logp, fwd)
        finally:
            if _env_old_it is None:
                os.environ.pop(_dt.ENV_REGISTRY, None)
            else:
                os.environ[_dt.ENV_REGISTRY] = _env_old_it
        check(f"E1c ICIR横截面与冻结合同不能替代净收益证据(实际={r1c['status']})",
              r1c["status"] == "needs_revision"
              and r1c["stages"]["fullcheck"]["dsr"]["probability"] is None)
        # E2: 台账 + 报告(用 run2 的 ledger, 含 1 passed)
        md_path = str(Path(td_tl) / "run2" / "report.md")
        stats = render_markdown(str(Path(td_tl) / "run2" / "ledger.jsonl"), md_path)
        md_text = open(md_path, encoding="utf-8").read()
        check(f"E2 报告只组装台账事实 stats={stats['passed']}pass/{stats['total']}total",
              stats["passed"] == 0 and stats["needs_revision"] == 1
              and "it_ok" in md_text and "证据不足" in md_text)
        # E3: 聚宽导出
        jq_path = str(Path(td_tl) / "run2" / "strategy.py")
        export_strategy(str(Path(td_tl) / "run2" / "pool.jsonl"), jq_path, top_n=5)
        jq_code = open(jq_path, encoding="utf-8").read()
        check("E3 聚宽导出含守卫与下一bar时序",
              "high_limit" in jq_code and 'time="open"' in jq_code and "isfinite" in jq_code)
    finally:
        _tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE = _old

# ---- E4 DSR 试验数覆盖全部探索(含预筛失败的弱假设, 防选择性报告) ----
# N5 修复(2026-09-08 审计): 旧断言 n_trials_shared == n0+1 隐式依赖"全局台账
# 非空"(生产 count 大 → sync 后 n0=全局值 → 处理一个 +1)。CERTALPHA_LOCKS
# 沙箱化后空台账首个试验 count=1, sync(1)=1, max(1,1)=1 → "n0+1"恒挂。
# 环境无关断言: 该尝试在台账留下 1 条 process_entry 事件, 且共享计数
# = max(实例值, 全局计数)(计入语义), 台账非空时严格 +1。
import certalpha.trial_ledger as _tl_e4
o3 = Orchestrator(OrchestratorConfig(workdir=tempfile.mkdtemp()))
_before_ev = len(_tl_e4.read_events())
_before_global = _tl_e4.read_count()
n0 = o3.cfg.n_trials_shared
weak_spec = FactorSpec(factor_id="it_weak", hypothesis="弱因子", economic_rationale="演示",
                       expression="rank(close - delay(close, 1))", params={"window": 1},
                       label=LabelSpec(horizon=5))
o3.process(weak_spec, logp, fwd)
_after_ev = len(_tl_e4.read_events())
# 一次 process 至多写 2 类事件: process_entry(必有) + icir_observed(icir_valid 时) → 差 ∈ {1,2}
_expected = max(n0, _before_global) + 1 if _before_global > 0 else max(n0, 1)
check("E4 任意真实假设尝试都计入 DSR 试验数(含探索失败)",
      _after_ev - _before_ev in (1, 2)
      and o3.cfg.n_trials_shared >= max(_expected, 1)
      and o3.cfg.n_trials_shared >= 1)

# ---- E5 P0-5 自动参数族: 含数值参数的候选也能算 PBO(归档不再为空) ----
from certalpha.param_family import build_param_family_returns
pf = build_param_family_returns(spec, logp, fwd)
check("E5a 含window候选生成参数族(T×N矩阵)", pf is not None and pf.shape[1] >= 2)
o4 = Orchestrator(OrchestratorConfig(workdir=tempfile.mkdtemp(), param_family=True))
r4 = o4.process(spec, logp, fwd)
pbo4 = r4["stages"].get("fullcheck", {}).get("pbo")
check("E5b 编排壳默认写入PBO(自动候选归档不再为空)",
      pbo4 is not None and pbo4.get("pbo") is not None)
# 无数值参数的候选: PBO 仍合法地为 None(范畴正确, 非遗漏)
no_param = FactorSpec(factor_id="it_np", hypothesis="x", economic_rationale="d",
                      expression="rank(-close)", params={}, label=LabelSpec(horizon=5))
o5 = Orchestrator(OrchestratorConfig(workdir=tempfile.mkdtemp()))
r5 = o5.process(no_param, logp, fwd)
check("E5c 无数值参数候选 PBO 仍为 None(范畴正确)",
      r5["stages"].get("fullcheck", {}).get("pbo") is None)

# ---- F: 聪明钱因子防御列解析 (alt_factor 独立 schema; 2026-09-13 数据源
#      改 CSMAR 后, 龙虎榜无 CSMAR 表 → longhubang 装载层退役, 纯计算层保留) ----
from certalpha.alt_factor import smart_money_factor
from certalpha.alt_factor import LHB_CODE, LHB_NET, LHB_DATE
fake_lhb = pd.DataFrame({LHB_CODE: ["SZ000001"], LHB_NET: [5e7],
                         LHB_DATE: ["2023-01-04"]})
idx = pd.bdate_range("2022-12-01", "2023-01-10")
fake_close = pd.DataFrame(10.0, index=idx, columns=["SZ000001"])
fake_amount = pd.DataFrame(1e8, index=idx, columns=["SZ000001"])
sm = smart_money_factor(fake_lhb, fake_close, fake_amount, lookback=5)
check(f"F 聪明钱因子解析 ok smart_money 末值={sm['SZ000001'].iloc[-1]:.2e}",
      len(sm) == len(idx) and bool(np.isfinite(sm["SZ000001"].iloc[-1]))
      and float(sm["SZ000001"].iloc[-1]) > 0)

# ---- E-06: param_family AST 精确绑定(不再全局字符串替换) ----
from certalpha.param_family import _bind_replace_ast, build_param_family_returns
# 唯一节点: 精确替换
_expr1 = _bind_replace_ast("rank(close / delay(close, 21) - 1)", 21, 30)
check(f"E6a 唯一节点精确替换({_expr1})",
      _expr1 is not None and "30" in _expr1)
# 同值多节点(21 出现两次): 旧 str.replace 会全改(误改); 新 AST 诚实拒绝
_expr2 = _bind_replace_ast("ts_mean(volume, 21) + 21", 21, 30)
check("E6b 同值多节点 → 拒绝(防误改其他常数)", _expr2 is None)
# 0 匹配: 主参数未出现
_expr3 = _bind_replace_ast("rank(close / delay(close, 10) - 1)", 21, 30)
check("E6c 0 匹配 → None(无法扰动)", _expr3 is None)
# 端到端: window=21 唯一出现 → 参数族仍可生成(AST 路径不破坏 E5a)
spec_ast = FactorSpec(factor_id="e6_ast", hypothesis="h", economic_rationale="r",
                      expression="rank(close / delay(close, 21) - 1)",
                      params={"window": 21}, label=LabelSpec(horizon=5))
fam_ast = build_param_family_returns(spec_ast, price, fwd)
check(f"E6d AST 绑定生成参数族仍可用(cols={None if fam_ast is None else fam_ast.shape[1]})",
      fam_ast is not None and fam_ast.shape[1] >= 2)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
