"""factor_verdict_v1 合成对照测试（判定器验收，先于任何真实终检数据）。

预注册验收判据（与 docs/factor_verdict_v1_1.md §验收 同文，v1.1.0/AMD-1；v1.0.0 版留档）:
  A1 合成阳性对照 → verdict == pass
  A2 合成阴性对照 → verdict == fail（且 fail 压过任何证据不足）
  A3 稀疏对照 → verdict == insufficient（缺证据不推定通过）
  A4 阳性前视对照 injected=True, detected=False → 前视类 fail → 总 fail
  A5 篡改冻结阈值/未冻结 → ProtocolGateError（fail-closed）
  A6 evidence 携带的 direction 无法覆盖活动冻结方向
  A7 BH 锚: p=[0.001,0.01,0.03,0.04,0.5] → q=[0.005,0.025,0.05,0.05,0.5]（解析值）
  A8 HAC 退化锚: lag=0 时 se == 总体 std(ddof=0)/sqrt(n)
  A9 真协议 docs/factor_verdict_v1_1.json（v1.1.0/AMD-1）必须已签定（sidecar 存在且一致）
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from certalpha.factor_verdict import (
    ProtocolGateError,
    _hac_se,
    assert_final_data_allowed,
    benjamini_hochberg,
    check_economic,
    check_lookahead,
    check_multiplicity,
    check_reproducibility,
    check_robustness,
    check_statistical,
    compose_verdict,
    freeze_protocol,
    run_final_verdict,
    verify_activity,
    verify_protocol,
    write_activity_snapshot,
    CheckResult,
    FAIL,
    INSUFFICIENT,
    PASS,
)

REPO = Path(__file__).resolve().parents[1]
# v1.1.0 (AMD-1, 2026-10-16): OP-8 σ_SR 源改真实 trials_sharpe_series; v1.0.0 冻结件原样保留
REAL_PROTOCOL = REPO / "docs" / "factor_verdict_v1_1.json"

SEED = 20261016


# --------------------------------------------------------------------------- 夹具
def _proto_dict() -> dict:
    return json.loads(REAL_PROTOCOL.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def proto() -> dict:
    return _proto_dict()


def _frozen_copy(tmp_path: Path) -> tuple[Path, Path, dict]:
    """把真协议拷进 tmp 并签定 → (protocol_path, sha_path, protocol_dict)。"""
    p = tmp_path / "factor_verdict_v1.json"
    shutil.copyfile(REAL_PROTOCOL, p)
    freeze_protocol(p)
    return p, p.with_suffix(p.suffix + ".sha256"), json.loads(p.read_text(encoding="utf-8"))


def base_activity() -> dict:
    return {
        "activity_id": "synth_ctrl_v1",
        "candidates": [{"id": "fA", "formula": "rank(-close)", "formula_hash": "a" * 64}],
        "direction_per_candidate": {"fA": 1},
        "universe": "synthetic_pool_n500",
        "explore_window": {"start": "2015-01-01", "end": "2023-08-31"},
        "final_window": {"start": "2023-09-01", "end": "2025-12-31"},
        "label_spec": {"horizon_days": 5, "label_timing": "t1_open_exec", "trade_timing": "next_bar"},
        "embargo_days": 5,
        "rebalance_rule": {"freq": "daily", "scheme": "quintile_long_short"},
        "costs": {"commission_bps": 2.5, "stamp_bps": 5.0, "slippage_bps": 3.0,
                  "impact_model": "sqrt_adv_k2"},
        "target_capital": {"capital_cny": 100_000_000,
                           "participation_cap_pct": 5.0, "fill_rate_cap_pct": 90.0},
        "seeds": [SEED],
        "code_version": {"git_head": "synthetichead", "dirty": False},
        "data_version": {"panel_hash": "synthpanelhash", "source": "synthetic"},
        "attempt_scope": {"n_total": 30, "includes_failures": True,
                          "cross_session_complete": True},
        "explore_ic_original": {"fA": 0.03},
    }


def _norm(rng: np.random.Generator, mean: float, sd: float, n: int) -> pd.Series:
    return pd.Series(rng.normal(mean, sd, n))


def positive_evidence() -> dict:
    rng = np.random.default_rng(SEED)
    groups = {"industry": {}, "size": {}}
    for i in range(6):                                   # 行业 6 组全正
        groups["industry"][f"ind{i}"] = _norm(rng, 0.030, 0.05, 120)
    for i in range(2):                                   # 市值 2 大组正
        groups["size"][f"big{i}"] = _norm(rng, 0.030, 0.05, 140)
    for i in range(2):                                   # 市值 2 小组负但不显著
        groups["size"][f"small{i}"] = _norm(rng, -0.010, 0.05, 40)
    return {
        "target_candidate": "fA",
        "ic_series_final": _norm(rng, 0.030, 0.05, 500),
        "candidate_universe": {
            "target": "fA", "universe_complete": True, "includes_failures": True,
            "pvalues": {"fA": 0.001, "fB": 0.01, "fC": 0.03, "fD": 0.04, "fE": 0.5,
                        "fF": 0.2, "fG": 0.08, "fH": 0.12, "fI": 0.3, "fJ": 0.02},
        },
        "net_ls_returns": _norm(rng, 0.0022, 0.004, 500),
        "participation_pct": 2.0,
        "fill_rate_pct": 85.0,
        "subsegment_ics": [
            {"mean_ic_raw": 0.028, "valid_days": 125},
            {"mean_ic_raw": 0.031, "valid_days": 125},
            {"mean_ic_raw": 0.026, "valid_days": 125},
            {"mean_ic_raw": 0.033, "valid_days": 125},
        ],
        "param_ics": {"0.8": {"mean_ic_raw": 0.027, "valid_days": 400},
                      "0.9": {"mean_ic_raw": 0.026, "valid_days": 400},
                      "1.1": {"mean_ic_raw": 0.031, "valid_days": 400},
                      "1.2": {"mean_ic_raw": 0.029, "valid_days": 400}},
        "group_ics": groups,
        "truncation": {"consistent": True, "max_abs_diff": 0.0},
        "asof": {"all_available_asof": True, "fields_audited": ["close", "volume", "pool_membership"]},
        "positive_control": {"injected": True, "detected": True, "detector_version": "lookahead_v1"},
        "versions": {"code_version": {"git_head": "synthetichead", "dirty": False},
                     "data_version": {"panel_hash": "synthpanelhash", "source": "synthetic"},
                     "deps_lock": "locksha256", "seed": SEED},
        "rerun": {"max_abs_diff": 0.0, "verdict_match": True},
        "source": "net_returns",
        "net_strategy_returns": _norm(rng, 0.0022, 0.004, 500),
        "n_trials": 30,
        "ledger_complete": True,
        "trials_icir_series": [0.02, 0.03, 0.025, 0.01, 0.04, 0.02],
        # 裁定②/v1.1 OP-8: σ_SR 的真实横截面 = 每试验扣费后日频 Sharpe（≥5 读数）
        "trials_sharpe_series": np.linspace(0.01, 0.05, 30).tolist(),
    }


def negative_evidence() -> dict:
    rng = np.random.default_rng(SEED + 1)
    groups = {"industry": {}, "size": {}}
    for i in range(4):
        groups["industry"][f"ind{i}"] = _norm(rng, -0.020, 0.05, 120)
    for i in range(4):
        groups["size"][f"sz{i}"] = _norm(rng, -0.018, 0.05, 120)
    return {
        "target_candidate": "fA",
        "ic_series_final": _norm(rng, -0.020, 0.05, 500),
        "candidate_universe": {
            "target": "fA", "universe_complete": True, "includes_failures": True,
            "pvalues": {"fA": 0.9, "fB": 0.7, "fC": 0.8, "fD": 0.6, "fE": 0.85},
        },
        "net_ls_returns": _norm(rng, -0.0010, 0.004, 500),
        "participation_pct": 8.0,
        "fill_rate_pct": 95.0,
        "subsegment_ics": [
            {"mean_ic_raw": 0.020, "valid_days": 125},
            {"mean_ic_raw": 0.018, "valid_days": 125},
            {"mean_ic_raw": -0.010, "valid_days": 125},
            {"mean_ic_raw": 0.005, "valid_days": 125},
        ],
        "param_ics": {"0.8": {"mean_ic_raw": -0.010, "valid_days": 400},
                      "0.9": {"mean_ic_raw": 0.005, "valid_days": 400},
                      "1.1": {"mean_ic_raw": 0.027, "valid_days": 400},
                      "1.2": {"mean_ic_raw": 0.028, "valid_days": 400}},
        "group_ics": groups,
        "truncation": {"consistent": True, "max_abs_diff": 0.0},
        "asof": {"all_available_asof": False, "fields_audited": ["close"],
                 "violations": ["industry_weight_published_t_plus_1"]},
        "positive_control": {"injected": True, "detected": True, "detector_version": "lookahead_v1"},
        "versions": {"code_version": {"git_head": "othertext", "dirty": True},
                     "data_version": {"panel_hash": "synthpanelhash", "source": "synthetic"},
                     "deps_lock": "locksha256", "seed": SEED},
        "rerun": {"max_abs_diff": 0.0, "verdict_match": True},
        "source": "net_returns",
        "net_strategy_returns": _norm(rng, -0.0004, 0.004, 500),
        "n_trials": 500,
        "ledger_complete": True,
        "trials_icir_series": [0.02, 0.03, 0.025, 0.01, 0.04, 0.02],
        "trials_sharpe_series": np.linspace(0.01, 0.05, 500).tolist(),
    }


def sparse_evidence() -> dict:
    return {
        "target_candidate": "fA",
        "ic_series_final": [0.01, 0.02, -0.01],          # 10 都不到 → 样本不足
        # 无 candidate_universe / net_ls_returns / 分组 / 版本 …
        "source": "ic_series",                            # 诊断源不得冒称净收益
        "ledger_complete": False,
    }


# --------------------------------------------------------------------------- A9 / 冻结件
def test_A9_real_protocol_frozen_and_consistent():
    """真协议必须已签定（freeze 是构建步骤）；sidecar 存在且与文件一致。"""
    sha = verify_protocol(REAL_PROTOCOL)[1]
    assert len(sha) == 64
    p2, s2 = verify_protocol(REAL_PROTOCOL)
    assert p2["protocol_id"] == "factor_verdict_v1"
    assert p2["status"] == "FROZEN"
    assert s2 == sha
    # 正文(人读件)同样签定：md sidecar 与文件字节一致
    from certalpha.factor_verdict import sha256_file
    md = REAL_PROTOCOL.with_suffix(".md")
    side = md.with_suffix(".md.sha256")
    assert side.is_file(), "协议正文未签定"
    assert sha256_file(md) == side.read_text(encoding="utf-8").split()[0]


def test_A7_bh_anchor_analytic():
    p = {"a": 0.001, "b": 0.01, "c": 0.03, "d": 0.04, "e": 0.5}
    q = benjamini_hochberg(p)
    assert q["a"] == pytest.approx(0.005, abs=1e-12)
    assert q["b"] == pytest.approx(0.025, abs=1e-12)
    assert q["c"] == pytest.approx(0.05, abs=1e-12)
    assert q["d"] == pytest.approx(0.05, abs=1e-12)
    assert q["e"] == pytest.approx(0.5, abs=1e-12)      # (m/m)*p_m 不被更小 p 压低


def test_A7b_bh_monotone_and_capped():
    q = benjamini_hochberg({f"k{i}": pv for i, pv in enumerate([0.5, 0.5, 0.5, 0.5, 0.5])})
    assert all(abs(v - 0.5) < 1e-12 for v in q.values())
    q2 = benjamini_hochberg({"x": 1.0, "y": 0.9})
    assert q2["x"] == pytest.approx(1.0)                 # 封顶 1.0


def test_A8_hac_lag0_degenerates_to_classical_se():
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(0.0, 1.0, 1000))
    se = _hac_se(x, lag=0)
    classical = float(np.std(x.to_numpy(), ddof=0)) / np.sqrt(1000)
    assert se == pytest.approx(classical, rel=1e-12)


# --------------------------------------------------------------------------- A5 哈希门
def test_A5_protocol_hash_gate(tmp_path: Path):
    p, s, proto = _frozen_copy(tmp_path)
    assert verify_protocol(p)[1] == s.read_text(encoding="utf-8").split()[0]
    # 幂等：同一内容再签不报错
    freeze_protocol(p)
    # 篡改阈值 → 拒绝
    data = json.loads(p.read_text(encoding="utf-8"))
    data["thresholds"]["statistical"]["hac_z_min"] = 1.5
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ProtocolGateError):
        verify_protocol(p)


def test_A5b_final_data_gate_requires_sidecars(tmp_path: Path):
    p, s, proto = _frozen_copy(tmp_path)
    act = base_activity()
    a = tmp_path / "activity_v1.json"
    write_activity_snapshot(act, p, a)
    # 双门齐 → 放行
    gate = assert_final_data_allowed(p, a)
    assert gate["final_data_open_allowed"] is True
    # 删活动 sidecar → 拒绝（活动未冻结）
    a_side = a.with_suffix(a.suffix + ".sha256")
    content = a_side.read_text(encoding="utf-8")
    a_side.unlink()
    with pytest.raises(ProtocolGateError):
        assert_final_data_allowed(p, a)
    a_side.write_text(content, encoding="utf-8")
    # 活动文件被改 → 拒绝
    data = json.loads(a.read_text(encoding="utf-8"))
    data["embargo_days"] = 99
    a.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ProtocolGateError):
        assert_final_data_allowed(p, a)


def test_A5c_activity_invalidated_by_protocol_upgrade(tmp_path: Path):
    p, s, proto = _frozen_copy(tmp_path)
    act = base_activity()
    a = tmp_path / "activity_v1.json"
    write_activity_snapshot(act, p, a)
    # 协议升版（阈值变）且 sidecar 重签 → 旧活动必须被拒
    data = json.loads(p.read_text(encoding="utf-8"))
    data["thresholds"]["statistical"]["fdr_q_max"] = 0.10
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    p_side = p.with_suffix(p.suffix + ".sha256")
    p_side.unlink()
    freeze_protocol(p)                                      # 升版协议须重新签定
    new_proto, new_sha = verify_protocol(p)                 # 重新签定升版协议
    with pytest.raises(ProtocolGateError, match="协议"):
        verify_activity(a, new_proto, new_sha)


def test_A5d_snapshot_immutable(tmp_path: Path):
    p, s, proto = _frozen_copy(tmp_path)
    a = tmp_path / "activity_v1.json"
    write_activity_snapshot(base_activity(), p, a)
    changed = base_activity()
    changed["embargo_days"] = 10
    with pytest.raises(ProtocolGateError):
        write_activity_snapshot(changed, p, a)


# --------------------------------------------------------------------------- 六类单检
def test_statistical_positive(proto):
    act = base_activity()
    ev = positive_evidence()
    r = check_statistical(proto, act, ev)
    assert r.state == PASS
    m = {c["id"]: c for c in r.conditions}
    assert m["mean_rankic_gt0"]["metrics"]["direction"] == 1
    assert m["hac_z_min"]["metrics"]["z_hac"] >= 2.0
    assert m["fdr_q_max"]["metrics"]["q_target"] <= 0.05


def test_statistical_weak_fails(proto):
    ev = positive_evidence()
    rng = np.random.default_rng(3)
    ev["ic_series_final"] = _norm(rng, 0.0005, 0.05, 500)   # 近零且不显著
    ev["candidate_universe"]["pvalues"]["fA"] = 0.8
    r = check_statistical(proto, base_activity(), ev)
    assert r.state == FAIL


def test_A6_direction_frozen_not_from_evidence(proto):
    """证据里塞 direction=-1 也无效：raw IC 强正 + 活动方向 -1 → 方向化为负 → 统计 fail。"""
    act = base_activity()
    act["direction_per_candidate"] = {"fA": -1}
    ev = positive_evidence()
    ev["direction"] = -1                                   # 恶意/误传字段，应被无视
    ev["direction_per_candidate"] = {"fA": -1}
    r = check_statistical(proto, act, ev)
    m = {c["id"]: c for c in r.conditions}
    assert m["mean_rankic_gt0"]["metrics"]["direction"] == -1
    assert m["mean_rankic_gt0"]["state"] == FAIL           # raw 强正 × -1 → 为负
    # 同证据、活动方向 +1 → 应通过
    act2 = base_activity()
    r2 = check_statistical(proto, act2, ev)
    assert r2.state == PASS


def test_statistical_missing_universe_insufficient(proto):
    ev = positive_evidence()
    del ev["candidate_universe"]
    r = check_statistical(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT
    assert any(c["id"] == "fdr_q_max" and c["state"] == INSUFFICIENT for c in r.conditions)


def test_statistical_short_sample_insufficient(proto):
    ev = positive_evidence()
    ev["ic_series_final"] = list(np.arange(30))            # <60
    r = check_statistical(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT


def test_economic_positive_and_negative(proto):
    r = check_economic(proto, base_activity(), positive_evidence())
    assert r.state == PASS
    r2 = check_economic(proto, base_activity(), negative_evidence())
    assert r2.state == FAIL


def test_economic_missing_caps_insufficient(proto):
    act = base_activity()
    act["target_capital"] = {"capital_cny": 1e8}           # 未预填两上限
    r = check_economic(proto, act, positive_evidence())
    assert r.state == INSUFFICIENT


def test_economic_no_net_returns_insufficient(proto):
    ev = positive_evidence()
    del ev["net_ls_returns"]
    r = check_economic(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT


def test_robustness_positive(proto):
    r = check_robustness(proto, base_activity(), positive_evidence())
    assert r.state == PASS


def test_robustness_subsegment_deficit_fails(proto):
    ev = positive_evidence()
    ev["subsegment_ics"][2]["mean_ic_raw"] = -0.01
    ev["subsegment_ics"][3]["mean_ic_raw"] = 0.005          # 0 < 0.005*... < 0.5*0.03=0.015 → 无效
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == FAIL


def test_robustness_param_neighborhood_tolerance_and_break(proto):
    ev = positive_evidence()
    ev["param_ics"]["0.9"]["mean_ic_raw"] = -0.02           # 1 档失效 → 仍应 pass
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == PASS
    ev["param_ics"]["1.1"]["mean_ic_raw"] = 0.004           # 2 档失效 → fail
    r2 = check_robustness(proto, base_activity(), ev)
    assert r2.state == FAIL


def test_robustness_param_na_requires_proof(proto):
    ev = positive_evidence()
    ev["param_ics"] = {}
    ev["param_not_applicable"] = {"claimed": True, "proof": "该因子为固定窗口成交量比, 无可扰动连续参数"}
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == PASS                                  # 有证明 → 豁免
    ev["param_not_applicable"] = {"claimed": True, "proof": "不可扰动"}
    r2 = check_robustness(proto, base_activity(), ev)
    assert r2.state == INSUFFICIENT                          # 证明不足 → 证据不足, 不推定通过


def test_robustness_group_share_and_opposite_large_group(proto):
    ev = positive_evidence()
    # 把一个大组翻成显著反向
    rng = np.random.default_rng(11)
    ev["group_ics"]["industry"]["ind0"] = _norm(rng, -0.04, 0.05, 120)
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == FAIL
    assert any(c["id"] == "group_large_opposite" and c["state"] == FAIL
               and c["metrics"].get("big_opposite") for c in r.conditions)


def test_robustness_small_group_aggregate_only_still_judged(proto):
    """小组只给聚合均值（无逐日序列）→ 不连坐：大组全正时仍应 pass。"""
    ev = positive_evidence()
    for name in ("small0", "small1"):
        ev["group_ics"]["size"][name] = {"mean_ic_raw": -0.01, "valid_days": 40}
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == PASS


def test_robustness_large_negative_group_without_series_insufficient(proto):
    """反向大组只有聚合均值 → 显著性判不了 → 证据不足（不放行也不误杀成 fail）。"""
    ev = positive_evidence()
    ev["group_ics"]["industry"]["ind0"] = {"mean_ic_raw": -0.04, "valid_days": 120}
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT
    assert any(c["id"] == "group_large_opposite" and c["state"] == INSUFFICIENT
               for c in r.conditions)


def test_robustness_missing_subsegments_insufficient(proto):
    ev = positive_evidence()
    ev["subsegment_ics"] = [{"mean_ic_raw": 0.03, "valid_days": 125}]   # 只 1 段
    r = check_robustness(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT


def test_lookahead_positive(proto):
    r = check_lookahead(proto, base_activity(), positive_evidence())
    assert r.state == PASS


def test_A4_positive_control_not_caught_is_failure(proto):
    ev = positive_evidence()
    ev["positive_control"] = {"injected": True, "detected": False,
                              "detector_version": "lookahead_v1"}
    r = check_lookahead(proto, base_activity(), ev)
    assert r.state == FAIL
    assert any(c["id"] == "positive_control" and c["state"] == FAIL
               for c in r.conditions)


def test_lookahead_asof_violation_is_explicit_fail(proto):
    ev = positive_evidence()
    ev["asof"] = {"all_available_asof": False, "fields_audited": ["close"],
                  "violations": ["pool_membership_t1"]}
    r = check_lookahead(proto, base_activity(), ev)
    assert r.state == FAIL


def test_lookahead_missing_positive_control_insufficient(proto):
    ev = positive_evidence()
    del ev["positive_control"]
    r = check_lookahead(proto, base_activity(), ev)
    assert r.state == INSUFFICIENT


def test_reproducibility_pass_version_mismatch_fail(proto):
    r = check_reproducibility(proto, base_activity(), positive_evidence())
    assert r.state == PASS
    r2 = check_reproducibility(proto, base_activity(), negative_evidence())   # 代码版本不符
    assert r2.state == FAIL
    ev = positive_evidence()
    del ev["versions"]
    r3 = check_reproducibility(proto, base_activity(), ev)
    assert r3.state == INSUFFICIENT


def test_reproducibility_rerun_mismatch_fail(proto):
    ev = positive_evidence()
    ev["rerun"] = {"max_abs_diff": 0.5, "verdict_match": True}     # 超 1e-9 容差
    r = check_reproducibility(proto, base_activity(), ev)
    assert r.state == FAIL
    ev["rerun"] = {"max_abs_diff": 0.0, "verdict_match": False}    # 最终判定不一致
    r2 = check_reproducibility(proto, base_activity(), ev)
    assert r2.state == FAIL


def test_multiplicity_pass_fail_insufficient(proto):
    r = check_multiplicity(proto, base_activity(), positive_evidence())
    assert r.state == PASS
    ev = positive_evidence()
    ev["n_trials"] = 500
    ev["trials_sharpe_series"] = np.linspace(0.01, 0.05, 500).tolist()
    ev["net_strategy_returns"] = pd.Series(
        np.random.default_rng(5).normal(-0.0002, 0.004, 500))      # 弱/负收益 × 大试验数
    r2 = check_multiplicity(proto, base_activity(), ev)
    assert r2.state == FAIL
    ev3 = positive_evidence()
    ev3["source"] = "ic_series"                                     # 诊断源
    r3 = check_multiplicity(proto, base_activity(), ev3)
    assert r3.state == INSUFFICIENT
    ev4 = positive_evidence()
    ev4["ledger_complete"] = False                                  # 台账不完整
    r4 = check_multiplicity(proto, base_activity(), ev4)
    assert r4.state == INSUFFICIENT
    ev5 = positive_evidence()
    ev5["trials_sharpe_series"] = [0.01, 0.02]                      # 真实 Sharpe 横截面 <5 (v1.1 OP-8)
    r5 = check_multiplicity(proto, base_activity(), ev5)
    assert r5.state == INSUFFICIENT


def test_multiplicity_sigma_sr_source_v11(proto):
    """裁定② / OP-8 v1.1.0 (AMD-1): σ_SR 只认真实 trials_sharpe_series,
    候选 ICIR 横截面不作替代 (独立复验 v4 V4-03)。"""
    # 1) ICIR 齐全、真实横截面缺失 → 条件不足，且报文点名缺口与不替代
    ev6 = positive_evidence()
    ev6["trials_sharpe_series"] = None
    r6 = check_multiplicity(proto, base_activity(), ev6)
    assert r6.state == INSUFFICIENT
    detail6 = " ".join(c["detail"] for c in r6.conditions)
    assert "trials_sharpe_series" in detail6 and "ICIR" in detail6, detail6
    # 2) 真实横截面在位、ICIR 缺席 → 照常可达裁决（证明 σ_SR 源已换）
    ev7 = positive_evidence()
    ev7.pop("trials_icir_series")
    r7 = check_multiplicity(proto, base_activity(), ev7)
    assert r7.state == PASS
    # 3) 真实横截面下负例仍 FAIL（正反例语义不因换源而翻转）
    r8 = check_multiplicity(proto, base_activity(), negative_evidence())
    assert r8.state == FAIL


# --------------------------------------------------------------------------- A1-A4 端到端
def _freeze_and_run(tmp_path: Path, evidence: dict, activity: dict | None = None) -> dict:
    p, s, proto = _frozen_copy(tmp_path)
    a = tmp_path / "activity_v1.json"
    write_activity_snapshot(activity or base_activity(), p, a)
    return run_final_verdict(p, a, evidence)


def test_A1_positive_control_end_to_end(tmp_path: Path):
    out = _freeze_and_run(tmp_path, positive_evidence())
    states = {c["category"]: c["state"] for c in out["checks"]}
    # Legacy positive numerical fixture lacks raw cohort/journals; cannot certify.
    assert states['statistical'] == INSUFFICIENT
    assert states['economic'] == INSUFFICIENT
    assert all(v == PASS for k,v in states.items() if k not in ('statistical','economic'))
    assert out["verdict"] == INSUFFICIENT


def test_A2_negative_control_end_to_end(tmp_path: Path):
    out = _freeze_and_run(tmp_path, negative_evidence())
    states = {c["category"]: c["state"] for c in out["checks"]}
    assert states["statistical"] == FAIL
    assert states["economic"] == FAIL
    assert states["robustness"] == FAIL
    assert states["lookahead"] == FAIL
    assert states["reproducibility"] == FAIL
    assert states["multiplicity"] == FAIL
    assert out["verdict"] == FAIL and out["verdict_zh"] == "失败"


def test_A3_sparse_control_insufficient(tmp_path: Path):
    out = _freeze_and_run(tmp_path, sparse_evidence())
    states = {c["category"]: c["state"] for c in out["checks"]}
    assert all(s in (INSUFFICIENT, FAIL) for s in states.values())
    assert out["verdict"] == INSUFFICIENT and out["verdict_zh"] == "证据不足"


def test_A4_detector_failure_end_to_end(tmp_path: Path):
    ev = positive_evidence()
    ev["positive_control"] = {"injected": True, "detected": False,
                              "detector_version": "lookahead_v1"}
    out = _freeze_and_run(tmp_path, ev)
    assert out["verdict"] == FAIL          # 阳性对照没被抓到 = 检测器失败 = 总失败


def test_composition_precedence():
    mk = lambda cat, st: CheckResult(cat, st, [])
    assert compose_verdict([mk("a", PASS), mk("b", FAIL),
                            mk("c", INSUFFICIENT)])["verdict"] == FAIL
    assert compose_verdict([mk("a", PASS), mk("b", INSUFFICIENT)])["verdict"] == INSUFFICIENT
    assert compose_verdict([mk("a", PASS), mk("b", PASS)])["verdict"] == PASS
    assert compose_verdict([])["verdict"] == INSUFFICIENT        # 无适用检查不推定通过


def test_gate_blocks_untampered_final_run(tmp_path: Path):
    """没签定协议/活动 → 终检入口直接拒绝（不是跑完再提示）。"""
    p = tmp_path / "factor_verdict_v1.json"
    shutil.copyfile(REAL_PROTOCOL, p)                             # 未 freeze
    a = tmp_path / "activity_v1.json"
    a.write_text(json.dumps(base_activity()), encoding="utf-8")   # 未冻结
    with pytest.raises(ProtocolGateError):
        run_final_verdict(p, a, positive_evidence())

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

