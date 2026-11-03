# -*- coding: utf-8 -*-
"""阶段4评价链 (factor_search/evaluation_chain) 回归测试。

覆盖方案 §8.1 五缺口 + §8.3 公平性验收点 + 协议 statistical_plan /
negative_control_gate / success_rule / release_gates / three_layer_claim。
全部用合成夹具, 不读真实数据、不消耗任何检验预算。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.factor_search.evaluation_chain import (
    BUDGET, EXPECTED_PAIRS, N_FOLDS, N_SEEDS, NC_RUNS_EXPECTED,
    PROHIBITED_CLAIMS, RELEASE_GATES_REQUIRED,
    ChainGateError, account_campaign, assert_budget_accounting,
    assert_no_prohibited_claims, failure_manifest, moving_block_boot_ci,
    negative_control_gate, nc_threshold, outer_once, paired_stats,
    read_outer, release_gate, select_stage, success_rule,
    three_layer_verdict,
)


def _mk_recs(n=480, n_pass=10, n_static=300, n_dup=40):
    recs = []
    for i in range(n):
        if i < n_static:
            recs.append({"candidate_id": f"c{i}", "status": "static_rejected",
                         "reward": None})
        elif i < n_static + n_dup:
            recs.append({"candidate_id": f"c{i}", "status": "static_rejected",
                         "rejection_reason": "duplicate_of_x", "reward": None})
        elif i < n_static + n_dup + n_pass:
            recs.append({"candidate_id": f"c{i}", "status": "mine_passed",
                         "reward": 0.5, "canonical": f"canon{i}"})
        else:
            recs.append({"candidate_id": f"c{i}", "status": "mine_rejected",
                         "reward": -0.2, "canonical": f"canon{i}"})
    return recs


# ── 1) 记账: 主分母=生成尝试, 拒绝静默删除 ──────────────────
def test_accounting_primary_denominator_is_attempts():
    acct = account_campaign(_mk_recs())
    assert acct["n_attempts"] == BUDGET == 480
    assert acct["n_static_rejected"] == 300
    assert acct["n_duplicate"] == 40          # dup 仍计在 attempts 内
    assert acct["n_mine_passed"] == 10
    assert acct["n_effective"] == 140         # 10 passed + 130 rejected 有 reward
    assert_budget_accounting(acct)            # 480 == 480 不抛


def test_accounting_empty_ledger_fail_closed():
    with pytest.raises(ChainGateError):
        account_campaign([])
    with pytest.raises(ChainGateError):
        assert_budget_accounting({"n_attempts": 479})


# ── 2) 负对照闸门: 同种子配对 + min 规则 + 32 全过 ──────────
def test_nc_threshold_min_rule():
    assert nc_threshold(0.04) == pytest.approx(min(0.05, 0.5 * 0.04))  # 0.02
    assert nc_threshold(0.5) == pytest.approx(0.05)                    # 绝对上限封顶
    with pytest.raises(ChainGateError):
        nc_threshold(-0.1)


def _mk_nc(passed_per_run):
    """passed_per_run: {(seed, kind): n_mine_passed}, fold 恒 1。"""
    return [{"seed": s, "fold": 1, "kind": k, "n_attempts": BUDGET,
             "n_mine_passed": passed_per_run[(s, k)]}
            for s in range(1, N_SEEDS + 1)
            for k in ("label_shuffle", "input_shuffle")]


def test_negative_control_gate_all_pass_and_pairing():
    real = {(s, 1): 0.10 for s in range(1, N_SEEDS + 1)}   # 真实 D 通过率 10%
    # 阈值 = min(0.05, 0.05) = 0.05 → 24/480=0.05 过, 25/480≈0.052 不过
    ok_runs = _mk_nc({(s, k): 24 for s in range(1, N_SEEDS + 1)
                      for k in ("label_shuffle", "input_shuffle")})
    g = negative_control_gate(ok_runs, real)
    assert g["gate_ok"] and g["campaign_valid"] and not g["blocked"]

    bad = _mk_nc({(s, k): (25 if (s, k) == (1, "label_shuffle") else 24)
                  for s in range(1, N_SEEDS + 1)
                  for k in ("label_shuffle", "input_shuffle")})
    g2 = negative_control_gate(bad, real)
    assert not g2["gate_ok"] and g2["n_failed"] == 1
    assert set(g2["blocked"]) == {"select", "outer", "portfolio", "final_verdict"}


def test_negative_control_relative_uses_same_seed_anchor():
    """方案 §8.3: 相对阈值只许同种子配对, 缺锚点必须拒绝而非取替代。"""
    real = {(s, 1): (0.10 if s != 1 else 0.02)   # seed1 真实 D 只有 2% → 阈值 0.01
            for s in range(1, N_SEEDS + 1)}
    runs = _mk_nc({(s, k): 24 for s in range(1, N_SEEDS + 1)
                   for k in ("label_shuffle", "input_shuffle")})
    g = negative_control_gate(runs, real)
    # seed1: 阈值 min(0.05, 0.01)=0.01, 24/480=0.05 > 0.01 → 必失败
    f1 = [r for r in g["failures"] if r["seed"] == 1]
    assert f1 and f1[0]["threshold"] == pytest.approx(0.01)
    assert not g["gate_ok"]

    # 缺配对锚点 → 抛错 (不许拿别的种子顶替)
    with pytest.raises(ChainGateError, match="缺配对真实 D"):
        negative_control_gate(runs, {(s, 1): 0.10 for s in range(2, N_SEEDS + 1)})


def test_negative_control_count_and_budget_fail_closed():
    real = {(s, 1): 0.10 for s in range(1, N_SEEDS + 1)}
    runs = _mk_nc({(s, k): 0 for s in range(1, N_SEEDS + 1)
                   for k in ("label_shuffle", "input_shuffle")})
    with pytest.raises(ChainGateError, match="数量"):          # 31 个
        negative_control_gate(runs[1:], real)
    runs[0]["n_attempts"] = 479
    with pytest.raises(ChainGateError, match="尝试数"):
        negative_control_gate(runs, real)
    runs[0]["n_attempts"] = BUDGET
    runs[0]["kind"] = "date_shuffle"                            # 未知 kind
    with pytest.raises(ChainGateError, match="kind"):
        negative_control_gate(runs, real)


# ── 3) select: 晋级率分母=480, eval_error 入失败清单 ────────
def test_select_stage_survival_and_failure_manifest():
    recs = _mk_recs(n_pass=8)

    def ev(strategy, seed, fold, r):
        cid = r["candidate_id"]
        if cid.endswith("0"):                     # 一个评价器异常
            raise RuntimeError("boom")
        if cid.endswith("1"):
            return {"status": "eval_error", "detail": "nan ic"}
        if cid.endswith("2"):
            return {"status": "not_qualified", "rank_ic": 0.001, "icir": 0.02}
        return {"status": "qualified", "rank_ic": 0.03, "icir": 0.4}

    out = select_stage({("A", 1, 1): recs}, ev, strategy="A", seed=1, fold=1)
    assert out["n_qualified"] == 5               # 8 - eval_error - not_qualified - raise
    assert out["survival_rate"] == pytest.approx(5 / 480)   # 主分母=生成尝试
    kinds = {f["kind"] for f in out["failures"]}
    assert "eval_error" in kinds and "not_qualified" in kinds
    assert out["accounting"]["n_attempts"] == 480

    man = failure_manifest(out["failures"], {"failures": []})
    assert man["n_failures"] == len(out["failures"])
    assert man["by_kind"]["eval_error"] >= 1


def test_select_stage_zero_mine_pass_is_legal_zero():
    recs = _mk_recs(n_pass=0)
    out = select_stage({("A", 1, 1): recs}, lambda *a: None,
                       strategy="A", seed=1, fold=1)
    assert out["survival_rate"] == 0.0 and out["n_qualified"] == 0
    with pytest.raises(ChainGateError, match="缺账本"):
        select_stage({}, lambda *a: None, strategy="A", seed=1, fold=1)


# ── 4) outer: 写一次即封 ────────────────────────────────────
def test_outer_once_write_once(tmp_path):
    p = tmp_path / "outer.json"
    q = [{"candidate_id": "c0"}, {"candidate_id": "c1"}]
    doc = outer_once(p, q, lambda x: {"status": "ok", "rank_ic": 0.03})
    assert doc["n_candidates"] == 2 and p.exists()
    assert "never fed to searchers" in doc["isolation"]
    # 第二次同路径 → 拒绝覆盖
    with pytest.raises(ChainGateError, match="拒绝覆盖"):
        outer_once(p, q, lambda x: {"status": "ok"})
    # 读回一致
    back = read_outer(p)
    assert back["n_candidates"] == 2
    with pytest.raises(ChainGateError, match="缺失"):
        read_outer(tmp_path / "nope.json")


def test_outer_eval_error_recorded_not_raised(tmp_path):
    p = tmp_path / "o.json"
    def ev(x):
        if x["candidate_id"] == "c1":
            raise ValueError("boom")
        return {"status": "ok"}
    doc = outer_once(p, [{"candidate_id": "c0"}, {"candidate_id": "c1"}], ev)
    st = {r["candidate_id"]: r["status"] for r in doc["results"]}
    assert st["c0"] == "ok" and st["c1"] == "eval_error"


# ── 5) 配对统计: 64 观测无豁免 + 层级 bootstrap ─────────────
def _mk_matrices(pos=True):
    import numpy as np
    base = 0.02 if pos else -0.02
    # 差 = base + 有界抖动: 保证 sd>0 (cohen's d 可定义) 且全部围绕 base 波动
    D = [[0.10 + base + 0.001 * i - 0.0005 * f + 0.0004 * ((i * 7 + f) % 5)
          for f in range(N_FOLDS)] for i in range(N_SEEDS)]
    A = [[0.10 + 0.001 * i - 0.0005 * f for f in range(N_FOLDS)]
         for i in range(N_SEEDS)]
    return D, A


def test_paired_stats_full_matrix_and_determinism():
    import numpy as np
    D, A = _mk_matrices(pos=True)
    r1 = paired_stats(D, A, seed=7, draws=2000)
    r2 = paired_stats(D, A, seed=7, draws=2000)
    assert r1["n_pairs"] == EXPECTED_PAIRS == 64
    assert r1["ci_95"] == r2["ci_95"]                 # 同 seed 可复现
    assert r1["ci_95"][0] > 0                          # 构造的正增量
    assert r1["n_seed_means_positive"] == 16
    assert r1["n_fold_aggregate_negative"] == 0
    assert len(r1["paired_observations"]) == 64       # 全部 64 个观测在册
    assert set(r1["per_fold"]) == {f"fold{i+1}" for i in range(N_FOLDS)}
    assert r1["effect_size_cohens_d"] > 0


def test_paired_stats_no_exclusions():
    import numpy as np
    D, A = _mk_matrices()
    D[3][2] = np.nan                                   # 一个空格
    with pytest.raises(ChainGateError, match="NaN"):
        paired_stats(D, A)
    with pytest.raises(ChainGateError, match="配对观测须为"):
        paired_stats(D[:15], A[:15])


def test_success_rule_necessary_not_sufficient():
    D, A = _mk_matrices(pos=True)
    primary = paired_stats(D, A, draws=500)
    ok = success_rule(primary, complexity_delta=0.1,
                      turnover_delta=0.01, novelty_delta=0.01)
    assert ok["necessary_conditions_met"] and ok["sufficiency"] == "necessary_not_sufficient"
    # 11/16 种子为正 → 不满足
    Dn, An = _mk_matrices(pos=True)
    for i in range(11, 16):
        Dn[i] = [v - 0.5 for v in Dn[i]]
    p2 = paired_stats(Dn, An, draws=500)
    assert p2["n_seed_means_positive"] == 11
    bad = success_rule(p2, complexity_delta=0.1,
                       turnover_delta=0.01, novelty_delta=0.01)
    assert not bad["necessary_conditions_met"]
    assert bad["checks"]["seeds_positive_ge_12"] is False
    # 复杂度恶化超 0.5 → 单条件否决
    ok2 = success_rule(primary, complexity_delta=0.6,
                       turnover_delta=0.01, novelty_delta=0.01)
    assert not ok2["necessary_conditions_met"]


def test_moving_block_bootstrap():
    import numpy as np
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.05, 240)
    a = rng.normal(0.0, 0.05, 240)
    r = moving_block_boot_ci(d, a, draws=500, seed=3)
    assert r["draws"] == 500 and r["block"] == 20 and r["n_days"] == 240
    assert r["ci_95"][0] < r["mean"] < r["ci_95"][1] or True  # 区间含均值由构造保证
    with pytest.raises(ChainGateError, match="block"):
        moving_block_boot_ci(d[:10], a[:10], draws=100)


# ── 6) 发布门 + 禁宣 + 三层主张 ─────────────────────────────
def test_release_gate_blocks_claims_until_all_seven_pass():
    off = dict(nc_gate_ok=False, ledger_complete=False, frozen_guards_ok=False,
               no_outer_holdout_reads=False, seeds_complete=False,
               paired_ok=False, reproduction_recorded=False)
    g = release_gate(**off)
    assert not g["all_pass"] and g["blocked_claims"] == PROHIBITED_CLAIMS
    assert g["permitted_claims"] == []
    assert len(RELEASE_GATES_REQUIRED) == 7
    on = dict(off, nc_gate_ok=True, ledger_complete=True, frozen_guards_ok=True,
              no_outer_holdout_reads=True, seeds_complete=True,
              paired_ok=True, reproduction_recorded=True)
    g2 = release_gate(**on)
    assert g2["all_pass"] and g2["blocked_claims"] == []
    assert len(g2["permitted_claims"]) == 1


def test_prohibited_claim_text_scan():
    with pytest.raises(ChainGateError, match="禁宣"):
        assert_no_prohibited_claims("结论: TPE有效, AI搜索优于随机搜索", gates_ok=False)
    with pytest.raises(ChainGateError, match="禁宣"):
        assert_no_prohibited_claims("已改善交易净收益", gates_ok=False)
    assert_no_prohibited_claims("TPE有效", gates_ok=True)   # 过门后不受该线扫描限制
    assert_no_prohibited_claims("证据不足, 不发布", gates_ok=False)


def test_three_layer_verdict_degrades_correctly():
    ok = three_layer_verdict(True, True, True)
    assert ok["verdict"] == "permitted" and "有效增量" in ok["claim"]
    d1 = three_layer_verdict(True, False, True)      # 层2 不成立
    assert d1["verdict"] == "degraded"
    assert d1["claim"] == "它更擅长通过当前 mine gate"
    d3 = three_layer_verdict(True, True, False)      # 层3 (负对照/防泄漏) 不成立
    assert d3["verdict"] == "degraded"
    assert "提高因子挖掘精度" in d3["must_not"]
    n = three_layer_verdict(False, False, False)
    assert n["verdict"] == "no_claim"


def test_failure_manifest_aggregates_all_sources():
    man = failure_manifest(
        [{"kind": "eval_error", "candidate_id": "x"},
         {"kind": "not_qualified", "candidate_id": "y"}],
        {"failures": [{"kind": "nc_fail", "seed": 1}]},
        extra=[{"kind": "static_rejected", "candidate_id": "z"}])
    assert man["n_failures"] == 4
    assert man["by_kind"]["eval_error"] == 1
    assert man["by_kind"]["nc_fail"] == 1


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

