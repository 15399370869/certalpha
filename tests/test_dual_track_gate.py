# -*- coding: utf-8 -*-
"""07 双轨门禁回归(2026-10-17 裁定照准的四要点之 07).

覆盖面(对裁定 §4 逐条):
  A 注册表: 追加式+哈希链(篡改可检)、系统赋时(调用方指定时间=拒)、重复 hyp_id=拒
  B 探索轨: 预算/已看区间缺一不可登记; 入口时序(晚于登记=RETROSPECTIVE 拒);
           探索许可不授予确证/入池资格
  C 确证合同: 14 字段逐个缺失→冻结被拒; 指纹 4 子键缺一不可; 幂等冻结;
           不同内容=新版本(旧字节不回写)
  D 确证入口: 未登记/未冻结/未钉合同哈希/引用旧版/现场指纹不符/执行前未冻结
           → GateBlocked(fail-closed, 机器可读拒绝码)
  E 池侧晋升: 无合同→不得入正式池; 合同+入口+指纹全绿→可入;
           缺入口留痕→拒; 探索轨合同→拒(不得洗成确证)
  F 真实注册表: 主工程 certalpha_runs/hyp_registry.jsonl 落地且回读链完整
旧实现无本门禁: B/C/D/E 各拒绝路径均无从谈起(判红), E1 无合同直接入池(判红).
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from certalpha import dual_track as dt  # noqa: E402
from certalpha.pool import FactorPool  # noqa: E402
from certalpha.spec import FactorSpec, LabelSpec  # noqa: E402

# ---- 一份完整 14 字段合同(演示值, 指纹取现场 live —— 同进程内冻结/校验自洽) ----
def _full_contract(run_id="RUN-DEMO-001", seed=42):
    return {
        "hypothesis": "21日动量截面延续",
        "expected_sign": "+1",
        "expression": "rank(close / delay(close, 21) - 1)",
        "canonical_expression": "rank(close/delay(close,21)-1)",
        "universe": "CSI500 全成分(历史逐日)",
        "sample_window": {"start": "2015-01-01", "end": "2023-08-31",
                          "folds": "12 折, 按月滚动, purge=5, embargo=1"},
        "data_version": "csmar_v1_20261021",
        "label_definition": "next_5d_ret_rank(horizon=5, purge=5, embargo=1)",
        "preprocessing": "去极值MAD3 + zscore(训练段拟合) + 行业市值中性化",
        "cost_tradability": {"one_side": 0.00155, "slippage": "停牌/涨跌停不可成交",
                             "delist_rule": "退市日按最后可成交价清算"},
        "metrics_thresholds": {"dsr": 0.95, "wf_icir": 0.3, "pbo": 0.5},
        "failure_criteria": ["wf_icir_fail", "dsr_fail", "pbo_fail",
                             "lookahead_fail", "insufficient_trials", "regime_changed"],
        "fingerprints": dt.live_fingerprints() | {"config_sha256": "cfg_" + "0" * 56,
                                                  "protocol_sha256": "proto_" + "0" * 56,
                                                  "input_sha256": "in_" + "0" * 56},
        "allowed_manual_ops": ["无(禁止人工挑选/方向翻转/阈值改写)"],
        "run_id": run_id,
        "random_seed": seed,
    }


def _iso(dt_obj):
    return dt_obj.isoformat(timespec="seconds")


class TestRegistry(unittest.TestCase):
    """A 组: 追加式注册表与哈希链."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dt-reg-")
        self.reg = str(Path(self.tmp) / "hyp_registry.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a1_register_exploratory_ok(self):
        ev = dt.register_hypothesis(
            {"title": "T", "hypothesis": "H", "exploration_budget": {"max_trials": 200},
             "viewed_windows": ["2020-01-01/2021-12-31"]},
            track="exploratory", registry_path=self.reg)
        self.assertEqual(ev["kind"], "register")
        self.assertEqual(ev["track"], "exploratory")
        self.assertEqual(ev["seq"], 1)
        self.assertEqual(len(ev["record_sha256"]), 64)
        self.assertTrue(ev["registered_at"])          # 系统赋时存在
        back = dt.validate_registry(self.reg)
        self.assertTrue(back["ok"], back["issues"])   # 07① 回读链校验

    def test_a2_missing_budget_or_windows_rejected(self):
        for bad in ({"title": "T", "hypothesis": "H", "viewed_windows": ["w"]},
                    {"title": "T", "hypothesis": "H",
                     "exploration_budget": {"max_trials": 10}},
                    {"title": "T", "hypothesis": "H",
                     "exploration_budget": {}, "viewed_windows": []}):
            with self.assertRaises(ValueError):
                dt.register_hypothesis(bad, track="exploratory",
                                       registry_path=self.reg)

    def test_a3_duplicate_hyp_id_rejected(self):
        card = {"title": "T", "hypothesis": "H", "expected_output": "O"}
        dt.register_hypothesis(card, track="confirm", registry_path=self.reg,
                               hyp_id="HYP-X")
        with self.assertRaises(ValueError):
            dt.register_hypothesis(card, track="confirm", registry_path=self.reg,
                                   hyp_id="HYP-X")

    def test_a4_tamper_detected_by_chain(self):
        dt.register_hypothesis({"title": "T", "hypothesis": "H", "expected_output": "O"},
                               track="confirm", registry_path=self.reg, hyp_id="H1")
        dt.freeze_contract("H1", _full_contract(), registry_path=self.reg)
        # 篡改拷贝(不动原件): 把 contract 里的股票池偷改
        tampered = str(Path(self.tmp) / "tampered.jsonl")
        txt = Path(self.reg).read_text(encoding="utf-8")
        Path(tampered).write_text(txt.replace("CSI500", "CSI1000"),
                                  encoding="utf-8", newline="\n")
        back = dt.validate_registry(tampered)
        self.assertFalse(back["ok"])
        self.assertTrue(any("record_sha256" in s for s in back["issues"]),
                        back["issues"])
        # 原件仍完整
        self.assertTrue(dt.validate_registry(self.reg)["ok"])

    def test_a5_forged_time_fields_rejected(self):
        for k in ("created_at", "registered_at", "started_at"):
            card = {"title": "T", "hypothesis": "H", "expected_output": "O",
                    k: "2015-01-01T00:00:00"}
            with self.assertRaises(ValueError):
                dt.register_hypothesis(card, track="confirm",
                                       registry_path=self.reg)


class TestExploratoryTrack(unittest.TestCase):
    """B 组: 探索轨入口."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dt-exp-")
        self.reg = str(Path(self.tmp) / "hyp_registry.jsonl")
        self.ev = dt.register_hypothesis(
            {"title": "探索", "hypothesis": "H", "exploration_budget": {"max_trials": 100},
             "viewed_windows": ["2020-01-01/2021-12-31"]},
            track="exploratory", registry_path=self.reg, hyp_id="EXP-1")
        self.t_reg = dt._parse_ts(self.ev["registered_at"])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_b1_entry_pass_and_marked_exploratory(self):
        permit = dt.assert_run_entry(
            run_id="r1", started_at=_iso(self.t_reg + timedelta(seconds=10)),
            track="exploratory", hyp_id="EXP-1", registry_path=self.reg)
        self.assertTrue(permit["exploratory"])
        self.assertEqual(permit["track"], "exploratory")
        back = dt.validate_registry(self.reg)          # entry 已追加留痕
        kinds = [json.loads(l)["kind"] for l in
                 Path(self.reg).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(kinds, ["register", "entry"])
        self.assertTrue(back["ok"])

    def test_b2_entry_retrospective_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(
                run_id="r2", started_at=_iso(self.t_reg - timedelta(seconds=10)),
                track="exploratory", hyp_id="EXP-1", registry_path=self.reg)
        self.assertEqual(cm.exception.code, "retrospective")

    def test_b3_entry_unknown_hyp_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="r3", started_at=_iso(self.t_reg + timedelta(seconds=10)),
                                track="exploratory", hyp_id="NOPE",
                                registry_path=self.reg)
        self.assertEqual(cm.exception.code, "not_registered")

    def test_b4_confirm_entry_on_exploratory_hyp_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="r4", started_at=_iso(self.t_reg + timedelta(seconds=10)),
                                track="confirm", hyp_id="EXP-1",
                                contract_sha256="x" * 64, registry_path=self.reg)
        self.assertEqual(cm.exception.code, "not_confirm_track")

    def test_b5_exploratory_cannot_promote_to_pool(self):
        ok, why = dt.promotion_gate(hyp_id="EXP-1", contract_sha256="x" * 64,
                                    registry_path=self.reg,
                                    live_fingerprints_={"code_sha256": "fake"})
        self.assertFalse(ok)
        self.assertEqual(why, "confirm_gate:not_confirm_track")


class TestConfirmContract(unittest.TestCase):
    """C 组: 14 字段冻结合同."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dt-frz-")
        self.reg = str(Path(self.tmp) / "hyp_registry.jsonl")
        dt.register_hypothesis({"title": "确证", "hypothesis": "H",
                                "expected_output": "入池或按失败判据淘汰"},
                               track="confirm", registry_path=self.reg, hyp_id="C-1")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_c1_freeze_full_contract_ok(self):
        c = _full_contract()
        ev = dt.freeze_contract("C-1", c, registry_path=self.reg)
        self.assertEqual(ev["kind"], "freeze")
        self.assertEqual(ev["contract_version"], 1)
        self.assertEqual(ev["contract_sha256"], dt.contract_sha256(c))
        self.assertTrue(dt.validate_registry(self.reg)["ok"])

    def test_c2_each_of_15_required_fields_missing_rejected(self):
        base = _full_contract()
        for key in dt.CONFIRM_REQUIRED:                # 15 键逐一剔除
            bad = {k: v for k, v in base.items() if k != key}
            with self.assertRaises(ValueError) as cm:
                dt.freeze_contract("C-1", bad, registry_path=self.reg)
            self.assertIn(key, str(cm.exception))

    def test_c3_fingerprint_subkey_missing_rejected(self):
        for key in dt.FINGERPRINT_KEYS:                # 4 子键逐一剔除
            bad = _full_contract()
            bad["fingerprints"] = {k: v for k, v in bad["fingerprints"].items()
                                   if k != key}
            with self.assertRaises(ValueError) as cm:
                dt.freeze_contract("C-1", bad, registry_path=self.reg)
            self.assertIn(f"fingerprints.{key}", str(cm.exception))

    def test_c4_freeze_on_exploratory_track_rejected(self):
        dt.register_hypothesis(
            {"title": "e", "hypothesis": "H", "exploration_budget": {"max_trials": 1},
             "viewed_windows": ["w"]},
            track="exploratory", registry_path=self.reg, hyp_id="E-9")
        with self.assertRaises(ValueError):
            dt.freeze_contract("E-9", _full_contract(), registry_path=self.reg)

    def test_c5_freeze_unregistered_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.freeze_contract("GHOST", _full_contract(), registry_path=self.reg)
        self.assertEqual(cm.exception.code, "not_registered")

    def test_c6_refreeze_same_content_idempotent(self):
        c = _full_contract()
        e1 = dt.freeze_contract("C-1", c, registry_path=self.reg)
        e2 = dt.freeze_contract("C-1", c, registry_path=self.reg)
        self.assertEqual(e1["seq"], e2["seq"])          # 未重复追加

    def test_c7_new_content_new_version_old_bytes_untouched(self):
        c1 = _full_contract(seed=42)
        dt.freeze_contract("C-1", c1, registry_path=self.reg)
        before = Path(self.reg).read_bytes()
        c2 = _full_contract(seed=43)                    # 改规则 = 新合同
        e2 = dt.freeze_contract("C-1", c2, registry_path=self.reg)
        after = Path(self.reg).read_bytes()
        self.assertTrue(after.startswith(before))       # 旧字节逐位不变
        self.assertEqual(e2["contract_version"], 2)
        # 旧哈希仍在线上留痕(不回写), 新哈希独立
        line1 = json.loads(before.decode("utf-8").splitlines()[-1])
        self.assertEqual(line1["contract_sha256"], dt.contract_sha256(c1))


class TestConfirmEntry(unittest.TestCase):
    """D 组: 确证入口拒绝路径."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dt-entry-")
        self.reg = str(Path(self.tmp) / "hyp_registry.jsonl")
        dt.register_hypothesis({"title": "确证", "hypothesis": "H",
                                "expected_output": "E"}, track="confirm",
                               registry_path=self.reg, hyp_id="C-1")
        self.freeze = dt.freeze_contract("C-1", _full_contract(), registry_path=self.reg)
        self.t_frozen = dt._parse_ts(self.freeze["registered_at"])
        self.sha = self.freeze["contract_sha256"]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_d1_entry_pass(self):
        started = _iso(self.t_frozen + timedelta(seconds=30))
        permit = dt.assert_run_entry(
            run_id="R1", started_at=started, track="confirm", hyp_id="C-1",
            contract_sha256=self.sha, registry_path=self.reg)
        self.assertFalse(permit["exploratory"])
        self.assertEqual(permit["contract_version"], 1)
        kinds = [json.loads(l)["kind"] for l in
                 Path(self.reg).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(kinds, ["register", "freeze", "entry"])

    def test_d2_entry_before_freeze_retrospective(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(
                run_id="R2", started_at=_iso(self.t_frozen - timedelta(seconds=5)),
                track="confirm", hyp_id="C-1", contract_sha256=self.sha,
                registry_path=self.reg)
        self.assertEqual(cm.exception.code, "retrospective")

    def test_d3_entry_without_cited_contract_hash_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="R3", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                                track="confirm", hyp_id="C-1",
                                contract_sha256=None, registry_path=self.reg)
        self.assertEqual(cm.exception.code, "no_contract_cited")

    def test_d4_entry_unknown_contract_hash_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="R4", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                                track="confirm", hyp_id="C-1",
                                contract_sha256="f" * 64, registry_path=self.reg)
        self.assertEqual(cm.exception.code, "unknown_contract")

    def test_d5_entry_superseded_contract_rejected_new_ok(self):
        e2 = dt.freeze_contract("C-1", _full_contract(seed=7),
                                registry_path=self.reg)  # v2 取代
        started = _iso(dt._parse_ts(e2["registered_at"]) + timedelta(seconds=5))
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="R5a", started_at=started, track="confirm",
                                hyp_id="C-1", contract_sha256=self.sha,
                                registry_path=self.reg)  # 仍引用 v1
        self.assertEqual(cm.exception.code, "contract_superseded")
        permit = dt.assert_run_entry(run_id="R5b", started_at=started,
                                     track="confirm", hyp_id="C-1",
                                     contract_sha256=e2["contract_sha256"],
                                     registry_path=self.reg)   # 钉 v2 + 新 run ID
        self.assertEqual(permit["contract_version"], 2)

    def test_d6_fingerprint_mismatch_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(
                run_id="R6", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                track="confirm", hyp_id="C-1", contract_sha256=self.sha,
                live_fingerprints_={"code_sha256": "0" * 64},
                registry_path=self.reg)                  # 现场≠合同
        self.assertEqual(cm.exception.code, "fingerprint_mismatch")

    def test_d7_entry_unknown_hyp_rejected(self):
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="R7", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                                track="confirm", hyp_id="NOPE",
                                contract_sha256=self.sha, registry_path=self.reg)
        self.assertEqual(cm.exception.code, "not_registered")

    def test_d8_entry_unfrozen_rejected(self):
        dt.register_hypothesis({"title": "d", "hypothesis": "H",
                                "expected_output": "E"}, track="confirm",
                               registry_path=self.reg, hyp_id="C-2")
        with self.assertRaises(dt.GateBlocked) as cm:
            dt.assert_run_entry(run_id="R8", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                                track="confirm", hyp_id="C-2",
                                contract_sha256="a" * 64, registry_path=self.reg)
        self.assertEqual(cm.exception.code, "not_frozen")

    def test_d9_blank_run_id_rejected(self):
        with self.assertRaises(ValueError):
            dt.assert_run_entry(run_id=" ", started_at=_iso(self.t_frozen + timedelta(seconds=5)),
                                track="confirm", hyp_id="C-1",
                                contract_sha256=self.sha, registry_path=self.reg)


def _demo_spec(hyp_id=None, sha=None, factor_id="dt_001"):
    return FactorSpec(factor_id=factor_id, hypothesis="AR动量",
                      economic_rationale="演示",
                      expression="rank(close / delay(close, 21) - 1)",
                      params={"window": 21}, label=LabelSpec(horizon=5),
                      lookahead_checked=True, verdict="passed",
                      hyp_id=hyp_id, contract_sha256=sha)


class TestPoolPromotion(unittest.TestCase):
    """E 组: 池侧晋升门禁(入池=晋升确证证据)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dt-pool-")
        self.reg = str(Path(self.tmp) / "hyp_registry.jsonl")
        self.ic = pd.Series(range(60), index=pd.date_range("2024-01-01", periods=60),
                            dtype=float)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _full_chain(self, hyp_id="C-1", run_id="RUN-E"):
        dt.register_hypothesis({"title": "确证", "hypothesis": "H",
                                "expected_output": "E"}, track="confirm",
                               registry_path=self.reg, hyp_id=hyp_id)
        frz = dt.freeze_contract(hyp_id, _full_contract(run_id=run_id),
                                 registry_path=self.reg)
        dt.assert_run_entry(run_id=run_id,
                            started_at=_iso(dt._parse_ts(frz["registered_at"])
                                            + timedelta(seconds=5)),
                            track="confirm", hyp_id=hyp_id,
                            contract_sha256=frz["contract_sha256"],
                            registry_path=self.reg)
        return frz

    def test_e1_no_contract_rejected_not_admitted(self):
        pool = FactorPool()
        adm = pool.try_admit(_demo_spec(), self.ic, registry_path=self.reg)
        self.assertFalse(adm.admitted)
        self.assertEqual(adm.reason, "confirm_gate:no_contract")   # 旧:直接入池

    def test_e2_full_chain_admitted(self):
        frz = self._full_chain()
        pool = FactorPool()
        spec = _demo_spec(hyp_id="C-1", sha=frz["contract_sha256"])
        adm = pool.try_admit(spec, self.ic, registry_path=self.reg)
        self.assertTrue(adm.admitted, adm.reason)
        self.assertEqual(len(pool.entries), 1)

    def test_e3_without_entry_event_rejected(self):
        dt.register_hypothesis({"title": "确证", "hypothesis": "H",
                                "expected_output": "E"}, track="confirm",
                               registry_path=self.reg, hyp_id="C-9")
        frz = dt.freeze_contract("C-9", _full_contract(), registry_path=self.reg)
        pool = FactorPool()
        spec = _demo_spec(hyp_id="C-9", sha=frz["contract_sha256"])
        adm = pool.try_admit(spec, self.ic, registry_path=self.reg)
        self.assertFalse(adm.admitted)                    # 冻结但未过入口
        self.assertEqual(adm.reason, "confirm_gate:no_entry")

    def test_e4_live_fingerprint_mismatch_rejected(self):
        frz = self._full_chain(hyp_id="C-2", run_id="RUN-E2")
        old = dt._LIVE_FP_CACHE
        dt._LIVE_FP_CACHE = {"code_sha256": "0" * 64}      # 伪造"现场"
        try:
            pool = FactorPool()
            spec = _demo_spec(hyp_id="C-2", sha=frz["contract_sha256"],
                              factor_id="dt_002")
            adm = pool.try_admit(spec, self.ic, registry_path=self.reg)
            self.assertFalse(adm.admitted)
            self.assertEqual(adm.reason, "confirm_gate:fingerprint_mismatch")
        finally:
            dt._LIVE_FP_CACHE = old

    def test_e5_stages_after_gate_still_intact(self):
        # 门禁放在 verdict 之后、族哈希之前: 更早拒绝面保持原语义
        pool = FactorPool()
        bad = _demo_spec()
        bad.verdict = "pending"
        adm = pool.try_admit(bad, self.ic, registry_path=self.reg)
        self.assertFalse(adm.admitted)
        self.assertIn("verdict=pending", adm.reason)       # 门禁未抢先


class TestRealRegistrySeed(unittest.TestCase):
    """F 组: 主工程真实注册表(07 关闭条件①)."""

    def test_f1_default_registry_exists_and_chain_ok(self):
        back = dt.validate_registry(str(dt.DEFAULT_REGISTRY))
        self.assertTrue(back["exists"], f"{dt.DEFAULT_REGISTRY} 未落地")
        self.assertTrue(back["ok"], back["issues"])
        self.assertGreaterEqual(back["n_events"], 1)
        self.assertIn("HYP-20261017-P0R26", back["hyp_ids"])

    def test_f2_seed_record_readable_timing_semantics(self):
        lines = [json.loads(l) for l in
                 Path(dt.DEFAULT_REGISTRY).read_text(encoding="utf-8").splitlines()
                 if l.strip()]
        seed = [e for e in lines if e.get("hyp_id") == "HYP-20261017-P0R26"]
        self.assertEqual(len(seed), 1)
        rec = seed[0]
        self.assertEqual(rec["kind"], "register")
        self.assertEqual(rec["track"], "confirm")
        self.assertEqual(rec["seq"], 1)                    # 追加式首条
        self.assertTrue(str(rec["card"].get("title") or "").strip())
        self.assertTrue(str(rec["card"].get("hypothesis") or "").strip())
        # 机器可核时序: registered_at 可解析且已落在过去 → 任何 started_at
        # ≥ 当前时刻的未来重算 run 必然满足 registered_at < started_at;
        # 反向(晚于登记才登记)的拒绝码在 D 组用临时注册表逐码覆盖.
        reg_t = dt._parse_ts(rec["registered_at"])
        self.assertLessEqual(reg_t, datetime.now())
        # 不写真实注册表: 此处只回读, 链校验在 F1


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
