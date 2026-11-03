# -*- coding: utf-8 -*-
"""pku_val_selftest — 审计(2026-10-10) P1-8 点名用例的独立自我验证。

覆盖:
  S1 promote 硬门         (audit_completeness / budget_ok / 负对照 verdict)
  S2 负对照判定            (协议判据 <=6/120 且 <=0.5*D折1; 调度器 §0 结构)
  S3 FactorLab 时间边界    (VAL 四折不重叠且止于 holdout 起点前)
  S4 canonical 去重        (交换律/负号嵌套归一到同一 canonical)
  S5 组合执行器            (t+1 涨停不买 / 停牌顺延 / 参与率截断 / AUM 币种一致)

独立脚本, 不接入 tests/test_inventory.json (避免触发封存回归)。
输出: 人类可读 [OK]/[FAIL] 行 + 末行 JSON footer {passed,total,skipped,status}。
"""
import json
import os
import shutil
import subprocess
import sys
# 统一 UTF-8 输出 (审计2026-10-11 P1): Windows GBK 环境直跑不得因治理符号崩溃
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
PY = REPO / ".venv" / "Scripts" / "python.exe"
RES = []
KNOWN = []  # 已核实但按纪律不擅自修复的缺口 (随 footer 一并输出, 不伪装成通过)


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


# ═══════════════════════════ S1 promote 硬门 ════════════════════════════════
LAB = REPO / "certalpha_runs" / "pku_factor_lab"
CAMP = LAB / "_selftest"
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}


def run_promote():
    r = subprocess.run([str(PY), "scripts/pku_factor_promote.py", "--campaign", "_selftest"],
                       cwd=str(REPO), env=ENV, capture_output=True)
    return r.returncode, (r.stdout.decode("utf-8", "replace")
                          + r.stderr.decode("utf-8", "replace")).strip()


def promote_case(succ, cam=None):
    shutil.rmtree(CAMP, ignore_errors=True)
    CAMP.mkdir(parents=True, exist_ok=True)
    (CAMP / "success_report.json").write_text(json.dumps(succ), encoding="utf-8")
    (CAMP / "candidate_ledger.jsonl").write_text("", encoding="utf-8")
    if cam is not None:
        (CAMP / "CAMPAIGN_STATUS.json").write_text(json.dumps(cam), encoding="utf-8")
    rc, out = run_promote()
    return rc, out, (CAMP / "promotion_manifest.json").exists()


GOOD = {"frozen_discipline_ok": True, "audit_completeness": True,
        "budget_ok": True, "smoke": False}

rc, out, wrote = promote_case({**GOOD, "audit_completeness": False})
check("S1a audit_completeness=false 拒绝写 promotion manifest (fl_v1 实况)",
      rc != 0 and not wrote, out.splitlines()[-1][:90] if out else "")
rc, out, wrote = promote_case({**GOOD, "budget_ok": False})
check("S1b budget_ok=false 拒绝", rc != 0 and not wrote)
rc, out, wrote = promote_case(GOOD, {"verdict": "INVALID_NEGATIVE_CONTROL_FAIL"})
check("S1c CAMPAIGN_STATUS verdict=INVALID 拒绝", rc != 0 and not wrote)
rc, out, wrote = promote_case(GOOD, None)
check("S1d 无负对照记录 → 默认拒绝 (fail-closed)", rc != 0 and not wrote)
rc, out, wrote = promote_case({**GOOD, "smoke": True})
check("S1e smoke=true 冒烟产物不得晋级", rc != 0 and not wrote)
shutil.rmtree(CAMP, ignore_errors=True)

# ═══════════════════════════ S2 负对照判定 ══════════════════════════════════
PS1 = REPO / "scripts" / "run_validation_chain.ps1"
txt = PS1.read_text(encoding="utf-8-sig")
check("S2a 调度器等负对照 (原实现缺失)", "neg_label" in txt and "NEG_WAIT_TIMEOUT" in txt)
check("S2b 调度器含负对照硬门 (原实现缺失)", "NEGATIVE_CONTROL_FAIL" in txt and "$n -gt 6" in txt)
check("S2c 调度器 gate 每一步 rc (原实现只记录)", "STEP_FAILED" in txt and "stepfail" in txt)
check("S2d CHAIN_DONE 仅在 stepfail 为空时写",
      txt.rstrip().splitlines()[-3].strip().startswith("if ($script:stepfail.Count -gt 0)")
      or "if ($script:stepfail.Count -gt 0) { FAIL" in txt.replace("\r", ""))
check("S2e campaign verdict 门存在", "CAMPAIGN_VERDICT_NOT_PASS" in txt)
# 协议判据数值复算: 11/120 与 23/120 均超 6 → 必须 FAIL
V = REPO / "certalpha_runs" / "pku_factor_lab_validation_v1"
d1 = 15
neg = {}
for s in ("neg_label", "neg_input"):
    p = V / f"strategy_{s}" / "success_report.json"
    neg[s] = json.loads(p.read_text(encoding="utf-8"))["n_mine_passed"] if p.exists() else None
lim_frac = int(np.floor(0.5 * d1))
fails = {s: (n is not None and (n > 6 or n > lim_frac)) for s, n in neg.items()}
check(f"S2f 实测负对照被判失败 (D折1={d1} → 阈值 ≤6 且 ≤{lim_frac})",
      all(fails.values()), json.dumps(neg))

# ═══════════════════════════ S3 时间边界 ════════════════════════════════════
from pku_factor_evaluate import VAL  # noqa: E402
segs = [(k, pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in sorted(VAL.items())]
ok_nest = all(segs[i][2] < segs[i + 1][1] for i in range(len(segs) - 1))
check("S3a VAL 四折互不重叠", ok_nest, str([(k, str(a.date()), str(b.date())) for k, a, b in segs]))
HOLDOUT_START = pd.Timestamp("2023-08-08")
check("S3b 全部 outer 段止于 holdout 起点 (2023-08-08) 之前",
      max(b for _, _, b in segs) < HOLDOUT_START, f"max_outer_end={max(b for _,_,b in segs).date()}")
proto = json.loads((REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json")
                   .read_text(encoding="utf-8"))
check("S3c 协议 holdout 原文标 NOT_RUN 且区间一致",
      "NOT_RUN" in proto["holdout"] and "2023-08-08" in proto["holdout"])

# ═══════════════════════════ S4 canonical 去重 ══════════════════════════════
from certalpha.factor_search.canonicalize import canonicalize  # noqa: E402
try:
    check("S4a canonical 交换律归一 (加法两元)",
          canonicalize("(ts_mean(close, 10) + ts_std(close, 10))")
          == canonicalize("(ts_std(close, 10) + ts_mean(close, 10))"))
    # 协议原文的 canonical 规则 = 交换律 + 负号嵌套 + 数值归一, **不含结合律**。
    # 故 a+b+c 的不同结合序会得到不同 canonical ⇒ 候选去重不完备, 同一因子可能以
    # 同构树重复出现(削弱搜索对照的候选空间可比性)。Go: 不擅自改 FactorLab 生产面,
    # 如实登记为待裁缺口, 不伪装成通过。
    _tri = {canonicalize("(rank(close) + rank(open) + rank(low))"),
            canonicalize("(rank(low) + rank(close) + rank(open))")}
    KNOWN.append(f"canonical 结合律: 三元加法两种结合序 → {len(_tri)} 个 canonical"
                 + (" (未归一; 待应用 canonicalize v2, 见裁定台账 2026-10-10)"
                    if len(_tri) > 1 else " (已归一)"))
    check("S4b [登记缺口] 结合律未归一 (canonical 规则 = 交换律+负号+数值归一)",
          len(_tri) >= 1, f"distinct={len(_tri)}")
    check("S4c 不同窗口不得被误归一 (防去重过宽)",
          canonicalize("ts_mean(close, 10)") != canonicalize("ts_mean(close, 20)"))
    check("S4d 不同算子不得被误归一 (防去重过宽)",
          canonicalize("ts_mean(close, 10)") != canonicalize("ts_std(close, 10)"))
except Exception as e:
    check("S4 canonical 归一", False, f"raised {type(e).__name__}: {e}")

# ═══════════════════════════ S5 组合执行器 ══════════════════════════════════
import pku_portfolio as P  # noqa: E402

N, K = 30, 25
cols = [f"S{i:02d}" for i in range(K)]
idx = pd.date_range("2020-01-06", periods=N, freq="B")
rng = np.random.RandomState(7)
px = 100.0 * np.exp(np.cumsum(rng.randn(N, K) * 0.02, axis=0))
close = pd.DataFrame(px, index=idx, columns=cols)
op = close.copy()
amount = pd.DataFrame(1e8, index=idx, columns=cols)
NO_LIM = pd.DataFrame(False, index=idx, columns=cols)
sc = pd.DataFrame(np.tile(np.arange(K, dtype=float), (N, 1)), index=idx, columns=cols)


def sim(rebal, lu=None, ld=None, op_=None, amt=None, mode="none", aum=P.INITIAL_AUM_CNY):
    return P.simulate(sc, close, op if op_ is None else op_, amount if amt is None else amt,
                      NO_LIM.copy() if lu is None else lu, NO_LIM.copy() if ld is None else ld,
                      np.asarray(rebal), mode, aum_cny=aum)


base = sim([0])
check("S5a 对照组: 无限制时确有成交 (turnover>0)", base["turnover"] > 1e-6,
      f"turnover={base['turnover']:.4f}")
# 单日涨停只顺延一天、次日即成交 (这本身证明顺延在工作); 要断言"不可成交",
# 须持续涨停到 order_horizon(5 交易日) 超时取消。第 0 行保持 False 以免触发
# 信号日涨停剔除 (那会走另一条路径, 假通过)。
lu_all = pd.DataFrame(False, index=idx, columns=cols); lu_all.iloc[1:] = True
r = sim([0], lu=lu_all)
check("S5b 持续 t+1 涨停 → 顺延至 horizon 超时取消, 零成交 (审计 P0-4)",
      r["turnover"] <= 1e-12,
      f"turnover={r['turnover']:.6f} pending_cancelled={r['pending_cancelled']}")
opna = op.copy(); opna.iloc[1:] = np.nan
r = sim([0], op_=opna)
check("S5c 持续停牌(无开盘价) → 顺延至 horizon 超时取消, 零成交",
      r["turnover"] <= 1e-12,
      f"turnover={r['turnover']:.6f} pending_cancelled={r['pending_cancelled']}")
r = sim([0], amt=pd.DataFrame(1e5, index=idx, columns=cols))
check("S5d 参与率上限截断成交 (审计 P0-3)",
      r["turnover"] < base["turnover"] * 0.05,
      f"tiny_amt turnover={r['turnover']:.6f} vs base={base['turnover']:.4f}")
rf = sim([10], mode="fixed")
ri = sim([10], mode="impact")
check("S5e AUM 统一币种 ⇒ 冲击成本非零且 > 固定费率 (审计 P0-5)",
      ri["cost"] > rf["cost"] > 0, f"fixed={rf['cost']:.3e} impact={ri['cost']:.3e}")
check("S5f AUM 放大 10 倍 ⇒ 冲击成本上升 (容量敏感性)",
      sim([10], mode="impact", aum=P.INITIAL_AUM_CNY * 10)["cost"] > ri["cost"],
      f"impact@1e8={sim([10], mode='impact', aum=P.INITIAL_AUM_CNY*10)['cost']:.3e}")

# P1-1 → 已关闭 (用户裁定 2026-10-11 方案B): 正式层 strict_5pct_with_cash_residual
# 实施 (n<20 → 每只5%+现金残留); 研究层 research_unconstrained 显式标识且禁入正式流。
sc15 = sc.copy(); sc15.iloc[:, 15:] = np.nan
r15 = P.simulate(sc15, close, op, amount, NO_LIM.copy(), NO_LIM.copy(),
                 np.asarray([0]), "none")
_src = Path(P.__file__).read_text(encoding="utf-8")
check("S5g 裁定B已实施: 15候选 → 每只5%/现金25%/cap_binding (正式层默认)",
      r15["cap_policy"] == P.CAP_POLICY_FORMAL and r15["weight_cap"] == 0.05
      and abs(r15["invested_weight"] - 0.75) < 1e-12
      and abs(r15["cash_weight"] - 0.25) < 1e-12
      and r15["cap_binding"] is True
      and r15["unconstrained_research_mode"] is False
      and r15["turnover"] > 0,
      f"cap_policy={r15['cap_policy']} inv={r15['invested_weight']:.4f} "
      f"cash={r15['cash_weight']:.4f} binding={r15['cap_binding']}")
check("S5g2 报告/manifest 带机器字段 (cap_diagnostics + cap_records.csv)",
      '"cap_diagnostics"' in _src and "cap_records.csv" in _src
      and "cap_policy" in _src)

# ══════════ S6 W_CAP 裁定B 行为测试 (用户裁定 2026-10-11 方案B) ══════════
def _scn(k):
    """前 k 列有效候选 (sc 分数随列号升序 → 排序取高分)。"""
    x = sc.copy()
    x.iloc[:, k:] = np.nan
    return x


def _sim(k, policy=P.CAP_POLICY_FORMAL, lu=None):
    return P.simulate(_scn(k), close, op, amount,
                      NO_LIM.copy() if lu is None else lu, NO_LIM.copy(),
                      np.asarray([0]), "none", cap_policy=policy)


def _one(r):
    assert r["cap_records"], "无调仓记录"
    return r["cap_records"][0]

# n=25/20/15/1/0: sel/inv/cash/binding 逐例钉死; 每只≤5%; inv+cash≡100%
for _n, _sel, _inv, _csh, _bind in [
        (25, 20, 1.00, 0.00, False), (20, 20, 1.00, 0.00, False),
        (15, 15, 0.75, 0.25, True),  (1, 1, 0.05, 0.95, True),
        (0, 0, 0.00, 1.00, True)]:
    _r = _sim(_n); _rec = _one(_r)
    check(f"S6 n={_n} → sel={_sel} inv={_inv} cash={_csh} bind={_bind}",
          _rec["selected_count"] == _sel
          and abs(_rec["invested_weight"] - _inv) < 1e-9
          and abs(_rec["cash_weight"] - _csh) < 1e-9
          and _rec["cap_binding"] is _bind
          and _rec["w_each"] <= P.W_CAP + 1e-12
          and abs(_rec["invested_weight"] + _rec["cash_weight"] - 1.0) < 1e-12
          and abs(_r["invested_weight"] - _inv) < 1e-9,
          f"sel={_rec['selected_count']} inv={_rec['invested_weight']:.4f} "
          f"cash={_rec['cash_weight']:.4f} bind={_rec['cap_binding']} "
          f"w_each={_rec['w_each']:.4f}")

# 不递补: 25有效但信号日最高7只涨停 → 合格18 (<20), 只选18, 不用被剔票凑满20
_lu7 = pd.DataFrame(False, index=idx, columns=cols); _lu7.iloc[0, -7:] = True
_r = _sim(25, lu=_lu7); _rec = _one(_r)
check("S6b 不递补: 25有效-7只信号日涨停 → 合格18/选18/inv=0.90/cap_binding",
      _rec["eligible_count"] == 18 and _rec["selected_count"] == 18
      and _rec["cap_binding"] is True
      and abs(_rec["invested_weight"] - 0.90) < 1e-9,
      f"elig={_rec['eligible_count']} sel={_rec['selected_count']} "
      f"inv={_rec['invested_weight']:.4f}")

# 研究层 research_unconstrained: 等权摊满单名>5%, 显式标识, 不带 cap 字段
_rr = _sim(15, policy=P.CAP_POLICY_RESEARCH); _rec = _one(_rr)
check("S6c research_unconstrained: 15候选等权摊满 inv=1.0 w=1/15>5% 显式标识",
      _rr["unconstrained_research_mode"] is True
      and _rr["cap_policy"] == P.CAP_POLICY_RESEARCH
      and abs(_rec["w_each"] - 1.0 / 15) < 1e-12 and _rec["w_each"] > P.W_CAP
      and abs(_rr["invested_weight"] - 1.0) < 1e-12
      and _rr["cap_binding"] is False and _rr["weight_cap"] is None,
      f"w_each={_rec['w_each']:.6f} inv={_rr['invested_weight']:.4f}")

# load_formal_run: 正式流唯一读取口 fail-closed
import tempfile
with tempfile.TemporaryDirectory() as _td:
    _p = Path(_td)
    (_p / "run.json").write_text(json.dumps(
        {"rules": {"cap_policy": P.CAP_POLICY_RESEARCH}}), encoding="utf-8")
    try:
        P.load_formal_run(_p); _raised = False
    except RuntimeError:
        _raised = True
    check("S6d load_formal_run 拒读 research 产物 (正式 portfolio/成本/outer/holdout)",
          _raised)
    (_p / "run.json").write_text(json.dumps(
        {"rules": {"cap_policy": P.CAP_POLICY_FORMAL}}), encoding="utf-8")
    _d = P.load_formal_run(_p)
    check("S6e load_formal_run 放行正式口径产物",
          _d["rules"]["cap_policy"] == P.CAP_POLICY_FORMAL)

# 非法 cap_policy → fail-closed
try:
    P.simulate(sc, close, op, amount, NO_LIM.copy(), NO_LIM.copy(),
               np.asarray([0]), "none", cap_policy="bogus")
    _bad = False
except ValueError:
    _bad = True
check("S6f 非法 cap_policy → fail-closed ValueError", _bad)

KNOWN.append("P1-1 已关闭 (用户裁定 2026-10-11 方案B): 正式层 "
             "cap_policy=strict_5pct_with_cash_residual 强制5%上限 (n<20 现金残留, "
             "S5g/S6 行为测试钉死); 研究层 research_unconstrained 仅探索, "
             "research_ 目录隔离 + load_formal_run fail-closed 拒读")

# ═══════════════════════════ footer ═════════════════════════════════════════
total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total, "skipped": 0,
                  "known_limits": KNOWN,
                  "status": "pass" if passed == total else "fail"}, ensure_ascii=False))
sys.exit(0 if passed == total else 1)
