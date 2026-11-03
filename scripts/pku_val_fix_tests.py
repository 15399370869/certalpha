# -*- coding: utf-8 -*-
"""pku_val_fix_tests — 2026-10-10 P0/P1 审计修复 + 复审 A-D 的回归测试 (P1-3)。

独立脚本, 不接入 tests/test_inventory.json (避免触发封存回归)。
用 .venv 直跑: .venv/Scripts/python.exe scripts/pku_val_fix_tests.py

覆盖 (审计条目 → 用例):
  P0-2  T1-T3  campaign 闸门下沉 (INVALID 拒绝 / 缺件拒绝 / PASS 但无 pins 拒绝 /
                campaign id 不一致拒绝)
  P0-2  T4     脚本级 rc!=0 + -O 下仍拦截 + 零副作用
  P0-3  T5     v2 负对照判据 = min(0.05, 0.5*rate) (两条件同时), 不得再出现 max
  P0-4  T6     状态标签 PIT: 修改未来不改变历史标签 (行为级) + 全样本 qcut 已灭
  P0-5  T7     参与率只用 t 可见流动性
  P0-6  T7     量纲: 无 eq_exec; 平价面板费用守恒 equity[-1] = 1 - cost
  P1-2  T8     关键脚本零 assert (python -O 不会移除闸门)
  复审B  T9-T16 SHA 钉死全链 (hermetic git fixture): 全通过 / 无pins / 换协议 /
                换上游 / pins未入git / pins被改 / git_commit非祖先 / 他文件脏
  复审C  T17    输入负对照仅置换 volume/amount 两字段 (与协议对齐) + fail-closed
  复审D  T18    hybrid_mine 无条件封锁 (设 PKU_ALLOW_MAINPROCESS_EXEC=1 也不放行)
  审计10-11 T26 库层 exec fixture-only (默认拒绝 / 显式放行 / 生产代码零放行)
输出: [OK]/[FAIL] 行 + 末行 JSON footer {passed,total,status}。
"""
import json
import os
import re
import subprocess
import sys
# 统一 UTF-8 输出 (审计2026-10-11 P1): Windows GBK 环境直跑不得因治理符号崩溃
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
PY = REPO / ".venv" / "Scripts" / "python.exe"
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


# ── T1-T3: 门函数本体 ────────────────────────────────────────────────────────
from pku_val_gate import (CampaignGateError, require_campaign_pass,  # noqa: E402
                          write_campaign_pins)

VAL = REPO / "certalpha_runs" / "pku_factor_lab_validation_v1"
try:
    require_campaign_pass(VAL, script="T1")
    check("T1 INVALID verdict 拒绝", False, "未抛异常")
except CampaignGateError as e:
    check("T1 INVALID verdict 拒绝", "非 PASS" in str(e), str(e)[:80])
except Exception as e:
    check("T1 INVALID verdict 拒绝", False, f"异常类型错误 {type(e).__name__}: {e}")

try:
    require_campaign_pass(Path(tempfile.mkdtemp()) / "not_exist", script="T2")
    check("T2 CAMPAIGN_STATUS 缺失拒绝", False, "未抛异常")
except CampaignGateError:
    check("T2 CAMPAIGN_STATUS 缺失拒绝", True)

with tempfile.TemporaryDirectory() as td:
    base = Path(td) / "camp_x"
    base.mkdir()
    (base / "CAMPAIGN_STATUS.json").write_text(
        json.dumps({"campaign": "camp_x", "verdict": "PASS"}), encoding="utf-8")
    try:
        require_campaign_pass(base, script="T3a")
        check("T3a 无协议快照拒绝", False, "未抛异常")
    except CampaignGateError:
        check("T3a 无协议快照拒绝", True)
    (base / "protocol_snapshot.json").write_text("{}", encoding="utf-8")
    try:
        require_campaign_pass(base, script="T3b")
        check("T3b PASS+快照但无 pins 拒绝 (复审B)", False, "未抛异常")
    except CampaignGateError as e:
        check("T3b PASS+快照但无 pins 拒绝 (复审B)", "CAMPAIGN_PINS" in str(e),
              str(e)[:80])
    (base / "CAMPAIGN_STATUS.json").write_text(
        json.dumps({"campaign": "WRONG", "verdict": "PASS"}), encoding="utf-8")
    try:
        require_campaign_pass(base, script="T3c")
        check("T3c campaign id 不一致拒绝", False, "未抛异常")
    except CampaignGateError:
        check("T3c campaign id 不一致拒绝", True)

# ── T4: 脚本级拦截 (含 -O) + 零副作用 ──────────────────────────────────────
pre_locks = sorted(VAL.glob("strategy_*/select_lock.json"))
pre_sel = (VAL / "selector_lock.json").exists()
for args, opt in ([["scripts/pku_val_select.py", "--strategy", "A"], False],
                  [["scripts/pku_val_selector.py"], True]):
    cmd = [str(PY)] + (["-O"] if opt else []) + args
    r = subprocess.run(cmd, cwd=str(REPO), env=ENV, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=300)
    ok = r.returncode != 0 and "CampaignGateError" in (r.stderr or "")
    check(f"T4 {'-O ' if opt else '   '}{Path(args[0]).name} 入口拦截",
          ok, f"rc={r.returncode}")
check("T4z 拦截零副作用 (无 select_lock/selector_lock 生成)",
      sorted(VAL.glob("strategy_*/select_lock.json")) == pre_locks
      and (VAL / "selector_lock.json").exists() == pre_sel)

# ── T5: v2 负对照判据 min/AND (P0-3) ───────────────────────────────────────
v2p = REPO / "profiles" / "pku_certalpha" / "factor_lab_validation_protocol_v2.json"
v2t = v2p.read_text(encoding="utf-8")
v2 = json.loads(v2t)
gate_txt = json.dumps(v2["negative_control_gate"], ensure_ascii=False)
check("T5a label_shuffle 用 min/两条件同时 (非 max)", "max(0.05" not in gate_txt
      and "min(0.05" in gate_txt and "BOTH" in gate_txt)
check("T5b input_shuffle 同规则", "SAME both-conditions/min rule" in gate_txt)

# ── T6: 状态标签 PIT (P0-4) ────────────────────────────────────────────────
ev_src = (REPO / "scripts" / "pku_factor_evaluate.py").read_text(encoding="utf-8")
import ast as _ast
_qc = [n for n in _ast.walk(_ast.parse(ev_src))
       if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute)
       and n.func.attr == "qcut"]
check("T6a 全样本 qcut 调用已灭 (AST 级, 防 docstring 误匹配)", len(_qc) == 0,
      f"qcut calls={len(_qc)}")
check("T6b 使用 expanding 分位 (结构)", "expanding(" in ev_src)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pku_factor_evaluate import pit_vol_labels  # noqa: E402

rng = np.random.RandomState(11)
mv = pd.Series(0.02 + np.abs(rng.randn(900)) * 0.01,
               index=pd.date_range("2015-01-05", periods=900, freq="B"))
lab_full = pit_vol_labels(mv)
mv2 = mv.copy()
mv2.iloc[600:] = 9.9                                  # 未来段极端扰动
lab_pert = pit_vol_labels(mv2)
a, b = lab_full.iloc[:600].astype(object), lab_pert.iloc[:600].astype(object)
same = ((a == b) | (a.isna() & b.isna())).all()
check("T6c 修改未来不改变历史标签 (PIT 行为)", bool(same))
seg = lab_full.iloc[300:600].dropna()
_fv = lab_full.first_valid_index()
_pos = lab_full.index.get_loc(_fv) if _fv is not None else -1
check("T6d 标签非退化 (三态齐备且自第250个有效观测起标签)",
      set(seg.unique()) == {"low", "mid", "high"} and _pos == 249,
      f"unique={sorted(set(seg.unique()))} first_label_pos={_pos}")

# ── T7: 成本模型 P0-5/P0-6 (行为级) ────────────────────────────────────────
import pku_portfolio as P  # noqa: E402

pt_src = Path(P.__file__).read_text(encoding="utf-8")
check("T7a 无 eq_exec 二次缩放 (结构)", "eq_exec" not in pt_src)

N, K = 30, 25
cols = [f"S{i:02d}" for i in range(K)]
idx = pd.date_range("2020-01-06", periods=N, freq="B")
rng2 = np.random.RandomState(7)
px = 100.0 * np.exp(np.cumsum(rng2.randn(N, K) * 0.01, axis=0))
close = pd.DataFrame(px, index=idx, columns=cols)
op = close.copy()
amount = pd.DataFrame(1e6, index=idx, columns=cols)
NO_LIM = pd.DataFrame(False, index=idx, columns=cols)
sc = pd.DataFrame(np.tile(np.arange(K, dtype=float), (N, 1)), index=idx, columns=cols)

# T7b: 平价面板 — 无成本时权益恒等
flat = pd.DataFrame(100.0, index=idx, columns=cols)
r0 = P.simulate(sc, flat, flat, amount * 1e3, NO_LIM.copy(), NO_LIM.copy(),
                np.asarray([0, 10, 20]), "none")
check("T7b 无成本平价面板 权益恒=1 且 cost=0",
      abs(r0["equity"].iloc[-1] - 1.0) < 1e-12 and r0["cost"] == 0.0,
      f"eq={r0['equity'].iloc[-1]:.12f} cost={r0['cost']:.3e}")

# T7c: 平价面板固定费率 — equity[-1] = 1 - cost (费用守恒)
rf = P.simulate(sc, flat, flat, amount * 1e3, NO_LIM.copy(), NO_LIM.copy(),
                np.asarray([0, 10, 20]), "fixed")
gap = abs(rf["equity"].iloc[-1] - (1.0 - rf["cost"]))
check("T7c 固定费率费用守恒 equity[-1]=1-cost", gap < 1e-9, f"gap={gap:.3e}")

# T7d: P0-5 可见性 — 执行日巨额成交额不得放大当日成交
amount2 = pd.DataFrame(1e6, index=idx, columns=cols)
amount2.iloc[5, :] = 1e12
old_h = P.ORDER_HORIZON_DAYS
P.ORDER_HORIZON_DAYS = 1
try:
    rv = P.simulate(sc, close, op, amount2, NO_LIM.copy(), NO_LIM.copy(),
                    np.asarray([4]), "none")
finally:
    P.ORDER_HORIZON_DAYS = old_h
check("T7d 参与率只用 t 可见流动性 (P0-5 行为)", rv["turnover"] < 0.1,
      f"turnover={rv['turnover']:.6f} (旧实现≈1.0), cancelled={rv['pending_cancelled']}")

# ── T8: 关键脚本零 assert (P1-2) ───────────────────────────────────────────
bad = []
for f in ("pku_val_select.py", "pku_val_outer.py", "pku_val_selector.py",
          "pku_val_stats.py", "pku_val_portfolio.py", "pku_portfolio.py",
          "pku_val_gate.py", "pku_factor_evaluate.py"):
    src = (REPO / "scripts" / f).read_text(encoding="utf-8")
    hits = [i + 1 for i, l in enumerate(src.splitlines()) if re.match(r"\s*assert\b", l)]
    if hits:
        bad.append(f"{f}:{hits}")
check("T8 关键脚本零 assert (python -O 安全)", not bad, "; ".join(bad))


# ── T9-T16: SHA 钉死全链 (hermetic git fixture, 复审B) ─────────────────────────
# 裁定第6项四类硬件的 fixture 路径 (model_freeze/fold_manifest/input_manifest/
# dependency_lock) — 一并作为 upstream 传入, 使规则7与规则7b双重锚定
UP_ALL = ["runs/ledger.csv", "runs/model_freeze.json", "runs/fold_manifest.json",
          "runs/input_manifest.json", "requirements.lock"]


def mk_fixture(commit_pins: bool = True):
    td = tempfile.mkdtemp(prefix="gate_fx_")
    repo = Path(td) / "r"
    (repo / "profiles").mkdir(parents=True)
    (repo / "runs").mkdir()
    proto = repo / "profiles" / "p.json"
    proto.write_text(json.dumps({"v": 1}), encoding="utf-8")
    up = repo / "runs" / "ledger.csv"
    up.write_text("a,b\n1,2\n", encoding="utf-8")
    (repo / "runs" / "notes.txt").write_text("note\n", encoding="utf-8")
    (repo / "requirements.lock").write_text("pkg==1.0\n", encoding="utf-8")
    (repo / "runs" / "model_freeze.json").write_text('{"m": 1}', encoding="utf-8")
    (repo / "runs" / "fold_manifest.json").write_text('{"f": 1}', encoding="utf-8")
    (repo / "runs" / "input_manifest.json").write_text('{"i": 1}', encoding="utf-8")
    camp = repo / "runs" / "camp1"
    camp.mkdir()
    (camp / "CAMPAIGN_STATUS.json").write_text(
        json.dumps({"campaign": "camp1", "verdict": "PASS"}), encoding="utf-8")
    (camp / "protocol_snapshot.json").write_text("{}", encoding="utf-8")

    def git(*a):
        return subprocess.run(["git", "-C", str(repo)] + list(a), capture_output=True,
                              text=True, encoding="utf-8", errors="replace")

    r0 = git("init")
    assert r0.returncode == 0, r0.stderr
    git("config", "user.email", "fx@t"); git("config", "user.name", "fx")
    git("add", "-A")
    c1 = git("commit", "-m", "fx1")
    assert c1.returncode == 0, c1.stderr
    write_campaign_pins(camp, protocol_path="profiles/p.json",
                        upstream_paths=UP_ALL, repo_root=repo)
    if commit_pins:
        git("add", "-A")
        c2 = git("commit", "-m", "fx2")
        assert c2.returncode == 0, c2.stderr
    return repo, camp, proto, up, git


def gate_ok(camp, repo, tag="fx"):
    return require_campaign_pass(camp, script=tag, protocol_path="profiles/p.json",
                                 repo_root=repo)


def expect_fail(tag, needle, camp, repo):
    try:
        gate_ok(camp, repo, tag=tag)
        check(tag, False, "未抛异常")
    except CampaignGateError as e:
        check(tag, needle in str(e), str(e)[:90])
    except Exception as e:
        check(tag, False, f"异常类型错误 {type(e).__name__}: {e}")


repo, camp, proto, up, gitf = mk_fixture()
try:
    st = gate_ok(camp, repo, tag="T9")
    check("T9 全链 PASS 放行 (裁决+pins+协议sha+上游sha+git)", st["verdict"] == "PASS")
except CampaignGateError as e:
    check("T9 全链 PASS 放行 (裁决+pins+协议sha+上游sha+git)", False, str(e)[:110])

# T10: 删 pins 文件
(camp / "CAMPAIGN_PINS.json").unlink()
expect_fail("T10 pins 缺失拒绝", "CAMPAIGN_PINS", camp, repo)
write_campaign_pins(camp, protocol_path="profiles/p.json",
                    upstream_paths=UP_ALL, repo_root=repo)
gitf("add", "-A"); gitf("commit", "-m", "fx3")

# T11: 换协议 → 规则6
proto.write_text(json.dumps({"v": 2}), encoding="utf-8")
expect_fail("T11 换协议拒绝 (协议sha256)", "协议 sha256 与钉死值不一致", camp, repo)
proto.write_text(json.dumps({"v": 1}), encoding="utf-8")

# T12: 换上游 ledger → 规则7
up.write_text("a,b\n9,9\n", encoding="utf-8")
expect_fail("T12 换上游 ledger 拒绝 (sha16)", "上游件 sha16 不一致", camp, repo)
up.write_text("a,b\n1,2\n", encoding="utf-8")

# T13: pins 未入 git → 规则8 (独立 fixture, 不提交 pins)
repo2, camp2, _p2, _u2, _g2 = mk_fixture(commit_pins=False)
expect_fail("T13 pins 未入 git 拒绝", "未入 git", camp2, repo2)

# T14: pins 被改未提交 → 规则8
pj = json.loads((camp / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
pj["generated_at"] = "tampered"
(camp / "CAMPAIGN_PINS.json").write_text(json.dumps(pj), encoding="utf-8")
expect_fail("T14 pins 改动未提交拒绝", "工作区不干净", camp, repo)
gitf("add", "-A"); gitf("commit", "-m", "fx4")

# T15: git_commit 非祖先 → 规则9
pj = json.loads((camp / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
pj["git_commit"] = "0" * 40
(camp / "CAMPAIGN_PINS.json").write_text(json.dumps(pj), encoding="utf-8")
gitf("add", "-A"); gitf("commit", "-m", "fx5")
expect_fail("T15 git_commit 非 HEAD 祖先拒绝", "不是 HEAD 祖先", camp, repo)

# T16: 其它 tracked 文件脏 → 规则10
repo3, camp3, _p3, _u3, _g3 = mk_fixture()
(repo3 / "runs" / "notes.txt").write_text("dirty\n", encoding="utf-8")
expect_fail("T16 其它 tracked 文件被改拒绝 (规则10)", "tracked 树不干净", camp3, repo3)

# ── T17: 复审C — 输入负对照仅置换 volume/amount ─────────────────────────────
from pku_factor_evaluate import INPUT_SHUFFLE_FIELDS, _block_shuffle_fields  # noqa: E402

_fields = ["open", "high", "low", "close", "volume", "amount"]
mi = pd.MultiIndex.from_product([_fields, ["c1", "c2", "c3"]], names=["field", "code"])
_tidx = pd.date_range("2020-01-01", periods=120)
dfc = pd.DataFrame(np.random.RandomState(3).randn(120, len(mi)),
                   index=_tidx, columns=mi)
out = _block_shuffle_fields(dfc, seed=5)
_sel = [c for c in mi if c[0] in ("volume", "amount")]
_unsel = [c for c in mi if c[0] not in ("volume", "amount")]
check("T17a 未列置换字段逐值不变", all(out[c].equals(dfc[c]) for c in _unsel))
changed = any(not out[c].equals(dfc[c]) for c in _sel)
multi = all(sorted(out[c].to_numpy()) == sorted(dfc[c].to_numpy()) for c in _sel)
check("T17b 列置换字段被置换且值多重集不变 (行块置换)", changed and multi,
      f"changed={changed} multiset={multi} fields={list(INPUT_SHUFFLE_FIELDS)}")
df_miss = dfc.drop(columns=[("amount", "c1"), ("amount", "c2"), ("amount", "c3")])
try:
    _block_shuffle_fields(df_miss, seed=5)
    check("T17c 钉死字段缺失 fail-closed", False, "未抛错")
except ValueError as e:
    check("T17c 钉死字段缺失 fail-closed", "fail-closed" in str(e), str(e)[:80])

# ── T18: 复审D — hybrid_mine 无条件封锁 (env=1 也不放行) ────────────────────
env1 = dict(ENV)
env1["PKU_ALLOW_MAINPROCESS_EXEC"] = "1"
r = subprocess.run([str(PY), "scripts/hybrid_mine.py", "--synth"], cwd=str(REPO),
                   env=env1, capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=300)
blob = (r.stdout or "") + (r.stderr or "")
check("T18 hybrid_mine 设豁免 env 仍被拒绝 (逃生口已撤)",
      r.returncode != 0 and "永久封锁" in blob, f"rc={r.returncode}")
hm = (REPO / "scripts" / "hybrid_mine.py").read_text(encoding="utf-8")
check("T18b hybrid_mine 无活体 env 检查",
      'os.environ.get("PKU_ALLOW_MAINPROCESS_EXEC")' not in hm)

# ── T19-T25: 裁定第6项 — 七类 SHA 钉死 (protocol/git_commit/clean-tree 已由
# T6/T9-T16 覆盖; 此处补 model_freeze/fold_manifest/input_manifest/
# dependency_lock 四类 + 写侧 fail-closed) ─────────────────────────────────────
def repin(gitf_, camp_, msg):
    write_campaign_pins(camp_, protocol_path="profiles/p.json",
                        upstream_paths=UP_ALL, repo_root=repoX)
    gitf_("add", "-A"); gitf_("commit", "-m", msg)


repoX, campX, _px, _ux, gitX = mk_fixture()
try:
    stX = require_campaign_pass(campX, script="T19", protocol_path="profiles/p.json",
                                repo_root=repoX)
    pjX = json.loads((campX / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
    clsX = set(pjX.get("pin_classes", {}))
    check("T19 四类 pin 齐全且全链放行 (规则5/7b 在场)",
          stX["verdict"] == "PASS" and clsX == {"model_freeze", "fold_manifest",
                                                "input_manifest", "dependency_lock"},
          f"classes={sorted(clsX)}")
except CampaignGateError as e:
    check("T19 四类 pin 齐全且全链放行 (规则5/7b 在场)", False, str(e)[:120])

# T20: 换 model_freeze 内容 → 规则7 (sha16 上游锚)
mf = repoX / "runs" / "model_freeze.json"
mf_orig = mf.read_bytes()
mf.write_bytes(mf_orig + b"\n")
expect_fail("T20 换 model_freeze 拒绝 (规则7 sha16)", "上游件 sha16 不一致", campX, repoX)
mf.write_bytes(mf_orig)

# T21: 换依赖锁 requirements.lock 内容 → 规则7
lk = repoX / "requirements.lock"
lk_orig = lk.read_bytes()
lk.write_bytes(lk_orig + b"# tamper\n")
expect_fail("T21 换依赖锁 requirements.lock 拒绝 (规则7)", "上游件 sha16 不一致", campX, repoX)
lk.write_bytes(lk_orig)

# T22: 已提交的 pins 里 pin_classes_sha256 被改 → 规则7b (合法改动能走到 7b 的路径)
repin(gitX, campX, "fx6")
pjX = json.loads((campX / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
pjX["pin_classes_sha256"]["model_freeze"] = "0" * 64
(campX / "CAMPAIGN_PINS.json").write_text(json.dumps(pjX), encoding="utf-8")
gitX("add", "-A"); gitX("commit", "-m", "fx7")
expect_fail("T22 pins 类哈希被改提交后仍拒绝 (规则7b)", "pin 类 model_freeze sha256 不一致",
            campX, repoX)

# T23: pins 缺 pin_classes 字段 → 规则5
repin(gitX, campX, "fx8")
pjX = json.loads((campX / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
del pjX["pin_classes"]
(campX / "CAMPAIGN_PINS.json").write_text(json.dumps(pjX), encoding="utf-8")
gitX("add", "-A"); gitX("commit", "-m", "fx9")
expect_fail("T23 pins 缺 pin_classes 字段拒绝 (规则5)", "缺必需字段", campX, repoX)
repin(gitX, campX, "fx10")

# T24: 写侧 fail-closed — fold_manifest 缺失时拒绝生成 pins
fm = repoX / "runs" / "fold_manifest.json"
fm_orig = fm.read_bytes()
fm.unlink()
try:
    write_campaign_pins(campX, protocol_path="profiles/p.json",
                        upstream_paths=["runs/ledger.csv", "runs/model_freeze.json",
                                        "runs/input_manifest.json", "requirements.lock"],
                        repo_root=repoX)
    check("T24 缺 fold_manifest 写 pins fail-closed", False, "未抛异常")
except CampaignGateError as e:
    check("T24 缺 fold_manifest 写 pins fail-closed",
          "pin 类" in str(e) and "fold_manifest" in str(e), str(e)[:110])
fm.write_bytes(fm_orig)

# T25: pins 类路径逃逸仓库 (..) → 规则7b 路径约束
pjX = json.loads((campX / "CAMPAIGN_PINS.json").read_text(encoding="utf-8"))
pjX["pin_classes"]["model_freeze"] = "../escape/model_freeze.json"
(campX / "CAMPAIGN_PINS.json").write_text(json.dumps(pjX), encoding="utf-8")
gitX("add", "-A"); gitX("commit", "-m", "fx11")
expect_fail("T25 pin 类路径逃逸仓库拒绝 (规则7b)", "仓库内相对路径", campX, repoX)

# ── T26: 审计2026-10-11 P1 — 库层 exec 限 fixture-only ─────────────────────────
sys.path.insert(0, str(REPO))
import certalpha.hybrid_miner as HM  # noqa: E402
GOOD26 = "def factor(data):\n    return data.get('close')\n"
try:
    HM.safe_exec_function(GOOD26)
    check("T26 库层 exec 默认拒绝 (fixture-only)", False, "竟执行成功")
except RuntimeError as e:
    check("T26 库层 exec 默认拒绝 (fixture-only)", "fixture" in str(e), str(e)[:90])
try:
    fn26 = HM.safe_exec_function(GOOD26, _fixture=True)
    check("T26b 显式 _fixture=True 放行且可调用", callable(fn26))
except Exception as e:  # noqa: BLE001
    check("T26b 显式 _fixture=True 放行且 callable", False, str(e)[:110])
src_hm = (REPO / "certalpha" / "hybrid_miner.py").read_text(encoding="utf-8")
check("T26c 生产代码零 _fixture=True 调用 (仅测试侧)",
      "safe_exec_function(rec.code, _fixture=True)" not in src_hm
      and "_fixture=True" not in src_hm.split("def safe_exec_function")[0])

# ── footer ──────────────────────────────────────────────────────────────────
total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total, "status": "pass" if passed == total
                  else "fail"}, ensure_ascii=False))
sys.exit(0 if passed == total else 1)
