# -*- coding: utf-8 -*-
"""canonicalize 结合律/交换律性质测试 — 用户 2026-10-10 裁定要求。

规格(用户原文): 在 + / * 等满足交换律和结合律的纯算术节点上, 递归打平同类节点,
对子节点 canonical 表示排序, 再重建规范树; 明确不对 - / / 时序算子 rank 窗口算子
做结合律处理; 新增性质测试: 任意二叉括号化与交换次序都归为同一个 canonical hash。

穷举验证: 4 个叶子 × 全部排列 × 全部二叉括号化 (Catalan), 加法与乘法各一遍。
"""
import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_ap = argparse.ArgumentParser()
_ap.add_argument("--module", default=None,
                 help="替身实现路径 (零风险预验证新版本, 不改仓库文件)")
_A = _ap.parse_args()
if _A.module:
    _spec = importlib.util.spec_from_file_location("canon_alt", _A.module)
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    canonicalize, canonical_hash = _m.canonicalize, _m.canonical_hash
    print(f"[proptest] 使用替身实现: {_A.module}", flush=True)
else:
    from certalpha.factor_search.canonicalize import canonical_hash, canonicalize  # noqa: E402

RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


def trees(items, op):
    """枚举 items 的全部二叉括号化 (Catalan 数 C_{n-1})。"""
    if len(items) == 1:
        yield items[0]
        return
    for i in range(1, len(items)):
        for l in trees(items[:i], op):
            for r in trees(items[i:], op):
                yield f"({l} {op} {r})"


LEAVES = ["rank(close)", "ts_mean(open, 10)", "volume", "2.0"]

# ── 正向: 交换 + 结合的任意组合必须归一 ────────────────────────────────────
for op in ("+", "*"):
    ref = canonicalize(f" {op} ".join(LEAVES))
    ref_hash = canonical_hash(f" {op} ".join(LEAVES))
    got, hashes, n = set(), set(), 0
    for perm in itertools.permutations(LEAVES):
        for t in trees(list(perm), op):
            got.add(canonicalize(t))
            hashes.add(canonical_hash(t))
            n += 1
    check(f"P1 '{op}' 任意括号化×任意次序 → 单一 canonical (穷举 n={n})",
          len(got) == 1 and ref in got, f"distinct_canonical={len(got)}")
    check(f"P2 '{op}' 同上 → 单一 canonical_hash", len(hashes) == 1,
          f"distinct_hash={len(hashes)}")
    check(f"P3 '{op}' 左结合书写形式与参考一致", ref in got)

# 混合: 加乘各自打平不互相污染
mix = set()
for a in ("(close + open) * volume", "volume * (close + open)",
          "(open + close) * volume", "volume * (open + close)"):
    mix.add(canonicalize(a))
check("P4 加乘混写 (交换律跨层) 归一", len(mix) == 1, f"distinct={len(mix)}")

# ── 负向: 不满足结合律/交换律的节点必须保持可区分 ──────────────────────────
NEG = [
    ("((close - open) - volume)", "(close - (open - volume))", "减法结合律"),
    ("((close / open) / volume)", "(close / (open / volume))", "除法结合律"),
    ("(close - open)", "(open - close)", "减法交换律"),
    ("(close / open)", "(open / close)", "除法交换律"),
    ("((close ** 2.0) ** 3.0)", "(close ** (2.0 ** 3.0))", "幂结合律"),
    ("(close + open)", "(close * open)", "加乘不同"),
    ("ts_mean(close, 10)", "ts_mean(close, 20)", "窗口算子"),
    ("rank(close)", "rank(open)", "rank 算子"),
    ("ts_std(close, 10)", "ts_mean(close, 10)", "不同时序算子"),
]
for x, y, tag in NEG:
    try:
        check(f"N1 [{tag}] 保持可区分: {x[:34]} != {y[:30]}",
              canonicalize(x) != canonicalize(y))
    except Exception as e:
        check(f"N1 [{tag}] 保持可区分", False, f"raised {type(e).__name__}: {e}")

# ── 负号折叠: 按 AST 结构折叠, 嵌套时不得丢括号 ─────────────────────────────
check("N2 -(-(close)) → close",
      canonicalize("-(-(close))") == canonicalize("close"))
try:
    lhs = canonicalize("-(-((close + open))) * volume")
    rhs = canonicalize("((close + open) * volume)")
    check("N3 负号折叠后嵌套乘法不丢括号 (字符串前缀推断会在此出错)",
          lhs == rhs, f"lhs={lhs} rhs={rhs}")
except Exception as e:
    check("N3 负号折叠后嵌套乘法不丢括号", False, f"raised {type(e).__name__}: {e}")

total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total, "skipped": 0,
                  "status": "pass" if passed == total else "fail"}, ensure_ascii=False))
sys.exit(0 if passed == total else 1)
