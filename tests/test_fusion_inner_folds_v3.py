# -*- coding: utf-8 -*-
"""ML_INNER_FOLDS_V3 负向篡改测试件 (R20-4, 用户裁定 §五 判据 1-8).

v3 关键升级 = validator 以 builder 重建 expected 并做 canonical 全字段比较,
因此"重签攻击"(改字段后重算 manifest_sha256) 必须被拒 —— v2 在此失守。
全程合成日历, 不触生产数据/标签。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from certalpha import fusion_splits as fs  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, note: str = "") -> None:
    RESULTS.append((name, bool(cond), note))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {note}" if note and not cond else ""))


def iso_range(n_days: int, start: dt.date = dt.date(2018, 1, 2)) -> list[str]:
    days: list[str] = []
    d = start
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    return days


def resign(x: dict) -> dict:
    x.pop("manifest_sha256", None)
    x["manifest_sha256"] = fs.sha256_of(x)
    return x


def expect_error(name: str, fn) -> None:
    try:
        fn()
    except fs.InnerFoldError:
        check(name, True)
        return
    check(name, False, "未抛 InnerFoldError")


cal = iso_range(1400)
tr_start, tr_end, val_start = cal[0], cal[999], cal[1000]
m = fs.build_inner_fold_manifest(cal, 1, tr_start, tr_end, outer_val_start=val_start)

# ---- 正路径 ----
fs.validate_inner_fold_manifest(m, cal, expected_outer_fold=1)
check("V1 v3 正常构造+验证通过", True)
check("V1b schema/code 换代", m["schema_version"] == "ml-inner-folds-v3"
      and m["code_version"] == "fusion-splits-v3")
check("V1c 绑定字段齐 (prereg/builder/frozen)",
      m["prereg_sha256"] == fs.FROZEN_PREREG_SHA256 and len(m["builder_sha256"]) == 64
      and m["params_are_frozen"] is True)
_, mB = (cal, fs.build_inner_fold_manifest(cal, 1, tr_start, tr_end, outer_val_start=val_start))
check("V2 同输入重复生成 SHA 逐字一致", m["manifest_sha256"] == mB["manifest_sha256"])

# ---- 判据1: 乱序/重复日历 ----
def shuffled():
    bad = cal[:900] + cal[900:930][::-1] + cal[930:]
    fs.normalize_trading_index(bad)
expect_error("V3 乱序交易日历 → 拒 (严格递增)", shuffled)
def dup():
    fs.normalize_trading_index(cal + [cal[-1]])
expect_error("V3b 重复日 → 拒", dup)

# ---- 判据2: 生产参数偏离 v1.3 冻结集 (重签攻击) ----
for key, badval in (("mine_fraction", 0.30), ("min_fit_days", 50),
                    ("min_validation_days", 200), ("embargo_days", 0)):
    t = resign(copy.deepcopy(m))
    t["params"] = dict(t["params"]); t["params"][key] = badval
    t = resign(t)
    expect_error(f"V4 params.{key}={badval} 重签 → 拒 (参数钉死)",
                 lambda t=t: fs.validate_inner_fold_manifest(t, cal, expected_outer_fold=1))

# ---- 判据3/4: builder 重建全字段比较 (语义一致的重签也被拒) ----
# 攻击: 保持 params/prereg/builder 等元数据, 把三折 val 段整体重排为另一种
#       "内部自洽"的切分并逐字段重签 → v2 可过 (自哈希一致即放行), v3 必须拒。
alt = resign(copy.deepcopy(m))
i1 = alt["inner_folds"]["I1"]; i2 = alt["inner_folds"]["I2"]
shift = 1
i1_v = [p for p in i1["val_positions"]]
new_i1 = {**i1, "val_start": cal[i1_v[0] + shift], "val_end": cal[i1_v[-1] + shift],
          "n_val_days": i1["n_val_days"]}
new_i1["val_positions"] = list(range(i1_v[0] + shift, i1_v[-1] + shift + 1))
new_i1["fit_end"] = cal[i1_v[0] + shift - 3]
new_i1["n_fit_days"] = (i1_v[0] + shift - 3) + 1
alt["inner_folds"]["I1"] = new_i1
alt = resign(alt)
try:
    fs.validate_inner_fold_manifest(alt, cal, expected_outer_fold=1)
    v2_fail = False
except fs.InnerFoldError:
    v2_fail = True
check("V5 自洽重排切分+重签 → 拒 (builder 重建全字段比较)", v2_fail)

# ---- 判据5: mining/I1/I2/I3 空洞 (删 I2 末日 + 重签) ----
g = resign(copy.deepcopy(m))
g["inner_folds"]["I2"]["val_positions"] = g["inner_folds"]["I2"]["val_positions"][:-1]
g["inner_folds"]["I2"]["n_val_days"] -= 1
g = resign(g)
expect_error("V6 I2 尾日删除+重签 → 拒 (重建不等/覆盖空洞)",
             lambda: fs.validate_inner_fold_manifest(g, cal, expected_outer_fold=1))

# ---- 判据6: I3 不终于 train_end (提前收尾 + 重签) ----
h = resign(copy.deepcopy(m))
i3 = h["inner_folds"]["I3"]
i3["val_end"] = cal[i3["val_positions"][-2]]
i3["val_positions"] = i3["val_positions"][:-1]
i3["n_val_days"] -= 1
h = resign(h)
expect_error("V7 I3 尾日截短+重签 → 拒 (必须恰终于 outer_train_end)",
             lambda: fs.validate_inner_fold_manifest(h, cal, expected_outer_fold=1))

# ---- 判据7: prereg / builder / parent 三绑定 ----
p1 = resign(copy.deepcopy(m)); p1["prereg_sha256"] = "f" * 64; p1 = resign(p1)
expect_error("V8 prereg_sha256 篡改重签 → 拒",
             lambda: fs.validate_inner_fold_manifest(p1, cal, expected_outer_fold=1))
p2 = resign(copy.deepcopy(m)); p2["builder_sha256"] = "f" * 64; p2 = resign(p2)
expect_error("V8b builder_sha256 篡改重签 → 拒",
             lambda: fs.validate_inner_fold_manifest(p2, cal, expected_outer_fold=1))
p3 = resign(copy.deepcopy(m))
p3["parent_boundary_sha256"] = "f" * 64; p3 = resign(p3)
expect_error("V8c parent_boundary_sha256 篡改重签 → 拒",
             lambda: fs.validate_inner_fold_manifest(p3, cal, expected_outer_fold=1))
check("V8d builder_sha256 对源文件实测非空且稳定",
      fs.builder_sha256() == fs.builder_sha256() and len(fs.builder_sha256()) == 64)

# ---- 判据8: 内容级既有防线不回潮 (自哈希/日历/fold 绑定/禁区日) ----
c1 = copy.deepcopy(m); c1["inner_folds"]["I1"]["n_val_days"] += 5
expect_error("V9 改写不重签 → 拒 (自哈希门)",
             lambda: fs.validate_inner_fold_manifest(c1, cal, expected_outer_fold=1))
expect_error("V9b 日历加一天后旧 manifest → 拒",
             lambda: fs.validate_inner_fold_manifest(m, cal + [iso_range(1401)[-1]],
                                                     expected_outer_fold=1))
expect_error("V9c OF1 manifest 用于 OF2 → 拒",
             lambda: fs.validate_inner_fold_manifest(m, cal, expected_outer_fold=2))
expect_error("V9d 禁区日期 → 拒",
             lambda: fs.validate_inner_fold_manifest(
                 m, cal, expected_outer_fold=1, forbidden_dates=[cal[500]]))

# ---- 换代隔离: v2 schema manifest 必须被 v3 拒 ----
v2ish = resign({k: v for k, v in m.items() if k not in
                ("prereg_sha256", "builder_sha256", "params_are_frozen")}
               | {"schema_version": "ml-inner-folds-v2", "code_version": "fusion-splits-v1"})
expect_error("V10 v2 代 manifest → v3 拒收 (换代不重开)",
             lambda: fs.validate_inner_fold_manifest(v2ish, cal, expected_outer_fold=1))

# ---- 生产形状冒烟 ----
m_p = fs.build_inner_fold_manifest(cal, 2, cal[730], cal[1200], outer_val_start=cal[1201])
fs.validate_inner_fold_manifest(m_p, cal, expected_outer_fold=2)
check("V11 OF2 形生产冒烟", all(m_p["inner_folds"][f]["n_val_days"] >= 60
                                for f in ("I1", "I2", "I3")))

passed = sum(1 for _, ok, _ in RESULTS if ok)
print(json.dumps({"passed": passed, "total": len(RESULTS), "skipped": 0,
                  "status": "pass" if passed == len(RESULTS) else "fail",
                  "fails": [n for n, ok, _ in RESULTS if not ok]},
                 ensure_ascii=False))
sys.exit(0 if passed == len(RESULTS) else 1)
