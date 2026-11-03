# -*- coding: utf-8 -*-
"""ML_INNER_FOLDS_V2 边界合成测试 (FUSION_PREREG v1.2 §2.0, 变更1验收件).

全程合成日历, 不触生产数据/标签。覆盖用户裁定的 12 项判据:
  1 正常三折 / 2 奇数不整除 / 3 末段多 1-2 天确定性 / 4 EMB 边界 /
  5 validation<60 拒 / 6 outer train 过短拒 / 7 I1-I3 重叠篡改拒 /
  8 outer validation 日塞入 I3 拒 / 9 final-val 日塞入拒 /
  10 calendar SHA 篡改拒 / 11 fold1 manifest 不能用于 fold2 /
  12 同输入重复生成 SHA 一致。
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
    """n_days consecutive business days starting at `start`."""
    days: list[str] = []
    d = start
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    return days


def build(n_train: int = 800, fold: int = 1, total_extra: int = 400):
    """Calendar with a clean outer-train window + a validation tail beyond it."""
    cal = iso_range(n_train + total_extra, dt.date(2018, 1, 2))
    tr_start, tr_end = cal[0], cal[n_train - 1]
    val_start = cal[n_train]
    m = fs.build_inner_fold_manifest(cal, fold, tr_start, tr_end,
                                     outer_val_start=val_start)
    return cal, m


def expect_error(name: str, fn) -> None:
    try:
        fn()
    except fs.InnerFoldError as exc:
        check(name, True, "")
        return str(exc)
    check(name, False, "未抛 InnerFoldError")
    return ""


# ---- 1. 正常三折: 构造成功且断言全过 --------------------------------------
cal, m = build()
ok = True
try:
    fs.validate_inner_fold_manifest(m, cal, expected_outer_fold=1)
except fs.InnerFoldError as exc:
    ok = False
    print("  validate 失败:", exc)
check("T1 正常三折构造+验证通过", ok)
# R20-4 (v1.3 换代): schema/code 升级为 v3; 原 v1.2 §2.0 判据 1-12 语义不变,
# 本件在 v3 builder/validator 上全量复跑, v3 新增绑定字段一并断言。
check("T1b schema 与 fold ids", m["schema_version"] == "ml-inner-folds-v3"
      and m["code_version"] == "fusion-splits-v3"
      and tuple(m["inner_folds"]) == ("I1", "I2", "I3")
      and m["params_are_frozen"] is True
      and m["prereg_sha256"] == fs.FROZEN_PREREG_SHA256)
check("T1c EMB 精确定位", all(
    m["inner_folds"][f]["fit_end"] == cal[cal.index(m["inner_folds"][f]["val_start"]) - 3]
    for f in ("I1", "I2", "I3")), "fit_end = val_start 前第 3 交易日 (2 日隔离带)")

# ---- 2. 奇数天数不能整除 3 --------------------------------------------------
cal2, m2 = build(n_train=805)   # select 段 = 805-483=322 = 3*107+1
sizes = [m2["inner_folds"][f]["n_val_days"] for f in ("I1", "I2", "I3")]
check("T2 奇数段确定性分配 (余数归末段)", sizes == [107, 107, 108], str(sizes))
fs.validate_inner_fold_manifest(m2, cal2, expected_outer_fold=1)

# ---- 3. 末段多 1/2 天的确定性规则 ------------------------------------------
cal3, m3 = build(n_train=807)   # select 段 323 = 3*107+2 → 107,108,108
sizes3 = [m3["inner_folds"][f]["n_val_days"] for f in ("I1", "I2", "I3")]
check("T3 余数 2 天全归末两块", sizes3 == [107, 108, 108], str(sizes3))

# ---- 4. EMB 边界篡改: fit_end 挪进隔离带 → 拒 -------------------------------
m4 = copy.deepcopy(m)
pos_v = cal.index(m["inner_folds"]["I2"]["val_start"])
m4["inner_folds"]["I2"]["fit_end"] = cal[pos_v - 1]      # EMB=0 违规
m4["inner_folds"]["I2"]["n_fit_days"] += 2
m4["manifest_sha256"] = fs.sha256_of({k: v for k, v in m4.items()
                                      if k != "manifest_sha256"})
expect_error("T4 fit_end 侵入 EMB 隔离带被拒",
             lambda: fs.validate_inner_fold_manifest(m4, cal, expected_outer_fold=1))

# ---- 5. validation 少于 60 日 → 构造拒 -------------------------------------
cal5, _ = build(n_train=800)
def too_short():
    fs.build_inner_fold_manifest(cal5, 1, cal5[0], cal5[799],
                                 min_validation_days=200)  # 需求 200*2+200
expect_error("T5 validation 低于下限拒绝", too_short)

# ---- 6. outer train 过短 → 拒 ----------------------------------------------
cal6 = iso_range(900)
expect_error("T6 outer train 过短拒绝",
             lambda: fs.build_inner_fold_manifest(cal6, 1, cal6[0], cal6[199],
                                                  outer_val_start=cal6[200]))

# ---- 7. I1/I2/I3 重叠篡改 → 拒 ---------------------------------------------
m7 = copy.deepcopy(m)
m7["inner_folds"]["I2"]["val_start"] = m7["inner_folds"]["I1"]["val_end"]
m7["inner_folds"]["I2"]["val_positions"] = [
    cal.index(d) for d in cal[cal.index(m7["inner_folds"]["I2"]["val_start"]):
                               cal.index(m7["inner_folds"]["I2"]["val_end"]) + 1]]
m7["inner_folds"]["I2"]["n_val_days"] = len(m7["inner_folds"]["I2"]["val_positions"])
m7["manifest_sha256"] = fs.sha256_of({k: v for k, v in m7.items()
                                      if k != "manifest_sha256"})
expect_error("T7 I1/I2 重叠篡改被拒",
             lambda: fs.validate_inner_fold_manifest(m7, cal, expected_outer_fold=1))

# ---- 8. 把 outer validation 日塞入 I3 → 拒 ----------------------------------
m8 = copy.deepcopy(m)
i3 = m8["inner_folds"]["I3"]
i3["val_end"] = m["outer_val_start"]           # 外折验证首日
i3["n_val_days"] += 1
i3["val_positions"] = list(range(cal.index(i3["val_start"]),
                                 cal.index(i3["val_end"]) + 1))
m8["manifest_sha256"] = fs.sha256_of({k: v for k, v in m8.items()
                                      if k != "manifest_sha256"})
expect_error("T8 outer validation 日塞入 I3 被拒",
             lambda: fs.validate_inner_fold_manifest(m8, cal, expected_outer_fold=1))

# ---- 9. final-val 日塞入 manifest → 拒 --------------------------------------
final_days = [m["inner_folds"]["I3"]["val_end"]]     # 假装该日属 final-val
expect_error("T9 禁区日期(final-val)出现即拒",
             lambda: fs.validate_inner_fold_manifest(
                 m, cal, expected_outer_fold=1, forbidden_dates=final_days))
m9 = copy.deepcopy(m)
m9["inner_folds"]["I1"]["fit_start"] = iso_range(3, dt.date(2026, 1, 5))[0]  # 越出日历+禁区
m9["manifest_sha256"] = fs.sha256_of({k: v for k, v in m9.items()
                                      if k != "manifest_sha256"})
expect_error("T9b fit 起点塞入日历外禁区日期被拒",
             lambda: fs.validate_inner_fold_manifest(
                 m9, cal, expected_outer_fold=1,
                 forbidden_dates=[m9["inner_folds"]["I1"]["fit_start"]]))

# ---- 10. calendar SHA 篡改 → 拒 ---------------------------------------------
m10 = copy.deepcopy(m)
m10["calendar_sha256"] = "0" * 64
m10["manifest_sha256"] = fs.sha256_of({k: v for k, v in m10.items()
                                       if k != "manifest_sha256"})
expect_error("T10 calendar_sha256 篡改被拒",
             lambda: fs.validate_inner_fold_manifest(m10, cal, expected_outer_fold=1))
# 日历本身多一天 → SHA 变 → 旧 manifest 拒
expect_error("T10b 日历变化后旧 manifest 被拒",
             lambda: fs.validate_inner_fold_manifest(
                 m, cal + [iso_range(1200)[-1]], expected_outer_fold=1))
check("T10c 输入日历变化会改变 calendar SHA",
      fs.calendar_sha256(cal) != fs.calendar_sha256(cal[:-1]))

# ---- 11. fold1 manifest 不能用于 fold2 --------------------------------------
expect_error("T11 OF1 manifest 拒绝用于 OF2",
             lambda: fs.validate_inner_fold_manifest(m, cal, expected_outer_fold=2))
cal_f2, m_f2 = build(fold=2)
check("T11b fold2 manifest SHA ≠ fold1 (parent 绑定生效)",
      m_f2["manifest_sha256"] != m["manifest_sha256"]
      and m_f2["parent_boundary_sha256"] != m["parent_boundary_sha256"])

# ---- 12. 同输入重复生成完全一致 ------------------------------------------------
_, mA = build()
_, mB = build()
check("T12 同输入重复生成 SHA 一致 (确定性)",
      mA["manifest_sha256"] == mB["manifest_sha256"]
      and json.dumps(mA, sort_keys=True) == json.dumps(mB, sort_keys=True))

# ---- 附加: 内容哈希自锁 + 位置↔文本一致性 ------------------------------------
mX = copy.deepcopy(m)
mX["inner_folds"]["I1"]["n_val_days"] += 5
expect_error("T13 内容改写未同步 manifest SHA → 拒",
             lambda: fs.validate_inner_fold_manifest(mX, cal, expected_outer_fold=1))
mY = copy.deepcopy(m)
i2 = mY["inner_folds"]["I2"]
i2["val_positions"] = i2["val_positions"][:-1]   # 文本未变, 位置表被削
mY["manifest_sha256"] = fs.sha256_of({k: v for k, v in mY.items()
                                      if k != "manifest_sha256"})
expect_error("T14 日期位置与日期文本不一致被拒",
             lambda: fs.validate_inner_fold_manifest(mY, cal, expected_outer_fold=1))

# ---- 生产口径冒烟: 用真外折边界形状 (2018-01-02 起 969 交易日 OF1 形) 构造成功
cal_p = iso_range(1400, dt.date(2017, 12, 26))
m_p = fs.build_inner_fold_manifest(cal_p, 1, cal_p[3], cal_p[971],
                                   outer_val_start=cal_p[972])
fs.validate_inner_fold_manifest(m_p, cal_p, expected_outer_fold=1)
check("T15 OF1 形 (≈24月训练) 三内折各 ≥60 日成立",
      all(m_p["inner_folds"][f]["n_val_days"] >= 60 for f in ("I1", "I2", "I3")),
      str([m_p["inner_folds"][f]["n_val_days"] for f in ("I1", "I2", "I3")]))

# OF3 形: 144 日训练的折不可能有 3×60 inner validation → 必须 fail closed
cal_q = iso_range(1400, dt.date(2017, 12, 26))
def of3_short():
    fs.build_inner_fold_manifest(cal_q, 3, cal_q[600], cal_q[600 + 143],
                                 outer_val_start=cal_q[600 + 144])
expect_error("T16 OF3 形短训练段 fail-closed (不静默降配)", of3_short)

passed = sum(1 for _, ok, _ in RESULTS if ok)
print(json.dumps({"passed": passed, "total": len(RESULTS),
                  "fails": [n for n, ok, _ in RESULTS if not ok]},
                 ensure_ascii=False))
sys.exit(0 if passed == len(RESULTS) else 1)
