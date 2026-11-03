# -*- coding: utf-8 -*-
"""F4+G1 实验者偏差修复回归: 封存段全局消耗登记(重叠度版).

场景: 旧设计 seal 键含 protocol_hash, 改阈值即得新 seal —— 封存段可被
"换协议"反复查看。F4: (data_hash, 切点) 全局首用登记。
G1(2026-09-08 第三轮审计): F4 按切点精确字符串判同段 —— 切点滑一天
(封存段 99% 重叠)即得新 key 放行, 且工作台动态切点每次必变。
现按重叠度归并: 与已消耗段重叠≥50% 一律视为同段。
G5: 首用判定返回值直传, 不再走 os.environ 握手(并发竞态)。
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from certalpha import holdout as H

PASS = 0
FAIL = 0


def check(tag, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {tag}")
    else:
        FAIL += 1
        print(f"[FAIL] {tag}")


def main():
    tmp = tempfile.mkdtemp(prefix="f4_seal_")
    reg_fp = os.path.join(tmp, "registry.json")
    orig_reg, orig_dir = H.REGISTRY_FP, H.SEAL_DIR
    H.REGISTRY_FP, H.SEAL_DIR = reg_fp, tmp
    DH = "dh123"

    def seed(entries):
        json.dump(entries, open(reg_fp, "w", encoding="utf-8"),
                  ensure_ascii=False)

    try:
        # 1) 无登记 → 首用返回 True(G5: 返回值直传, 无 env 标志)
        os.environ.pop("CERTALPHA_HOLDOUT_REPRODUCTION", None)
        first = H._enforce_global_holdout_registry(
            "2024-01-01", "protoA", data_hash=DH, holdout_end="2026-09-01")
        check("首用返回True", first is True)
        check("G5无env握手", "CERTALPHA_HOLDOUT_FIRST_USE" not in os.environ)

        # 2) 已登记 + 同切点同协议 → 放行(返回 False=非首用)
        seed({f"{DH}|2024-01-01": {"first_used_at": "2026-01-01 00:00:00",
                                   "protocol_hashes": ["protoA"],
                                   "holdout_end": "2026-09-01"}})
        r = H._enforce_global_holdout_registry(
            "2024-01-01", "protoA", data_hash=DH, holdout_end="2026-09-01")
        check("同切点同协议放行", r is False)

        # 3) 已登记 + 新协议(改阈值场景) → 拒绝
        try:
            H._enforce_global_holdout_registry(
                "2024-01-01", "protoB", data_hash=DH, holdout_end="2026-09-01")
            check("换协议拒绝", False)
        except RuntimeError as e:
            check("换协议拒绝", "F4" in str(e) or "实验者偏差" in str(e))

        # 4) 新协议 + 显式声明复现旧协议 → 放行
        os.environ["CERTALPHA_HOLDOUT_REPRODUCTION"] = "protoA"
        r = H._enforce_global_holdout_registry(
            "2024-01-01", "protoB", data_hash=DH, holdout_end="2026-09-01")
        check("声明复现放行", r is False)
        os.environ.pop("CERTALPHA_HOLDOUT_REPRODUCTION", None)

        # 5) G1 核心: 切点滑一天(99% 重叠) → 拒绝(旧版实锤放行)
        try:
            H._enforce_global_holdout_registry(
                "2024-01-02", "protoA", data_hash=DH, holdout_end="2026-09-02")
            check("G1滑切点拒绝", False)
        except RuntimeError as e:
            check("G1滑切点拒绝", "重叠" in str(e) and "G1" in str(e))

        # 5b) G1: 动态切点(工作台换区间, 80% 处)与已消耗段重叠 → 拒绝
        try:
            H._enforce_global_holdout_registry(
                "2024-05-01", "protoA", data_hash=DH, holdout_end="2026-09-01")
            check("G1动态切点重叠拒绝", False)
        except RuntimeError as e:
            check("G1动态切点重叠拒绝", "重叠" in str(e))

        # 5c) G1: 完全不重叠的新段(起点晚于已消耗段尾) → 首用放行
        r = H._enforce_global_holdout_registry(
            "2026-10-01", "protoA", data_hash=DH, holdout_end="2027-06-01")
        check("G1不重叠新段放行", r is True)

        # 5d) G1: 旧条目无 holdout_end → 开区间尾巴保守语义(子段=100%重叠拒绝)
        seed({f"{DH}|2024-06-03": {"first_used_at": "2026-09-07 13:07:59",
                                   "protocol_hashes": ["bf107335d4562d3d"]}})
        try:
            H._enforce_global_holdout_registry(
                "2024-07-01", "protoX", data_hash="other_dh",
                holdout_end="2026-09-01")
            check("G1跨数据版本仍拦(日历段消耗)", False)
        except RuntimeError as e:
            check("G1跨数据版本仍拦(日历段消耗)", "重叠" in str(e))

        # 6) register 落盘(含 holdout_end) + 幂等
        seed({})
        H.register_holdout_consumption("2024-01-01", "protoA", data_hash=DH,
                                       holdout_end="2026-09-01")
        reg = json.load(open(reg_fp, encoding="utf-8"))
        entry = reg[f"{DH}|2024-01-01"]
        check("登记落盘", entry["protocol_hashes"] == ["protoA"]
              and entry.get("holdout_end") == "2026-09-01")
        H.register_holdout_consumption("2024-01-01", "protoA", data_hash=DH,
                                       holdout_end="2026-09-01")
        reg = json.load(open(reg_fp, encoding="utf-8"))
        check("登记幂等", len(reg[f"{DH}|2024-01-01"]["protocol_hashes"]) == 1)

        # 7) 无 data hash 且 exp_data 无指纹 → 不阻塞(旧路径)
        import certalpha.manifests as M
        orig_dm = M.data_manifest_hash
        M.data_manifest_hash = lambda *a, **k: ""
        r = H._enforce_global_holdout_registry("2024-01-01", "anything")
        check("无指纹不阻塞", r is False)
        M.data_manifest_hash = orig_dm

        # 8) _overlap_share 单元语义
        check("重叠=100%包含", H._overlap_share(
            "2024-01-01", "2026-09-01", "2024-01-02", "2026-09-02") > 0.99)
        check("重叠=0不相交", H._overlap_share(
            "2024-01-01", "2024-06-01", "2024-07-01", "2025-01-01") == 0.0)
        check("重叠=50%边界", abs(H._overlap_share(
            "2024-01-01", "2025-01-01", "2024-07-02", "2025-07-02") - 0.5) < 0.02)
    finally:
        H.REGISTRY_FP, H.SEAL_DIR = orig_reg, orig_dir
        os.environ.pop("CERTALPHA_HOLDOUT_FIRST_USE", None)
        os.environ.pop("CERTALPHA_HOLDOUT_REPRODUCTION", None)

    print(f"\n汇总: {PASS} / {PASS + FAIL}")
    print(json.dumps({"passed": PASS, "total": PASS + FAIL}))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
