"""P0-2 DeepSeek 实调探针 — 实测 propose() 的 JSON 服从率.

用法:
    python scripts/p02_deepseek_probe.py            # 需 CERTALPHA_API_KEY
    python scripts/p02_deepseek_probe.py --selftest  # 离线: _extract_json 鲁棒性自测

实调模式: 用 OpenAICompatClient 调真实 DeepSeek, 连续 N 轮 propose(),
统计 JSON 解析成功率 + 合同校验通过率 + 平均耗时。任何一轮输出非 JSON
或过不了合同(空 rationale 等)都会触发 _extract_json 重试/修复路径。

无 key 时实调模式会清晰报错并提示设置方式——**不伪造、不降级冒充实调**。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.llm_adapter import (HypothesisAgent, OpenAICompatClient,
                                   _extract_json)

from certalpha._paths import NOTES_DIR
QUERY = "A股截面因子挖掘 因子构建 异象"


def selftest_extract_json() -> int:
    """离线自测: _extract_json 对畸形 LLM 输出的容错。"""
    cases = [
        # (输出, 期望能解析出 expression)
        ('{"factor_id":"a","hypothesis":"h","economic_rationale":"r","expression":"rank(close)","params":{}}', True),
        ('```json\n{"factor_id":"b","hypothesis":"h","economic_rationale":"r","expression":"rank(close)","params":{}}\n```', True),
        ('好的，这是你的因子：{"factor_id":"c","hypothesis":"h","economic_rationale":"r","expression":"rank(close)","params":{"window":5}}，请查收', True),
        ('{}', False),                                  # 空对象: 合同过不了
        ('不是JSON', False),                             # 无 JSON
        ('{"factor_id":"d","hypothesis":"h","economic_rationale":"r","expression":"rank(close)"', True),  # 截断JSON(贪婪匹配到闭合}
    ]
    n_ok = 0
    for text, expect in cases:
        try:
            d = _extract_json(text)
            got = "expression" in d
        except Exception:
            got = False
        ok = (got == expect)
        n_ok += int(ok)
        print(("PASS " if ok else "FAIL ") + f"_extract_json({text[:40]}...) -> expr={got} expect={expect}")
    print(f"\n== 离线自测: {n_ok}/{len(cases)} ==")
    return 0 if n_ok == len(cases) else 1


def probe_real(n_rounds: int = 3) -> int:
    key = os.environ.get("CERTALPHA_API_KEY", "")
    if not key:
        print("CERTALPHA_API_KEY 未设置 — 无法实调 DeepSeek。")
        print("  设置方式(Windows PowerShell):")
        print("    $env:CERTALPHA_API_KEY = \"sk-...\"")
        print("  (可选) $env:CERTALPHA_BASE_URL / $env:CERTALPHA_MODEL")
        print("设置后重跑本脚本即执行真实 propose() 采样。")
        print("** 不伪造实调结果: 无 key 时本探针只做离线自测(--selftest)。**")
        return 2

    client = OpenAICompatClient(api_key=key)
    agent = HypothesisAgent(client=client, notes_dir=NOTES_DIR, kb_top_k=3)
    print(f"== DeepSeek 实调: model={client.model} rounds={n_rounds} ==")
    stats = {"json_ok": 0, "contract_ok": 0, "rounds": 0, "times": []}
    for seq in range(1, n_rounds + 1):
        t0 = time.perf_counter()
        try:
            spec = agent.propose([], seq=seq, query=QUERY)   # 首轮无淘汰史
            dt = time.perf_counter() - t0
            stats["json_ok"] += 1
            stats["contract_ok"] += 1
            stats["times"].append(round(dt, 2))
            print(f"  round {seq}: OK ({dt:.1f}s) id={spec.factor_id} "
                  f"expr={spec.expression[:60]!r} kb={spec.source.kb_docs[:2]}")
        except ValueError as e:                              # JSON 解析或合同失败
            dt = time.perf_counter() - t0
            stats["times"].append(round(dt, 2))
            print(f"  round {seq}: FAIL ({dt:.1f}s) {str(e)[:100]}")
        stats["rounds"] = seq
    n = max(stats["rounds"], 1)
    print(f"\n== 结果: JSON 服从率 {stats['json_ok']}/{n} ｜ 合同通过率 "
          f"{stats['contract_ok']}/{n} ｜ 平均 {sum(stats['times'])/n:.1f}s ==")
    if stats["json_ok"] < n:
        print("提示: 服从率不足 → 增强 SYSTEM_PROMPT 的 JSON 约束 + "
              "_extract_json 重试提示词(见评估建议 P0-2)")
    return 0 if stats["contract_ok"] == n else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="离线 _extract_json 鲁棒性自测")
    ap.add_argument("--rounds", type=int, default=3, help="实调轮数")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest_extract_json())
    sys.exit(probe_real(n_rounds=args.rounds))


if __name__ == "__main__":
    main()
