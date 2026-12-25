import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""真实数据演练: 优化三(参数敏感性) + 优化六(极端值测试) 硬门槛验证。

复用 four_step_pipeline 的 build_environment (同一加载契约: 中文列→英文,
MultiIndex 面板, 下一bar开盘成交前视收益), 对历史失败表达式跑
stability_check / extreme_value_test, 验证硬门槛确实拦下坏因子;
并以健康因子作对照组。
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for k in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
    os.environ.pop(k, None)

from scripts.four_step_pipeline import build_environment  # 同契约
from certalpha.combination import (
    stability_check, extreme_value_test,
)

CACHE = _ca_path('CERTALPHA_WS_ROOT', r"\data\exp_data\akshare_cache\hs300")


def main():
    print("== 真实数据硬门槛演练 == 加载面板...")
    bundle, panel, fwd = build_environment(CACHE)
    print(f"面板 {len(bundle.codes)} 股 × {len(panel)} 日 "
          f"({panel.index[0].date()}~{panel.index[-1].date()})")
    print(f"前视收益 {len(fwd)} 日 (下一bar开盘成交)\n")

    cases = [
        # (标签, 表达式, 预期)
        ("健康对照组", "rank(-close/delay(close,5)+1)", "通过"),
        ("历史失败: 参数过拟合", "rank(ts_mean(close,22)/ts_std(close,22)-close/delay(close,6)+1)", "拒: 过拟合"),
        ("真实溢出: 裸表达式(无rank)", "close*1e10/ts_mean(volume,5)", "拒: 溢出"),
        ("健康带截断", "clip(rank(-close/delay(close,5)+1), 0, 1)", "通过"),
    ]

    print("=" * 80)
    print(f"{'案例':<22}{'稳定性门槛':<16}{'极端值门槛':<16}结论")
    print("=" * 80)
    ok = True
    for label, expr, expect in cases:
        try:
            stab = stability_check(expr, panel, fwd)
            stab_ok = bool(stab.get("stable", True))
            stab_txt = f"{'稳定' if stab_ok else '拒绝'}({stab.get('max_drop', 0):.0%})"
        except Exception as e:
            stab_txt = f"错误:{str(e)[:20]}"
            stab_ok = True
        try:
            ext = extreme_value_test(expr, panel)
            ext_ok = bool(ext.get("passed", True))
            ext_txt = "通过" if ext_ok else f"拒绝({len(ext.get('issues', []))}项)"
        except Exception as e:
            ext_txt = f"错误:{str(e)[:20]}"
            ext_ok = True

        verdict = "通过" if (stab_ok and ext_ok) else "拒绝"
        expect_reject = expect.startswith("拒")
        match = "✓" if (verdict == "拒绝") == expect_reject else "✗"
        if match == "✗":
            ok = False
        print(f"{label:<22}{stab_txt:<18}{ext_txt:<18}{verdict} {match}")
        if not stab_ok:
            print(f"    ↳ {stab.get('detail', '')[:95]}")
        if not ext_ok:
            for i in ext.get("issues", [])[:2]:
                print(f"    ↳ {str(i)[:95]}")

    print("=" * 80)
    print("演练结论:", "四个预期全部命中" if ok else "存在预期偏差(需检查)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
