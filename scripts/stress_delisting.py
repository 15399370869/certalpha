import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""F1 幸存者偏差压力测试: 退市股最后一年收益画像 vs 幸存池.

问题: 回测池 = 当前中证1000快照(1000只全幸存), 2017-2026 间 256 只退市股
从未进入回测 —— 收益被高估多少?

方法(上界估计, 保守解读):
  1. 每只退市股: 摘牌前 250/120/60 交易日累计收益(腾讯不复权日线,
     除权日有跳变但退市股分红极少, 画像级可接受; hfq 版在后台补拉)。
  2. 对照: 同期 zz1000 幸存池中位股票同窗收益。
  3. 若因子策略按"反转/低波"选到退市股的概率 p, 虚增年化 ≈ p × 退市超额亏损。
输出: certalpha_runs/f1_survivorship/stress_report.json + 图
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DL_DIR = Path(_ca_path('CERTALPHA_WS_ROOT', r"/data/akshare_cache/delisted"))
ZZ_DIR = Path(_ca_path('CERTALPHA_WS_ROOT', r"/data/akshare_cache/zz1000"))
OUT = Path(_ca_repo('/certalpha_runs/f1_survivorship'))
OUT.mkdir(parents=True, exist_ok=True)


def load(fp):
    df = pd.read_csv(fp)
    dc = df.columns[0]
    df[dc] = pd.to_datetime(df[dc].astype(str).str[:10])
    return df.sort_values(dc).reset_index(drop=True)


def cum_ret(df, n_days, col="close"):
    """最后 n_days 个交易日的累计收益(相对窗口起点)."""
    c = df[col].dropna()
    if len(c) < n_days + 1:
        return None
    w = c.iloc[-(n_days + 1):]
    base = w.iloc[0]
    return float(w.iloc[-1] / base - 1.0) if base > 0 else None


def main():
    # 1) 退市股画像
    rows = []
    for fp in sorted(DL_DIR.glob("*.csv")):
        code = fp.stem
        try:
            df = load(fp)
        except Exception:
            continue
        if len(df) < 30:
            continue
        rows.append({
            "code": code,
            "last_date": str(df[df.columns[0]].iloc[-1].date()),
            "ret_250d": cum_ret(df, 250),
            "ret_120d": cum_ret(df, 120),
            "ret_60d": cum_ret(df, 60),
        })
    d = pd.DataFrame(rows).dropna(subset=["ret_60d"])
    print(f"退市股样本: {len(d)}")

    # 2) 幸存池对照: 抽 zz1000 里 200 只, 各随机截点的 250d 收益分布
    rng = np.random.default_rng(42)
    zz_files = sorted(ZZ_DIR.glob("*.csv"))[:200]
    surv = []
    for fp in zz_files:
        try:
            df = load(fp)
        except Exception:
            continue
        c = df["收盘"] if "收盘" in df.columns else df[df.columns[2]]
        c = c.dropna()
        if len(c) < 300:
            continue
        i = rng.integers(250, len(c) - 1)
        surv.append(float(c.iloc[i] / c.iloc[i - 250] - 1.0))
    surv = pd.Series(surv).dropna()
    print(f"幸存池对照样本: {len(surv)}")

    def stats(s, name):
        s = pd.Series(s).dropna()
        return {"name": name, "n": int(len(s)), "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "p10": round(float(s.quantile(0.10)), 4),
                "share_negative": round(float((s < 0).mean()), 3)}

    prof = {
        "delisted_ret_250d": stats(d["ret_250d"], "退市股摘牌前250日"),
        "delisted_ret_120d": stats(d["ret_120d"], "退市股摘牌前120日"),
        "delisted_ret_60d": stats(d["ret_60d"], "退市股摘牌前60日"),
        "survivor_random_250d": stats(surv, "幸存池随机250日窗"),
    }
    dl250 = prof["delisted_ret_250d"]["mean"]
    sv250 = prof["survivor_random_250d"]["mean"]
    prof["excess_annualized_pp"] = round((dl250 - sv250) * 100, 2)
    print(json.dumps(prof, ensure_ascii=False, indent=1))

    # 3) 虚增上界: 假设组合每期有 p 概率持有退市股(中证1000池外退市股
    #    与中证1000成分的历史换手率参考: 每年约 2 期调整 × 1000 只 → 池内
    #    被换出后退市占比低; 这里用"若池含全部退市股"的悲观口径)
    n_pool, n_dl = 1000, len(d)
    p_hold = n_dl / (n_pool + n_dl)          # 退市股在扩展池中的权重占比
    infl_ann = -p_hold * (sv250 - dl250)     # 每年被虚增的收益率(上界)
    prof["upper_bound"] = {
        "p_hold_delisted": round(p_hold, 4),
        "annual_inflation_upper_pp": round(infl_ann * 100, 2),
        "note": "悲观上界: 假设策略等权持有扩展池(含退市股)且退市股摘牌前"
                "平均表现=画像均值; 实际因子选股有偏, 真实偏差在 0 与此上界之间",
    }
    (OUT / "stress_report.json").write_text(
        json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    d.to_csv(OUT / "delisted_profiles.csv", index=False, encoding="utf-8-sig")
    print("[saved]", OUT / "stress_report.json")


if __name__ == "__main__":
    main()
