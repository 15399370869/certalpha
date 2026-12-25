import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
r"""把每张实证图背后的原始数据导出为 CSV/JSON 附件, 输出到桌面参赛材料\图表原始数据\.

命名: 图NN_主题.csv, 与 PPT v3 (29页) 中的图号一一对应.
每个文件的数据都直接来自工程工件, 来源路径写入 00_清单_README.md.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
OUT = Path(_ca_path('CERTALPHA_USER_ROOT', "/Desktop/CertAlpha_参赛材料/图表原始数据"))
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = []  # (附件文件, 对应图, 来源工件, 说明)


def wcsv(name, header, rows, fig, src, note):
    p = OUT / name
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    MANIFEST.append((name, fig, src, note))
    print("wrote", name, len(rows), "rows")


def wjson(name, obj, fig, src, note):
    p = OUT / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    MANIFEST.append((name, fig, src, note))
    print("wrote", name)


# ---------- 图01 挖掘漏斗 ----------
wcsv("图01_挖掘漏斗.csv",
     ["阶段", "数量", "口径说明"],
     [["候选(价量+新数据)", 5570, "mine1000 4460 + mine_r24 1110"],
      ["快速过闸", 257, "mine1000 219 + r24 38 (status=pass)"],
      ["多样性选出", 52, "千因子 45 + r24 7"],
      ["官方复核过闸", 19, "千因子 15 + r24 4"],
      ["confirm入池", 1, "R24 跨风格复合 ws_20260905_152910"]],
     "PPT §2.3/图1", "certalpha_runs/mine1000_zz1000.jsonl; mine_r24_zz1000.jsonl; final_verified.json; combine_r24.log",
     "漏斗五级计数, 全部来自逐条台账")

# ---------- 图02 双向证据 ----------
wcsv("图02_双向证据.csv",
     ["面", "指标", "数值", "来源"],
     [["否决面 A1复合", "RankIC", 0.041, "confirm run d5e345/ba5394 report_snapshot"],
      ["否决面 A1复合", "ICIR", 0.376, "同上"],
      ["否决面 A1复合", "wf-ICIR", 1.55, "同上"],
      ["否决面 A1复合", "DSR", 0.0, "DSR 分母为闸门运行时台账实测 8,928 (ba5394, 修正旧硬编码 8904)"],
      ["入池面 R24跨风格复合", "RankIC", 0.077, "prescreen mean_rankic (ledger ws_...516f5b)"],
      ["入池面 R24跨风格复合", "ICIR", 0.809, "证书 ws_20260905_152910_1a0022"],
      ["入池面 R24跨风格复合", "DSR", 1.0, "同上"],
      ["入池面 R24跨风格复合", "PBO", 0.269, "同上"]],
     "PPT §2.4/图2", "certalpha_runs/workspace/ws_20260905_*/report_snapshot.json + ledger.jsonl",
     "两柱状图的全部数值")

# ---------- 图03 初筛穷举复核 ----------
rows = []
for line in open("certalpha_runs/ps_fullverify.jsonl", encoding="utf-8"):
    r = json.loads(line)
    rows.append([r.get("expr"), r.get("fam"), r.get("fast_icir"),
                 r.get("official_pass"), r.get("ic"), r.get("icir"), r.get("cov")])
wcsv("图03_初筛穷举复核4241条.csv",
     ["表达式", "家族", "快速ICIR", "官方过闸", "官方RankIC", "官方ICIR", "覆盖度"],
     rows, "PPT §2.8/图3", "certalpha_runs/ps_fullverify.jsonl",
     "4241 个被拒因子的官方复核逐条记录; 过闸 15 条即错杀(假阴性率 0.35%)")

# ---------- 图04 分组单调性 ----------
gm = [0.00292, 0.004404, 0.005988, 0.006569, 0.009231]
wcsv("图04_分组单调性.csv",
     ["分位组", "5日前瞻收益均值"],
     [[f"Q{i+1}", v] for i, v in enumerate(gm)] +
     [["monotonicity(Spearman)", 1.0], ["strict_monotonic", True],
      ["置换检验 p", "<0.001 (1000次, 无一达到观测值)"]],
     "PPT §2.5/图4", "certalpha_runs/workspace/ws_20260905_133856_516f5b/ledger.jsonl stages.prescreen",
     "入池复合因子 5 分位组收益 + 单调性读数")

# ---------- 图05 半衰期 ----------
wcsv("图05_信号半衰期.csv",
     ["滞后期k(交易日)", "噪声因子ρ(k) (ws_20260905_161006)", "平滑信号ρ(k)=exp(-k/τ), τ=5/ln2"],
     [[1, 0.752, round(2.718281828 ** (-1 / (5.0 / 0.6931471805599453)), 4)],
      [2, 0.5415, round(2.718281828 ** (-2 / (5.0 / 0.6931471805599453)), 4)],
      [3, 0.3427, round(2.718281828 ** (-3 / (5.0 / 0.6931471805599453)), 4)],
      [5, -0.032, round(2.718281828 ** (-5 / (5.0 / 0.6931471805599453)), 4)],
      [10, 0.0214, round(2.718281828 ** (-10 / (5.0 / 0.6931471805599453)), 4)],
      ["半衰期(天)", 1.74, 5.0],
      ["判定", "噪声→拒绝", "入池复合四成分实测≈5.0"]],
     "手册 §5.4 读数纵深 (PPT §2.9 已删, 转答辩储备)", "ws_20260905_161006_7add33 ledger stages.prescreen.autocorr_lags; 入池证书 signal_halflife_days",
     "噪声因子为实测 ρ(k); 平滑列为 τ=5/ln2 的理论衰减曲线(与入池因子实测半衰期5.0一致)")

# ---------- 图06 σ 双口径 ----------
wcsv("图06_DSR标定σ双口径.csv",
     ["口径", "σ_SR", "说明"],
     [["实测横截面 (清洁台账全 ICIR 观测)", 3.408, "std(ICIR)×√252, 9,919 观测, 清洁台账 2026-09-08"],
      ["幸存者近似 (仅过筛子集)", 2.99, "同式, 子集口径"],
      ["偏误", "-12.3%", "(2.99-3.408)/3.408"],
      ["试验总数", 10343, ".locks/trial_events.jsonl process_entry (封包时点快照)"],
      ["ICIR观测数", 9919, "icir_observed 事件"],
      ["检验力预算比", 331, "9,932/30"]],
     "PPT §3.1/图6", "orchestrator dsr_population; .locks/trial_events.jsonl (清洁台账 2026-09-08 实测重算)",
     "DSR 零界 ≈ σ_SR·√(2 ln N) 的两个输入")

# ---------- 图07 数据底座 ----------
def count_csv(d):
    p = Path(d)
    return len(list(p.glob("*.csv"))) if p.exists() else None
nv = count_csv(_ca_path('CERTALPHA_WS_ROOT', "/data/fund_cache/value"))
ne = count_csv(_ca_path('CERTALPHA_WS_ROOT', "/data/fund_cache/estimate"))
nf = count_csv(_ca_path('CERTALPHA_WS_ROOT', "/data/fund_cache/finance"))
wcsv("图07_数据底座覆盖.csv",
     ["数据集", "票CSV数(实测目录)", "材料口径", "时间范围", "PIT处理"],
     [["行情·挖掘段(中证1000)", 430, "430票×2838日", "2015-01-05~2026-09-01", "成分快照长历史子集(1000成分中430只有2015年起行情)"],
      ["行情·确认段(中证1000)", 981, "981票×726日", "2023-09-06~2026-09-04", "同一指数当前成分; 与挖掘段差异根因=缓存TTL刷新重置为3年窗口(已修复)"],
      ["估值", nv, 1800, "2018-01-02 起", "数据日期即生效"],
      ["分析师预期", ne, 1745, "2017-2026", "研报日期 asof"],
      ["财务摘要", nf, 1800, "按报告期", "保守滞后(年报+4月/季报+2月)"]],
     "PPT §2.2/图7", _ca_path('CERTALPHA_WS_ROOT', "/data/fund_cache/{value,estimate,finance}; certalpha_runs/mine_r24.log; workspace/ws_20260905_*/report_snapshot.json data字段"),
     "票CSV数为脚本实测目录计数; 预期口径 1745=1800-55(无研报小票); 行情两段口径为 2026-09-05 数据池审计结论")

# ---------- 图08 成本交互 ----------
wcsv("图08_成本衰减交互.csv",
     ["参数/读数", "值", "来源"],
     [["往返成本中位数", "18.8 bps", "ledger stages.cost v2_four_component"],
      ["成本模型", "round_trip=2*(价差+佣金)+印花税", "同上 (冲击成本未启用)"],
      ["入池复合 RankIC", 0.077, "prescreen"],
      ["ic_decay (gross-net)", 0.0000, "cost.py ic_decay_after_cost"],
      ["breakeven_holding_days", "None (20日内未翻转)", "同上"],
      ["annual_turnover", 47.13, "证书 (未扣成本前通过)"]],
     "PPT 附录B/图8", "ws_20260905_133856_516f5b ledger stages.cost/prescreen",
     "图8 曲线由 |IC|×σ_label 与 rt/h 两条线构成, 参数如上; 读数为实测")

# ---------- 图09 指标落区 ----------
d9 = json.load(open("certalpha_runs/ppt_metric_ranges.json", encoding="utf-8"))
rows = []
for layer, keys in (("L1_fast", ["rankic", "icir"]), ("L2_official_pass", ["rankic", "icir"]),
                    ("L3_confirm", ["wf_icir", "dsr", "pbo", "holdout_ic"])):
    for k in keys:
        st = d9[layer].get(k)
        if st:
            rows.append([layer, k, st["n"], st["min"], st["p25"], st["p50"], st["p75"], st["p95"], st["max"]])
rows.append(["admitted", "rankic", 1, d9["admitted"]["rankic"], "", "", "", "", d9["admitted"]["rankic"]])
rows.append(["admitted", "icir", 1, d9["admitted"]["icir"], "", "", "", "", d9["admitted"]["icir"]])
rows.append(["admitted", "wf_icir", 1, d9["admitted"]["wf_icir"], "", "", "", "", d9["admitted"]["wf_icir"]])
rows.append(["admitted", "dsr", 1, d9["admitted"]["dsr"], "", "", "", "", d9["admitted"]["dsr"]])
rows.append(["admitted", "pbo", 1, d9["admitted"]["pbo"], "", "", "", "", d9["admitted"]["pbo"]])
wcsv("图09_指标落区分布.csv",
     ["层级", "指标", "n", "min", "p25", "p50", "p75", "p95", "max"],
     rows, "PPT §2.10/图9", "certalpha_runs/ppt_metric_ranges.json (由 mine*.jsonl + workspace 证书汇总)",
     "三层漏斗×五指标分位数; admitted 为入池复合单点")

# ---------- 图10 家族落区 ----------
d10 = json.load(open("certalpha_runs/ppt_metric_detail.json", encoding="utf-8"))
FAM_CN = {"pair": "乖离-量能差", "corrvcema": "量价相关EMA", "corrcaema": "量价相关EMA(收)",
          "corrvcsm": "量价相关平滑", "volstd": "波动率", "volstdema": "波动率EMA",
          "corrvc": "量价相关", "corrca": "量价相关(收)", "cx_pv_fund": "跨风格复合"}
rows = []
for fam, st in d10["L2_by_family"].items():
    for k in ("rankic", "icir"):
        s = st[k]
        rows.append([fam, FAM_CN.get(fam, fam), k, s["n"], s["min"], s["p50"], s["max"], s["mean"]])
wcsv("图10_家族落区.csv",
     ["家族代码", "家族中文名", "指标", "n", "min", "p50", "max", "mean"],
     rows, "PPT §2.11/图10", "certalpha_runs/ppt_metric_detail.json L2_by_family",
     "官方过闸 33 因子按家族 (final_verified + poolA/B + R24 日志实测值)")

# ---------- 图11 confirm 逐个 ----------
d11 = json.load(open("certalpha_runs/ppt_confirm_detail.json", encoding="utf-8"))
wcsv("图11_confirm逐个裁决.csv",
     ["run_id", "状态", "RankIC", "ICIR", "wf-ICIR", "DSR", "PBO", "holdout_IC", "表达式"],
     [[r["run"], r["status"], r["rankic"], r["icir"], r["wf_icir"], r["dsr"], r["pbo"],
       r["holdout_ic"], r["expr"]] for r in d11],
     "PPT §2.12/图11", "certalpha_runs/workspace/*/report_snapshot.json (confirm 域)",
     "9 次 confirm 运行含复跑; A1 回填前后同指标不同 DSR 是核心证据")

# ---------- 图12 四面板证据图 (figure1) ----------
fd = json.load(open("certalpha_runs/figure_data.json", encoding="utf-8"))
wjson("图12_四面板证据图_原始序列.json", fd,
      "PPT §2.6/figure1", "certalpha_runs/figure_data.json (scripts/figure_data.py 本地重算导出)",
      "含净值/滚动IC/漏斗等序列, 键: " + ",".join(list(fd.keys())))

# ---------- README 清单 ----------
# 桌面 00_清单_README.md 为手工维护版(含图13/14/15-19 评委三例登记), 脚本不覆盖, 只打印 MANIFEST 供核对。
print("--- MANIFEST (请与桌面 00_清单_README.md 人工对齐) ---")
for name, fig, src, note in MANIFEST:
    print(f"| {name} | {fig} | {src} | {note} |")
