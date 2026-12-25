import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""生成评委三例原始数据附件 → 桌面 图表原始数据/。
全部数字直接读工程工件, 禁止手填。来源在每张 CSV 的 来源工件 列/尾注。"""
import json, csv, os, sys

OUT = _ca_path('CERTALPHA_USER_ROOT', r"/Desktop/CertAlpha_参赛材料/图表原始数据")
os.makedirs(OUT, exist_ok=True)

def wcsv(name, header, rows, note=""):
    p = os.path.join(OUT, name)
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if note:
            w.writerow([f"# 来源: {note}"])
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name, len(rows), "rows")

# ============ 例1: A3 无泄漏重建 ============
# 工件: mine1000_zz1000.jsonl (泄漏口径全样本), mine_a3_train.jsonl (train-only 无泄漏),
#       poolA_verified.json (无泄漏官方复核 7/14), final_verified.json (泄漏口径官方复核 15)
m1 = {}
for line in open("certalpha_runs/mine1000_zz1000.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("expr"):
        m1[r["expr"]] = r
m3 = {}
for line in open("certalpha_runs/mine_a3_train.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("expr"):
        m3[r["expr"]] = r

n1_pass = sum(1 for r in m1.values() if r.get("status") == "pass")
n3_pass = sum(1 for r in m3.values() if r.get("status") == "pass")
print("泄漏口径候选", len(m1), "过闸", n1_pass, "| 无泄漏候选", len(m3), "过闸", n3_pass)

poolA = json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
pa_pass = sum(1 for r in poolA if r.get("passed_off"))
fv = json.load(open("certalpha_runs/final_verified.json", encoding="utf-8"))
# final_verified 结构探测
if isinstance(fv, dict):
    fv_rows = fv.get("rows") or fv.get("factors") or []
else:
    fv_rows = fv
fv_pass = sum(1 for r in fv_rows if r.get("passed") or r.get("passed_off") or r.get("official_pass"))
print("poolA 官方通过", pa_pass, "/", len(poolA), "| final_verified 行", len(fv_rows), "过", fv_pass)

# 漏斗表 (实测两口径, 修订后)
rows = [
    ["同一批候选", len(m1), "mine1000_zz1000.jsonl 实际行数(逐条表达式去重)"],
    ["快速过闸·泄漏口径(全样本IC)", n1_pass, "status=pass; 用2015-2026全样本算IC/ICIR选池=选择污染"],
    ["快速过闸·无泄漏口径(仅train≤2022)", n3_pass, "mine_a3_train.jsonl status=pass; 快速评估只用≤2022-12-31"],
    ["泄漏口径→官方复核过闸", fv_pass, "final_verified.json (泄漏口径选池官方复核)"],
    ["无泄漏口径→官方复核过闸", pa_pass, "poolA_verified.json passed_off=True / 14 复核"],
    ["快速缩水率%", round((n1_pass - n3_pass) / n1_pass * 100, 1), "(219-31)/219"],
    ["官方缩水率%", round((fv_pass - pa_pass) / fv_pass * 100, 1), "(15-7)/15"],
]
wcsv("图15_A3无泄漏重建漏斗.csv",
     ["阶段", "数量", "口径说明"], rows,
     "certalpha_runs/mine1000_zz1000.jsonl + mine_a3_train.jsonl + final_verified.json + poolA_verified.json (2026-09-08 实测两口径, 修正旧 87%)")

# 同批逐条两口径对照 (过程证据)
both = 0
rows = []
for expr, r1 in m1.items():
    r3 = m3.get(expr)
    if r3 is None:
        continue
    both += 1
    rows.append([
        expr, r1.get("fam", ""), r3.get("fam", ""),
        r1.get("ic", ""), r1.get("icir", ""), r1.get("status", ""),
        r3.get("ic", ""), r3.get("icir", ""), r3.get("status", ""),
    ])
print("两口径共有表达式:", both)
rows.sort(key=lambda x: (x[5] != "pass", x[8] != "pass", -(x[4] if isinstance(x[4], (int, float)) else 0)))
wcsv("图15b_A3同批4460逐条两口径.csv",
     ["表达式", "家族(泄漏口径)", "家族(无泄漏)", "IC_全样本", "ICIR_全样本", "状态_全样本",
      "IC_train仅", "ICIR_train仅", "状态_train仅"],
     rows,
     "mine1000_zz1000.jsonl × mine_a3_train.jsonl 按表达式逐条对齐; 同一候选在全样本(有泄漏)与train-only(无泄漏)两口径下的实测IC/ICIR与过闸判定")

# 官方复核逐条 (无泄漏池A, 过程证据)
rows = []
for r in poolA:
    rows.append([r.get("expr", ""), r.get("icir", ""), r.get("ic_off", ""), r.get("icir_off", ""),
                 r.get("cov_off", ""), r.get("to_off", ""), r.get("mono_off", ""), r.get("passed_off", "")])
wcsv("图15c_A3无泄漏池A官方复核14条.csv",
     ["表达式", "快速ICIR(train)", "官方RankIC", "官方ICIR", "覆盖度", "年化换手", "单调性", "官方通过"],
     rows,
     "certalpha_runs/poolA_verified.json 官方prescreen逐条复核; passed_off=True 共 7 条")

# ============ 例2: 冲击成本 ============
d = json.load(open("certalpha_runs/survivorship_stress/四方对账_postG3.json", encoding="utf-8"))
rows = []
for k in d["D_noimpact"]:
    a, b = d["D_noimpact"][k], d["B_impact"][k]
    rows.append([k, a["ann"], b["ann"], round((a["ann"] - b["ann"]) * 100, 1),
                 a["sharpe"], b["sharpe"], a["mdd"], b["mdd"],
                 b["imp_mean"], b["imp_worst"], a["periods"]])
avg = d["summary"]["impact_avg_pp"]
rows.append(["四因子平均", "", "", avg, "", "", "", "", "", "", ""])
wcsv("图16_冲击成本前后对账.csv",
     ["因子", "年化_无冲击(D)", "年化_加平方根冲击(B)", "虚增pp",
      "Sharpe_无", "Sharpe_有", "MDD_无", "MDD_有",
      "冲击均值bps", "冲击最差bps", "期数"],
     rows,
     "certalpha_runs/survivorship_stress/四方对账_postG3.json (2026-09-08 postG3+G4 同窗重跑 2018-01-02~2026-09-05); 冲击模型 impact=k·σ_daily·√(Q/ADV), Q=组合名义/top_n, ADV=20日日均成交额(信号日及之前,无前视), 代码 certalpha/orchestrator.py F2 段")

# ============ 例3: DSR 否决/放行 ============
def snap(ws):
    p = f"certalpha_runs/workspace/{ws}/report_snapshot.json"
    d = json.load(open(p, encoding="utf-8"))
    led = json.loads(open(f"certalpha_runs/workspace/{ws}/ledger.jsonl", encoding="utf-8").readlines()[0])
    st = led.get("stages") or {}
    fc = st.get("fullcheck") or {}
    dsr = fc.get("dsr") or {}
    pop = st.get("dsr_population") or {}
    m = d.get("metrics") or {}
    f = d.get("factor") or {}
    return {
        "name": f.get("name", ""), "rankic": m.get("rankic"), "icir": m.get("icir"),
        "wf": m.get("wf_icir"), "dsr": m.get("dsr"), "pbo": m.get("pbo"),
        "dsr_n": dsr.get("n_trials"), "sr_ann": dsr.get("sr_annualized"),
        "sr0": dsr.get("sr0_threshold"), "prob": dsr.get("probability"),
        "raw": pop.get("raw_trials"), "eval": pop.get("evaluable_trials"),
        "sample": pop.get("dsr_sample_size"), "protocol": pop.get("protocol_hash"),
        "verdict": led.get("verdict") or d.get("status"),
    }

a1 = snap("ws_20260904_143136_ba5394")     # A1 复合 → DSR=0 拒绝
r24 = snap("ws_20260905_133856_516f5b")    # 跨风格复合 → DSR=1.0 放行
r24b = snap("ws_20260905_152910_1a0022")   # 同因子签证书时刻
print("A1:", json.dumps(a1, ensure_ascii=False))
print("R24:", json.dumps(r24, ensure_ascii=False))

rows = [
    ["否决面", a1["name"], a1["rankic"], a1["icir"], a1["wf"], a1["dsr"], a1["pbo"],
     a1["dsr_n"], a1["sr_ann"], a1["sr0"], a1["prob"], a1["raw"], a1["eval"], a1["sample"],
     a1["protocol"], a1["verdict"], "ws_20260904_143136_ba5394"],
    ["放行面", r24["name"], r24["rankic"], r24["icir"], r24["wf"], r24["dsr"], r24["pbo"],
     r24["dsr_n"], r24["sr_ann"], r24["sr0"], r24["prob"], r24["raw"], r24["eval"], r24["sample"],
     r24["protocol"], r24["verdict"], "ws_20260905_133856_516f5b"],
    ["放行面·签证书", r24b["name"], r24b["rankic"], r24b["icir"], r24b["wf"], r24b["dsr"], r24b["pbo"],
     r24b["dsr_n"], r24b["sr_ann"], r24b["sr0"], r24b["prob"], r24b["raw"], r24b["eval"], r24b["sample"],
     r24b["protocol"], r24b["verdict"], "ws_20260905_152910_1a0022"],
]
wcsv("图17_DSR否决放行对照.csv",
     ["面", "因子", "RankIC", "ICIR", "wf-ICIR", "DSR", "PBO",
      "DSR分母n_trials(gate实测)", "SR年化", "SR零界阈值", "DSR概率",
      "台账raw试验", "可评估试验", "DSR横截面样本", "协议域", "裁决", "来源工件"],
     rows,
     "两个 workspace 的 report_snapshot.json + ledger.jsonl stages.fullcheck.dsr / stages.dsr_population; DSR 分母为闸门运行时实测值(ba5394 n=8928), 修正旧硬编码 8904")

# ============ 例4: 挖掘因子明细 (官方过闸因子逐条) ============
# final_verified.json 逐条
rows = []
for r in fv_rows:
    if isinstance(r, dict) and (r.get("passed") or r.get("passed_off") or r.get("official_pass")):
        rows.append([r.get("expr") or r.get("hypothesis") or r.get("factor_id", ""),
                     r.get("fam", r.get("family", "")),
                     r.get("ic", r.get("ic_off", "")), r.get("icir", r.get("icir_off", "")),
                     r.get("cov", r.get("cov_off", "")), r.get("to", r.get("to_off", ""))])
print("final_verified 过闸明细行:", len(rows))
if rows:
    wcsv("图18_官方过闸因子明细.csv",
         ["表达式", "家族", "RankIC", "ICIR", "覆盖度", "年化换手"], rows,
         "certalpha_runs/final_verified.json (泄漏口径选池官方复核过闸因子逐条)")

# poolA 无泄漏过闸 7 条也并入 (已在图15c, 这里跳过)

# ============ 例5: RAG 文章选编清单 ============
kb = json.load(open(_ca_path('CERTALPHA_WS_ROOT', r"/data/kb_corpus.json"), encoding="utf-8"))
# 选取与本项目直接相关的代表文章 (真实存在于语料)
WANT = [
    "Alpha-GPT",                                      # LLM 交互式 alpha 挖掘 — 项目核心路线
    "Deep Reinforcement Learning in Factor Investment",
    "Factor-MCLS",
    "From Factor Models to Deep Learning",
    "DecisionLLM",
    "The Role of Deep Learning in Financial Asset Management",
    "Deep Reinforcement Learning for Asset Allocation: Reward Clipping",
    "Market Regime Council",
    "Factor Representation and Decision Making",
    "Breaking the Cold-Start Barrier",
]
rows = []
sel = []
for f in kb["files"]:
    for w in WANT:
        if w.lower() in (f.get("title") or "").lower():
            rows.append([f["title"], f["date"], f["source"], f["type"],
                         ";".join(f.get("tags") or []), f["file"]])
            sel.append(f["file"])
            break
print("RAG 选编:", len(rows), "篇")
wcsv("图19_RAG知识库选编清单.csv",
     ["标题", "日期", "来源", "类型", "标签", "文件名"], rows,
     _ca_path('CERTALPHA_WS_ROOT', "/data/kb_corpus.json (70篇语料中选取与LLM因子挖掘直接相关的代表篇目; 全库清单=kb_corpus.json)"))
# 拷贝选编文章原文
import shutil
srcdir = _ca_path('CERTALPHA_WS_ROOT', r"/data")
dstdir = os.path.join(OUT, "RAG文章选编")
os.makedirs(dstdir, exist_ok=True)
ok = 0
for fn in sel:
    sp = os.path.join(srcdir, fn)
    if os.path.exists(sp):
        shutil.copy2(sp, os.path.join(dstdir, fn))
        ok += 1
    else:
        print("MISS md:", fn)
print("RAG 文章拷贝", ok, "/", len(sel))
# 全库索引也放一份
shutil.copy2(os.path.join(srcdir, "kb_corpus.json"), os.path.join(dstdir, "kb_corpus_全库70篇索引.json"))
print("kb_corpus 索引已拷贝")
