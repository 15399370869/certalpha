# -*- coding: utf-8 -*-
"""CertAlpha 全市场回放 & 单因子账户图表 — Streamlit + Plotly。

展示内容：
  1. 全市场回放：从历史回测记录中提取因子绩效曲线
  2. 单因子账户：模拟账户的净值走势、持仓明细
  3. 逐笔成交：成交模拟与信号分布

启动:
    .venv\Scripts\python.exe -m streamlit run scripts/market_replay.py --server.port 8610
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

HOST = "http://127.0.0.1:8600"
REFRESH_MS = 5000  # 自动刷新间隔

st.set_page_config(page_title="CertAlpha 全市场回放", page_icon="📊",
                   layout="wide")


# ── API 工具 ─────────────────────────────────────────────────────

def api(path: str) -> dict:
    proxy_handler = urllib.request.ProxyHandler({})
    opener = urllib.request.build_opener(proxy_handler)
    try:
        with opener.open(f"{HOST}{path}", timeout=8) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"_error": str(e)}


def fmt_series(pts: list[dict]) -> pd.DataFrame:
    """将 {d, v} 点序列转为 DataFrame。"""
    if not pts:
        return pd.DataFrame(columns=["d", "v"])
    df = pd.DataFrame(pts)
    df["d"] = pd.to_datetime(df["d"])
    return df.sort_values("d")


# ── 侧边栏: 回测任务选择 ─────────────────────────────────────

st.sidebar.title("📊 CertAlpha 全市场回放")

hist = api("/api/workspace/history")
rows = hist.get("rows", []) if isinstance(hist, dict) else []

# 构建可选项 — 只保留有有效序列的任务
candidates = []
for r in rows:
    rid = r.get("runId")
    fac = r.get("factor") or {}
    ic_m = r.get("metrics") or {}
    status = r.get("status", "?")
    icon = {"success": "✅", "rejected": "❌", "failed": "💥",
            "duplicate": "🔁", "interrupted": "⏹"}.get(status, "⚪")
    label = fac.get("name", "") or rid[:16] if rid else "?"
    candidates.append({
        "display": f"{icon} {label} | {status}",
        "runId": rid,
        "status": status,
        "factor": fac,
        "rankic": ic_m.get("rankic"),
        "icir": ic_m.get("icir"),
    })

# 快速筛选有效候选
valid = []
for c in candidates:
    if not c["runId"]:
        continue
    chk = api(f"/api/workspace/runs/{c['runId']}")
    if "_error" not in chk:
        valid.append(c)

options = [c["display"] for c in valid]

if not options:
    st.info("暂无可用回测任务。先在研究工作台提交一个预筛/确认运行。")
    st.stop()

# 默认选中最新成功任务 (优先)
success_idx = next((i for i, c in enumerate(valid)
                    if c["status"] == "success"), 0)
default_idx = 0
for i, c in enumerate(valid):
    if c["status"] == "success":
        default_idx = i
        break
default_idx = min(default_idx, len(options) - 1)

pick = st.sidebar.selectbox("选择回测任务", options, index=default_idx)
sel_idx = options.index(pick)
sel = valid[sel_idx]
run_id = sel["runId"]

st.sidebar.markdown("---")
st.sidebar.caption(f"轮询间隔 {REFRESH_MS}ms · 数据源 {HOST}")
st.sidebar.caption(f"RankIC: {sel.get('rankic', 'N/A')}  ICIR: {sel.get('icir', 'N/A')}")
if st.sidebar.button("🔄 刷新数据"):
    st.cache_data.clear()


# ── 主面板 ───────────────────────────────────────────────────

st.title(f"📊 {sel['factor'].get('name', run_id[:20])}")
st.caption(f"运行ID: {run_id}  |  状态: {sel['status']}")


@st.fragment(run_every=REFRESH_MS / 1000.0)
def live_panel():
    d = api(f"/api/workspace/runs/{run_id}")
    if "_error" in d:
        st.error(f"工作台不可达: {d['_error']}")
        return

    # ── 1. 因子IC走势曲线 ─────────────────────────────
    ic_daily = d.get("ic_daily") or (d.get("ic", {}) or {}).get("daily") or []
    ic_df = fmt_series(ic_daily)

    # ── 2. 净值和基准 ─────────────────────────────
    portfolio = d.get("portfolio_execution") or d.get("portfolio") or {}
    nav = portfolio.get("nav_series") or []
    bench = portfolio.get("bench_series") or []
    nav_df = fmt_series(nav)
    bench_df = fmt_series(bench)

    # ── 3. 回撤 ─────────────────────────────
    dd = portfolio.get("drawdown_series") or []
    dd_df = fmt_series(dd)

    # ── 布局: 上半部 3 图表 ──────────────────────────
    col1, col2 = st.columns([1, 1])

    with col1:
        if not ic_df.empty:
            fig_ic = go.Figure()
            fig_ic.add_trace(go.Scatter(
                x=ic_df["d"], y=ic_df["v"].rolling(20).mean(),
                mode="lines", name="RankIC (20日MA)",
                line=dict(color="royalblue", width=2)))
            fig_ic.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_ic.update_layout(
                title="因子IC走势 (21日滚动均值)",
                xaxis_title="日期", yaxis_title="RankIC",
                height=320, margin=dict(l=0, r=0, t=40, b=0),
                hovermode="x unified")
            st.plotly_chart(fig_ic, use_container_width=True)
        else:
            st.caption("暂无 IC 序列数据")

    with col2:
        if not dd_df.empty:
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=dd_df["d"], y=dd_df["v"] * 100,
                fill="tozeroy", mode="lines",
                name="回撤 %",
                line=dict(color="crimson", width=1.5)))
            fig_dd.update_layout(
                title="净值回撤",
                xaxis_title="日期", yaxis_title="回撤 (%)",
                height=320, margin=dict(l=0, r=0, t=40, b=0),
                hovermode="x unified")
            st.plotly_chart(fig_dd, use_container_width=True)
        else:
            st.caption("暂无回撤序列数据")

    # ── 净值走势（全宽） ──────────────────────────────
    if not nav_df.empty:
        fig_nav = make_subplots(specs=[[{"secondary_y": False}]])
        fig_nav.add_trace(go.Scatter(
            x=nav_df["d"], y=nav_df["v"],
            mode="lines", name="因子净值",
            line=dict(color="#2E86AB", width=2.5)), secondary_y=False)
        if not bench_df.empty:
            # 归一化基准到同一起点
            bench0 = bench_df["v"].iloc[0] if not bench_df.empty else 1.0
            fig_nav.add_trace(go.Scatter(
                x=bench_df["d"], y=bench_df["v"] / bench0 * nav_df["v"].iloc[0],
                mode="lines", name="基准 (归一化)",
                line=dict(color="#A23B72", width=1.5, dash="dot")),
                secondary_y=False)
        fig_nav.update_layout(
            title="因子净值 vs 基准",
            xaxis_title="日期", yaxis_title="净值",
            height=400, margin=dict(l=0, r=0, t=40, b=0),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="right", x=1))
        st.plotly_chart(fig_nav, use_container_width=True)
    else:
        st.caption("暂无净值序列数据")

    # ── 底部: 因子信息与关键指标 ──────────────────────
    st.markdown("---")
    metrics = d.get("metrics") or {}
    if metrics:
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        mcol1.metric("RankIC", f"{metrics.get('rankic', 'N/A'):.4f}"
                     if isinstance(metrics.get('rankic'), (int, float))
                     else "N/A")
        mcol2.metric("ICIR", f"{metrics.get('icir', 'N/A'):.4f}"
                     if isinstance(metrics.get('icir'), (int, float))
                     else "N/A")
        mcol3.metric("年化收益", f"{metrics.get('annual_return', 0):.2%}"
                     if isinstance(metrics.get('annual_return'), (int, float))
                     else "N/A")
        mcol4.metric("最大回撤", f"{metrics.get('max_drawdown', 0):.2%}"
                     if isinstance(metrics.get('max_drawdown'), (int, float))
                     else "N/A")

    # ── 因子表达式 ──────────────────────────────
    fac = d.get("factor") or {}
    expr = fac.get("expression", "")
    hyp = fac.get("hypothesis", "")
    if expr or hyp:
        st.subheader("因子信息")
        if hyp:
            st.caption(f"假设: {hyp}")
        if expr:
            st.code(expr, language="python")
        rationale = fac.get("economic_rationale", "")
        if rationale:
            st.caption(f"原理: {rationale[:200]}{'...' if len(rationale) > 200 else ''}")


live_panel()


# ── 底部: 最近任务流水 ─────────────────────────────────────
st.markdown("---")
st.subheader("最近任务流水")
flow = pd.DataFrame([{
    "runId": r.get("runId", "")[-8:],
    "名称": (r.get("factor") or {}).get("name", ""),
    "kind": r.get("kind", ""),
    "状态": r.get("status", ""),
    "RankIC": (r.get("metrics") or {}).get("rankic"),
    "ICIR": (r.get("metrics") or {}).get("icir"),
    "开始": r.get("startedAt", ""),
} for r in rows[:15]])
st.dataframe(flow, width="stretch", hide_index=True)