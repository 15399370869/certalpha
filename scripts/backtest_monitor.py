# -*- coding: utf-8 -*-
"""CertAlpha 回测实时监控 — Streamlit + Plotly。

轮询研究工作台 (http://127.0.0.1:8600) 的 /api/workspace/runs/{id} 端点,
把回测进程中的增量序列 (live.partial: nav/bench/drawdown/ic) 实时画成图表,
让用户清晰看到回测进行到哪一步、净值如何演化。

启动:
    ./.venv/Scripts/python.exe -m streamlit run scripts/backtest_monitor.py --server.port 8601
"""
from __future__ import annotations

import json
import time
import urllib.request

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HOST = "http://127.0.0.1:8600"
REFRESH_MS = 2000  # 图表自动刷新间隔

st.set_page_config(page_title="CertAlpha 回测实时监控", page_icon="📈",
                   layout="wide")


def api(path: str) -> dict:
    # 绕过系统代理: 工作台监听 127.0.0.1, 走 HTTP_PROXY 会被拒
    proxy_handler = urllib.request.ProxyHandler({})
    opener = urllib.request.build_opener(proxy_handler)
    try:
        with opener.open(f"{HOST}{path}", timeout=8) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def fmt_series(pts: list[dict]) -> pd.DataFrame:
    if not pts:
        return pd.DataFrame(columns=["d", "v"])
    df = pd.DataFrame(pts)
    df["d"] = pd.to_datetime(df["d"])
    return df.sort_values("d")


def cumulative_return(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a net-value series to cumulative return from its first point."""
    if df.empty:
        return df.assign(v=pd.Series(dtype=float))
    base = float(df["v"].iloc[0])
    if not base or not pd.notna(base):
        return df.iloc[0:0].copy()
    out = df.copy()
    out["v"] = out["v"].astype(float) / base - 1.0
    return out


def return_figure(nav: pd.DataFrame, bench: pd.DataFrame, *, height: int = 430):
    """A clean, shared cumulative-return chart for live and replay views."""
    nav = cumulative_return(nav)
    bench = cumulative_return(bench)
    fig = go.Figure()
    if not nav.empty:
        fig.add_trace(go.Scatter(
            x=nav["d"], y=nav["v"], name="策略累计收益",
            mode="lines", line=dict(color="#2563eb", width=3, shape="linear"),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
            hovertemplate="%{x|%Y-%m-%d}<br>策略累计收益 %{y:.2%}<extra></extra>",
        ))
    if len(bench) > 1:
        fig.add_trace(go.Scatter(
            x=bench["d"], y=bench["v"], name="等权基准",
            mode="lines", line=dict(color="#f97316", width=2, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>基准累计收益 %{y:.2%}<extra></extra>",
        ))
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="white",
        plot_bgcolor="white", margin=dict(l=16, r=20, t=26, b=12),
        hovermode="x unified", showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%Y-%m",
                   linecolor="#e2e8f0", tickfont=dict(color="#64748b")),
        yaxis=dict(title="累计收益率", tickformat=".0%", zeroline=False,
                   gridcolor="#edf2f7", tickfont=dict(color="#64748b")),
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", color="#1e293b"),
    )
    return fig


# ── 侧边栏: 任务选择 ─────────────────────────────────────────────
st.sidebar.title("📈 CertAlpha 监控")

hist = api("/api/workspace/history")
st.sidebar.caption(f"debug: history_rows={len(hist.get('rows', [])) if isinstance(hist, dict) else 'ERR'}")
rows = hist.get("rows", []) if isinstance(hist, dict) else []

# 运行中任务置顶
running = [r for r in rows if r.get("status") == "running"]
finished = [r for r in rows if r.get("status") != "running"]

# 优先选有完整序列/仍可访问的任务 (排除工作台已清理的失效 runId)
candidates = []
for r in rows:
    fac = r.get("factor") or {}
    icon = {"success": "✅", "rejected": "❌", "failed": "💥",
            "duplicate": "🔁"}.get(r.get("status", ""), "⚪")
    candidates.append({"icon": icon, "label": None,
                       "display": f"{icon} {r.get('status','?')} | "
                                  f"{fac.get('name', r.get('runId','')[:20])} | "
                                  f"{r.get('runId')}",
                       "runId": r.get("runId"), "status": r.get("status")})

valid_options = []
probe = 0
for c in candidates:
    if probe >= 12:  # 只探测最近12条, 找最新有效任务即可
        break
    probe += 1
    chk = api(f"/api/workspace/runs/{c['runId']}")
    if "_error" not in chk:  # 只收可访问的任务
        valid_options.append(c)
    else:
        st.sidebar.caption(f"⏭ 跳过失效任务 {c['runId'][-6:]} ({chk['_error']})")

options = [c["display"] for c in valid_options]
run_id_to_status = {c["display"]: c["status"] for c in valid_options}

if not options:
    st.info("暂无可用回测任务。先在研究工作台提交一个预筛/确认运行。")
    st.stop()

# 默认: 优先运行中任务, 否则最新有效任务 (candidates 最新在前, index 0)
default_idx = 0 if running else 0
pick = st.sidebar.selectbox("选择回测任务", options, index=default_idx)
run_id = pick.split("| ")[-1].strip()

st.sidebar.markdown("---")
st.sidebar.caption(f"轮询间隔 {REFRESH_MS}ms · 数据源 {HOST}")
if st.sidebar.button("🔄 立即刷新"):
    st.cache_data.clear()

# ── 主区: 任务概览 ───────────────────────────────────────────────
st.title("CertAlpha 回测实时监控")


@st.fragment(run_every=REFRESH_MS / 1000.0)
def live_panel():
    d = api(f"/api/workspace/runs/{run_id}")
    if "_error" in d:
        st.error(f"工作台不可达: {d['_error']}")
        return
    status = d.get("status", "?")
    live = d.get("live") or {}
    fac = d.get("factor") or {}
    result = d.get("result") or {}
    metrics = result.get("metrics") or {}
    partial = live.get("partial") or {}

    # 状态条
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        st.markdown(f"**表达式**: `{(fac.get('expression') or '')[:90]}`")
    with c2:
        icon = {"running": "🟢", "success": "✅", "rejected": "❌",
                "failed": "💥"}.get(status, "⚪")
        st.metric("状态", f"{icon} {status}")
    with c3:
        st.metric("进度", f"{live.get('pct', 0)}%")
    with c4:
        st.metric("试验数", result.get("n_trials", "—"))

    # 进度条 + 当前阶段
    pct = live.get("pct", 0) or 0
    st.progress(min(pct, 100) / 100,
                text=f"当前阶段: {live.get('stage', '等待启动')} ({pct}%)")

    # 完成后指标卡
    if status != "running" and metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("RankIC", metrics.get("rankic", "—"))
        m2.metric("ICIR", metrics.get("icir", "—"))
        m3.metric("换手率", metrics.get("turnover", "—"))
        m4.metric("覆盖度", metrics.get("coverage", "—"))
        m5.metric("前视检测", "✅ 无" if not metrics.get("lookahead") else "🔴 有")
        if result.get("reason"):
            st.caption(f"结论: {result['reason']}")

    # ── 图表区 ────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📈 累计收益 (策略 vs 基准)",
                                      "📉 回撤", "🎯 滚动 RankIC",
                                      "🎬 逐帧回放"])

    with tab1:
        nav = fmt_series(partial.get("nav", []))
        bench = fmt_series(partial.get("bench", []))
        if len(nav) > 1:
            nav_return = cumulative_return(nav)
            bench_return = cumulative_return(bench)
            latest_strategy = nav_return["v"].iloc[-1] if not nav_return.empty else float("nan")
            latest_bench = bench_return["v"].iloc[-1] if not bench_return.empty else float("nan")
            k1, k2, k3 = st.columns(3)
            k1.metric("策略累计收益", f"{latest_strategy:.2%}" if pd.notna(latest_strategy) else "—")
            k2.metric("等权基准累计收益", f"{latest_bench:.2%}" if pd.notna(latest_bench) else "—")
            if pd.notna(latest_strategy) and pd.notna(latest_bench):
                k3.metric("收益差", f"{latest_strategy-latest_bench:+.2%}")
            else:
                k3.metric("收益差", "—")
            st.plotly_chart(return_figure(nav, bench), width="stretch")
            if status == "running":
                st.caption(f"累计收益以当前任务首个净值观测点为 0% · 已计算 {len(nav)} 期，图表随回测推进更新")
        else:
            st.info("净值序列尚未产生 (等待进入组合计算阶段)")

    with tab2:
        dd = fmt_series(partial.get("drawdown", []))
        if len(dd) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dd["d"], y=dd["v"] * 100, name="回撤%",
                                     fill="tozeroy",
                                     line=dict(color="#c44e52", width=1.5)))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                              template="plotly_white")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("回撤序列尚未产生")

    with tab3:
        ic = fmt_series(partial.get("ic", []))
        if len(ic) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ic["d"], y=ic["v"], name="20日滚动 RankIC",
                                     line=dict(color="#55a868", width=2)))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.add_hline(y=0.02, line_dash="dot", line_color="#e4572e",
                          annotation_text="闸门 0.02")
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10),
                              template="plotly_white")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("IC 序列尚未产生")

    with tab4:
        nav_full = fmt_series(partial.get("nav", []))
        if len(nav_full) < 3:
            st.info("序列数据不足, 无法回放 (任务需推进到净值计算阶段)")
        else:
            full_n = len(nav_full)
            if "replay_frame" not in st.session_state:
                st.session_state.replay_frame = 20
            play = st.toggle("▶ 自动播放 (模拟实时增长)", value=False)
            speed = st.radio("速度", ["慢", "中", "快"], index=1,
                             horizontal=True)
            step = {"慢": 6, "中": 15, "快": 40}[speed]
            frame = st.slider("回放进度", 20, full_n,
                              int(st.session_state.replay_frame),
                              key="replay_slider")
            st.session_state.replay_frame = frame
            if play and frame < full_n:
                st.session_state.replay_frame = frame + step
                # 不调用 st.rerun —— 由外层 fragment(run_every=2) 每2s推进一帧,
                # 清晰可见净值曲线逐帧增长
            nav_view = nav_full.iloc[:frame]
            bench_full = fmt_series(partial.get("bench", []))
            bench_view = bench_full.iloc[:len(nav_view)] \
                if len(bench_full) >= len(nav_view) else bench_full
            st.plotly_chart(return_figure(nav_view, bench_view, height=410), width="stretch")
            st.progress(frame / max(full_n, 1),
                        text=f"回放进度 {frame}/{full_n} 期")
            if frame >= full_n and not play:
                st.toast("回放结束, 已展示完整净值曲线", icon="✅")

    # 运行中自动滚动提示
    if status == "running":
        st.toast(f"回测进行中: {live.get('stage','')} {pct}%", icon="⏳")


live_panel()

# ── 底部: 最近任务流水 ───────────────────────────────────────────
st.markdown("---")
st.subheader("最近任务流水")
flow = pd.DataFrame([{
    "runId": r.get("runId", "")[-6:],
    "名称": (r.get("factor") or {}).get("name", ""),
    "kind": r.get("kind", ""),
    "状态": r.get("status", ""),
    "RankIC": (r.get("metrics") or {}).get("rankic"),
    "ICIR": (r.get("metrics") or {}).get("icir"),
    "开始": r.get("startedAt", ""),
} for r in rows[:15]])
st.dataframe(flow, width="stretch", hide_index=True)
