"""Render a saved assistant-message chart inside the local Streamlit service."""

import math
import sqlite3
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def teaching(kind):
    if kind == "garch":
        rho = st.slider("持续性 α + β", 0.10, 0.99, 0.90, 0.01)
        h = np.arange(1, 61)
        y = 1 + 3 * rho ** (h - 1)
        a, b = st.columns(2)
        a.metric("冲击半衰期", f"{math.log(0.5) / math.log(rho):.2f} 期")
        b.metric("第 10 期条件方差", f"{y[9]:.3f}")
        st.caption("长期方差为 1，第 1 期条件方差为 4。横轴为预测期。")
        st.line_chart(
            pd.DataFrame(
                {"条件方差": y, "长期方差": 1}, index=pd.Index(h, name="预测期")
            )
        )
    elif kind == "valuation":
        eps = st.slider("每股收益（元）", 0.5, 10.0, 3.0, 0.1)
        pe = st.slider("市盈率（倍）", 5, 60, 20)
        st.metric("情景隐含价格", f"{eps * pe:.2f} 元")
        st.caption("价格 = 每股收益 × 市盈率。矩阵列为市盈率，行为每股收益。")
        levels = np.array([0.8, 1, 1.2])
        st.dataframe(
            pd.DataFrame(
                np.outer(eps * levels, pe * levels),
                index=np.round(eps * levels, 2),
                columns=[f"{n:g} 倍" for n in pe * levels],
            )
        )
    elif kind == "cost":
        gross = st.slider("假设毛年收益率 (%)", -20.0, 50.0, 15.0, 0.5)
        traded = st.slider("日成交金额 / 组合净值 (%)", 0.0, 200.0, 30.0, 1.0)
        bps = st.slider("每单位成交额成本 (bps)", 0, 100, 10)
        fee = 252 * traded * bps / 10000
        st.metric("估算净年收益率", f"{gross - fee:.2f}%")
        st.bar_chart(
            pd.DataFrame(
                {"百分比": [gross, fee, gross - fee]},
                index=["毛收益", "成本", "净收益"],
            ),
            sort=False,
        )
        st.caption("252 个交易日，按买卖成交总额计费；线性近似，忽略复利与市场冲击。")
    elif kind == "newton":
        x = st.slider("初始值", 0.1, 5.0, 3.0, 0.1)
        ys = [x]
        for _ in range(8):
            x = (x + 2 / x) / 2
            ys.append(x)
        st.caption("求解 x² − 2 = 0；初始值取正值。")
        st.line_chart(pd.DataFrame({"迭代值": ys, "正根": math.sqrt(2)}))
    elif kind in ("irf", "ecm"):
        rho = (
            st.slider(
                "自回归系数" if kind == "irf" else "误差修正系数",
                -0.95,
                0.95,
                0.7,
                0.05,
            )
            if kind == "irf"
            else st.slider("误差修正系数", -1.95, -0.05, -0.35, 0.05)
        )
        st.caption(
            "单位冲击，响应为 ρʰ。"
            if kind == "irf"
            else "初始偏离为 1；每期偏离乘以 1 + 误差修正系数。"
        )
        st.line_chart(
            pd.DataFrame(
                {
                    "响应" if kind == "irf" else "均衡偏离": (
                        rho if kind == "irf" else 1 + rho
                    )
                    ** np.arange(31)
                }
            )
        )
    elif kind == "sampling":
        n = st.slider("每次抽样的样本量", 2, 200, 20)
        vals = np.random.default_rng(2026).normal(size=(2000, n)).mean(axis=1)
        st.caption("从标准正态总体独立抽样 2,000 次，随机种子固定。")
        st.plotly_chart(
            go.Figure(go.Histogram(x=vals, nbinsx=35)).update_layout(
                xaxis_title="样本均值", yaxis_title="次数"
            ),
            key="sample",
        )
    elif kind == "runge":
        n = st.slider("插值节点数", 3, 19, 11, 2)
        grid = np.linspace(-1, 1, 401)
        curves = {"原函数": 1 / (1 + 25 * grid**2)}
        for label, x in (
            ("等距节点", np.linspace(-1, 1, n)),
            ("切比雪夫节点", np.cos((2 * np.arange(n) + 1) * np.pi / (2 * n))),
        ):
            curves[label] = np.polynomial.Polynomial.fit(
                x, 1 / (1 + 25 * x * x), n - 1
            )(grid)
        st.caption("在 [−1,1] 上插值 f(x)=1/(1+25x²)。")
        st.line_chart(pd.DataFrame(curves, index=grid))


def draw(c):
    kind = c["kind"]
    st.subheader(c["title"])
    st.caption(c["source"])
    if kind == "flow":
        fig = go.Figure()
        for i, step in enumerate(c["steps"]):
            fig.add_annotation(
                x=0,
                y=-i,
                text=escape(step),
                showarrow=False,
                bordercolor="#629785",
                borderpad=6,
            )
            if i:
                fig.add_annotation(
                    x=0,
                    y=-i + 0.22,
                    ax=0,
                    ay=-i + 0.72,
                    axref="x",
                    ayref="y",
                    text="",
                    showarrow=True,
                    arrowhead=2,
                )
        fig.update_xaxes(visible=False, range=[-1, 1])
        fig.update_yaxes(visible=False, range=[0.45 - len(c["steps"]), 0.45])
        fig.update_layout(
            height=75 * len(c["steps"]) + 40, margin=dict(t=5, b=5, l=5, r=5)
        )
        st.plotly_chart(fig, config={"displayModeBar": False})
        return
    if kind == "missing":
        return
    if "rows" not in c:
        teaching(kind)
        return
    df = pd.DataFrame(c["rows"], columns=c["columns"])
    if kind == "table":
        st.dataframe(df, hide_index=True)
        return
    x = df.iloc[:, 0]
    if kind == "nav":
        st.line_chart(df.set_index(df.columns[0])[[df.columns[1]]])
        st.area_chart(df.set_index(df.columns[0])[[df.columns[2]]])
    else:
        f = go.Figure()
        if kind == "heatmap":
            f.add_heatmap(z=df.iloc[:, 1:].to_numpy(), x=list(df.columns[1:]), y=x)
        elif kind in ("interval", "event"):
            _, v, low, hi = df.columns
            errors = dict(
                type="data",
                symmetric=False,
                array=df[hi] - df[v],
                arrayminus=df[v] - df[low],
            )
            if kind == "event":
                f.add_scatter(x=x, y=df[v], mode="markers", error_y=errors)
                f.add_hline(y=0, line_dash="dot")
                f.update_layout(xaxis_title=df.columns[0], yaxis_title=v)
            else:
                f.add_scatter(x=df[v], y=x, mode="markers", error_x=errors)
                f.add_vline(x=0, line_dash="dot")
                f.update_layout(xaxis_title=v, yaxis_title=df.columns[0])
        elif kind == "histogram":
            f.add_histogram(x=df.iloc[:, 1])
            f.update_layout(xaxis_title=df.columns[1], yaxis_title="频数")
        else:
            for key in df.columns[1:]:
                if kind == "bar":
                    f.add_bar(x=x, y=df[key], name=key)
                else:
                    f.add_scatter(
                        x=x,
                        y=df[key],
                        mode="markers" if kind == "scatter" else "lines+markers",
                        name=key,
                    )
            f.update_layout(
                xaxis_title=df.columns[0],
                yaxis_title=df.columns[1] if len(df.columns) == 2 else None,
                barmode="group",
            )
        f.update_layout(height=320, margin=dict(t=12, b=40, l=32, r=12))
        st.plotly_chart(f, width="stretch", config={"displaylogo": False})
    with st.expander("核对原始数值"):
        st.dataframe(df, hide_index=True)


def render():
    from pathlib import Path
    from certalpha._paths import RUNS_DIR
    from certalpha.chat_charts import read_saved

    try:
        charts = read_saved(
            Path(RUNS_DIR) / "workspace/chat_sessions.sqlite3",
            st.query_params.get("chat", ""),
            st.query_params.get("message", ""),
        )
    except (sqlite3.Error, OSError, ValueError):
        charts = []
    if not charts:
        st.info("找不到这条回答的图表，或会话已删除。")
        return
    if len(charts) > 1:
        index = st.selectbox(
            "选择要查看的图表",
            range(len(charts)),
            format_func=lambda i: charts[i]["title"],
        )
    else:
        index = 0
    draw(charts[index])
