"""Streamlit / Plotly desktop view of accepted simulation records."""
import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_account, load_orders, load_snapshot, read_json, snapshot_token
from management import change_accounts, dataset_key, holding_percentages, removed_accounts
from forward_ui import daily_forward
from disclosures_ui import decision_reports

st.set_page_config(page_title="模拟交易与历史回放 · CertAlpha", layout="wide", initial_sidebar_state="collapsed")
CATALOG = ROOT / "certalpha_runs/simulation_dashboard/catalog.json"
DARK = st.query_params.get("appearance", "light") == "dark"
INK, MUTED, GRID = ("#e6e8ef", "#a3adc0", "#303748") if DARK else ("#20352c", "#617267", "#e3e8e2")
SURFACE = "#12151d" if DARK else "#ffffff"
ACCENT = "#b5a9fa" if DARK else "#216653"
UP, DOWN = ("#ef9497", "#80cab4") if DARK else ("#aa4145", "#267c67")
st.html(f"""<style>
.stApp {{background:{SURFACE}; color:{INK}; font-family:'Microsoft YaHei','Noto Sans SC',sans-serif;}}
.stMainBlockContainer {{max-width:1440px; padding:1.4rem 1.65rem 2rem;}}
header[data-testid="stHeader"] {{background:transparent;}}
h1 {{font-size:1.65rem!important; letter-spacing:-.02em; padding-bottom:.25rem!important;}}
h2 {{font-size:1.16rem!important; padding-top:.45rem!important;}}
h3 {{font-size:1rem!important;}}
[data-testid="stMetricValue"] {{font-size:1.55rem; font-variant-numeric:tabular-nums;}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{color:{INK};}}
[data-testid="stMetricLabel"] p {{color:{MUTED}; font-size:.85rem;}}
[data-testid="stCaptionContainer"] {{color:{MUTED};}}
.stTabs [role="tablist"] {{gap:1.6rem; border-bottom:1px solid {GRID};}}
.stTabs [role="tab"] {{height:3rem; font-size:.95rem;}}
.stTabs [role="tabpanel"] {{padding-top:1rem;}}
.snapshot-note {{display:flex;gap:12px;align-items:center; margin:0 0 1rem; color:{MUTED}; font-size:13px;}}
.snapshot-state {{padding:4px 9px; border:1px solid {GRID}; border-radius:5px; color:{ACCENT};}}
:focus-visible {{outline:2px solid {ACCENT}!important; outline-offset:3px;}}
::selection {{background:#b8d8c8; color:#20352c;}}
</style>""")


@st.cache_data(show_spinner=False)
def snapshot(entry, token):
    return load_snapshot(entry)


@st.cache_data(show_spinner=False)
def account_record(entry, account, expected_hash, token):
    return load_account(entry, account, expected_hash)


@st.cache_data(show_spinner=False)
def orders_record(entry, token):
    return load_orders(entry)


def chart(figure, key, description):
    figure.update_layout(template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Microsoft YaHei, sans-serif", size=12, color=INK),
        margin=dict(l=12, r=20, t=16, b=34), height=290,
        legend=dict(orientation="h", y=1.14, x=0), hoverlabel=dict(bgcolor=SURFACE, font_color=INK))
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None, key=key,
        config=dict(displaylogo=False, scrollZoom=False, modeBarButtonsToRemove=["lasso2d", "select2d"]), alt=description)


def percent(value):
    return f"{value:+.2%}"


def table(frame, columns, labels, key, height=300, formats=None):
    selected = frame.reindex(columns=columns).rename(columns=labels)
    st.dataframe(selected, hide_index=True, width="stretch", height=height, key=key, column_config=formats)


def download(frame, name, label):
    exported = frame.copy()
    if "instrument" in exported:
        exported["instrument"] = "'" + exported["instrument"].astype(str).str.removeprefix("'")
    st.download_button(label, exported.to_csv(index=False).encode("utf-8-sig"), file_name=name, mime="text/csv")


decision_reports(ROOT)
with st.expander('前向账户与长期表现（查看已有账本）'):
    daily_forward(ROOT, allow_collection=False)

try:
    catalog = read_json(CATALOG)["datasets"]
    entry = st.selectbox("回放记录", catalog,
                         format_func=lambda value: "全市场回放 · 连续收益" if value['id'] == 'full-market-20261103' else value['label'],
                         key="dataset")
    token = snapshot_token(entry)
    with st.spinner("正在核对回放记录…"):
        data = snapshot(entry, token)
        all_orders = orders_record(entry, token)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"回放暂时无法展示。{exc}")
    if st.button("重新读取"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

metrics = data["metrics"]
management_path = CATALOG.parent / 'account_management.sqlite3'
all_ids = metrics['account'].tolist()
removed = removed_accounts(management_path, entry) & set(all_ids)
with st.expander(f'管理模拟交易因子 · 已删除 {len(removed)} 个'):
    st.caption('删除后从当前回放的账户、图表和订单视图移除，设置会保存，可在这里恢复。历史账本继续留存。')
    selected = st.multiselect('选择要删除的因子账户', [a for a in all_ids if a not in removed], key='remove_' + dataset_key(entry))
    confirmed = st.checkbox('确认删除所选因子账户', key='confirm_' + dataset_key(entry))
    if st.button('删除所选因子', disabled=not selected or not confirmed):
        change_accounts(management_path, entry, selected, available=all_ids)
        st.rerun()
    if removed:
        restored = st.multiselect('选择要恢复的因子账户', sorted(removed), key='restore_' + dataset_key(entry))
        if st.button('恢复所选因子', disabled=not restored):
            change_accounts(management_path, entry, restored, available=all_ids, restore=True)
            st.rerun()
metrics = metrics[~metrics['account'].isin(removed)].copy()
data['prior_metrics'] = data['prior_metrics'][~data['prior_metrics']['account'].isin(removed)].copy()
if not all_orders.empty:
    all_orders = all_orders[~all_orders['account'].isin(removed)].copy()
if metrics.empty:
    st.info('当前回放的因子账户已全部删除。展开上方管理面板可以恢复。')
    st.stop()
execution = data["execution"]
st.title("账户概览")
st.html(f'<div class="snapshot-note"><span class="snapshot-state">历史模拟回放</span><span>{html.escape(data["signal_day"])} 收盘信号 → {html.escape(data["execution_day"])} 模拟成交 → {html.escape(data["overview_day"])} 收盘估值</span></div>')
cols = st.columns(4)
cols[0].metric("纳入股票", f'{data["stock_count"]:,} 只', help=f'当日沪深名单 {data["market_count"]:,} 只；按此回放实际通过校验的范围展示。')
cols[1].metric("独立因子账户", f"{len(metrics):,} 个", help=f'每账户独立投入 {execution["capital_cny"]/10000:,.0f} 万元。')
cols[2].metric("已验收模拟成交", f'{int(metrics["fills"].sum()):,} 笔')
cols[3].metric("已观察估值日", f'{len(data["equity_history"])} 日')
if data['overview_day'] != data['execution_day']:
    st.caption(f'账户净收益、权益与分布截至 {data["overview_day"]}；订单和成交仍是 {data["execution_day"]} 的已验收模拟记录。正式前向账本单独展示。')
st.caption(f'每账户初始 {execution["capital_cny"]/10000:,.0f} 万元 · 持股 {execution["top_n"]} 只 · 每 {execution["rebalance_days"]} 个交易日调仓 · 参与率 {execution["participation_rate"]:.0%}')
st.caption('以上为当前已有因子的现行回放规则。新挖掘因子须保存独立选股与调仓策略，后续执行读取因子自身策略。')

overview, detail, ledger, evidence = st.tabs(["收益与账户", "单因子详情", "订单与成交", "输入与证据"])

with overview:
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("账户净收益分布")
        st.caption(f'中位数 {percent(metrics["net_return"].median())} · 盈利 {int(metrics["net_return"].gt(0).sum())} 个 · 亏损 {int(metrics["net_return"].lt(0).sum())} 个')
        fig = go.Figure()
        for label, mask, color in [("盈利账户", metrics["net_return"].ge(0), UP), ("亏损账户", metrics["net_return"].lt(0), DOWN)]:
            fig.add_trace(go.Histogram(x=metrics.loc[mask,"net_return_pct"], name=label, marker_color=color,
                xbins=dict(size=.5), hovertemplate="净收益区间 %{x:.2f}%<br>账户数 %{y}<extra>%{fullData.name}</extra>"))
        fig.update_layout(barmode="stack", bargap=.12)
        fig.update_xaxes(title="净收益（%）", ticksuffix="%")
        fig.update_yaxes(title="账户数", dtick=20)
        chart(fig, "return_distribution", "全部因子账户截至最新估值日的累计净收益分布，横轴为百分比，纵轴为账户数。")
    with right:
        st.subheader("订单执行情况")
        st.caption(f'共 {len(all_orders):,} 笔订单 · 部分成交与挂单均保留')
        counts = all_orders.groupby(["status_label","reason_label"], sort=False).size().reset_index(name="count")
        counts["label"] = counts["status_label"] + counts["reason_label"].map(lambda value: "" if value == "正常成交" else " · " + value)
        colors = {"完全成交":ACCENT,"部分成交":"#b8893f","挂单等待":"#849393"}
        fig = go.Figure(go.Bar(x=counts["count"], y=counts["label"], orientation="h",
            marker_color=[colors.get(value,MUTED) for value in counts["status_label"]],
            text=[f"{value:,} 笔" for value in counts["count"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,} 笔<extra></extra>"))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="订单数", range=[0,max(counts["count"])*1.25])
        fig.update_yaxes(autorange="reversed")
        chart(fig, "order_status_chart", "全部订单的完成、部分成交和挂单情况，含实际数量。")
    st.divider()
    st.subheader("账户累计收益走势")
    active_ids = set(metrics['account'])
    days = [data['signal_day'], *data['equity_history']]
    medians = [0.0] + [pd.Series([equity[account] / execution['capital_cny'] - 1
                                   for account in active_ids]).median() * 100
                       for equity in data['equity_history'].values()]
    trend = go.Figure(go.Scatter(x=days, y=medians, mode="lines+markers",
                                 line=dict(color=ACCENT, width=2), marker=dict(size=7),
                                 hovertemplate="%{x}<br>账户累计净收益中位数 %{y:.2f}%<extra></extra>"))
    trend.update_yaxes(title="累计净收益中位数（%）", ticksuffix="%")
    chart(trend, "cumulative_account_returns", "当前保留因子账户从初始资金起的逐日累计净收益中位数。")
    st.divider()
    st.subheader("查找因子账户")
    filters = st.columns([1.1,1.1,2.2])
    selected_family = filters[0].selectbox("因子来源", ["全部来源", "Alpha158", "Alpha360", "挖掘因子"], key="family")
    outcome = filters[1].selectbox("收益状态", ["全部账户", "盈利账户", "亏损账户"], key="outcome")
    query = filters[2].text_input("搜索因子", placeholder="输入编号或关键词，例如 beta、close、mined", key="account_query")
    shown = metrics.copy()
    if selected_family != "全部来源":
        shown = shown[shown["family"].eq(selected_family)]
    if outcome != "全部账户":
        shown = shown[shown["net_return"].gt(0) if outcome == "盈利账户" else shown["net_return"].lt(0)]
    if query.strip():
        shown = shown[shown["account"].str.contains(query.strip(), case=False, regex=False)]
    st.caption(f"找到 {len(shown):,} / {len(metrics):,} 个账户；点击表头可排序。")
    if shown.empty:
        st.info("没有匹配的账户。可清空关键词或改选全部来源、全部账户。")
    else:
        table(shown,["account","family","net_return_pct","equity_cny","fills","transaction_cost_cny"],
            dict(account="因子账户",family="来源",net_return_pct="净收益（%）",equity_cny="账户权益（元）",fills="成交笔数",transaction_cost_cny="交易成本（元）"),"account_table",320,
            formats={"净收益（%）":st.column_config.NumberColumn(format="%+.2f%%"),
                "账户权益（元）":st.column_config.NumberColumn(format="%.2f"),
                "交易成本（元）":st.column_config.NumberColumn(format="%.2f")})
        download(shown,"factor_accounts.csv","下载当前筛选账户")

with detail:
    ids = metrics["account"].tolist()
    default = ids.index("qlib_alpha158_kmid") if "qlib_alpha158_kmid" in ids else 0
    chosen = st.selectbox("选择因子账户", ids, index=default, key="selected_account")
    try:
        body = account_record(entry,chosen,data["journal_hashes"][chosen],token)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"账户账本暂时无法读取。{exc}")
        st.stop()
    journal = body["journal"]
    row = metrics.set_index("account").loc[chosen]
    stats = st.columns(4)
    stats[0].metric("收盘权益", f'{row["equity_cny"]/10000:,.2f} 万元')
    stats[1].metric("累计净收益", percent(row["net_return"]))
    stats[2].metric("实际成交", f'{int(row["fills"])} 笔')
    stats[3].metric("交易成本", f'{row["transaction_cost_cny"]:,.2f} 元')
    a,b = st.columns([1.3,1],gap="large")
    with a:
        st.subheader("账户权益")
        daily=journal["daily"]
        dates=[journal["initial_date"]]+[r["date"] for r in daily]
        values=[journal["initial_cash_cents"]/1000000]+[r["equity_cents"]/1000000 for r in daily]
        for day, equities in data['equity_history'].items():
            if day > data['execution_day']:
                dates.append(day)
                values.append(equities[chosen]/10000)
        figure=go.Figure(go.Scatter(x=dates,
            y=values,
            mode="lines+markers", line=dict(color=ACCENT,width=2), marker=dict(size=7),
            hovertemplate="%{x}<br>账户权益 %{y:,.2f} 万元<extra></extra>"))
        figure.update_yaxes(title="账户权益（万元）")
        chart(figure,"account_equity","选中因子的初始资金与已观察收盘权益，金额单位为万元。")
        st.caption(f'历史回放权益截至 {data["overview_day"]}；正式前向账本另行显示。')
    with b:
        st.subheader(f'持仓市值前十（{data["execution_day"]}）')
        positions=pd.DataFrame(journal["positions"])
        latest=positions[positions["date"].eq(data["execution_day"])].copy() if not positions.empty else positions
        if latest.empty:
            st.info("当前空仓，可到订单与成交查看具体原因。")
        else:
            latest = holding_percentages(latest, journal['daily'][-1]['equity_cents'])
            top=latest.nlargest(10,"market_value_cents").sort_values("market_value_cents")
            figure=go.Figure(go.Bar(x=top["market_value_cents"]/1000000,y=top["instrument"].astype(str),orientation="h",marker_color=ACCENT,
                text=[f'{v:.2f}%' for v in top['equity_pct']], textposition='outside', cliponaxis=False,
                customdata=top[['equity_pct','stock_pct']].to_numpy(),
                hovertemplate="%{y}<br>市值 %{x:,.2f} 万元<br>占账户总权益 %{customdata[0]:.2f}%<br>占股票持仓 %{customdata[1]:.2f}%<extra></extra>"))
            figure.update_xaxes(title="持仓市值（万元）", range=[0, max(float(top['market_value_cents'].max()) / 1000000 * 1.25, .01)])
            figure.update_yaxes(type="category")
            chart(figure,"holdings","选中账户市值最大的十只股票，单位为万元。")
            st.caption('柱末百分比为该股票市值 ÷ 账户总权益（含现金），前十只股票占比不一定合计 100%。')
    if not latest.empty:
        latest["market_value_cny"]=latest["market_value_cents"]/100
        table(latest,["instrument","quantity","market_value_cny","equity_pct","stock_pct"],dict(instrument="证券代码",quantity="持仓股数",market_value_cny="市值（元）",equity_pct="占账户总权益（%）",stock_pct="占股票持仓（%）"),"holdings_table",250,
              formats={"市值（元）":st.column_config.NumberColumn(format="%.2f"),
                       "占账户总权益（%）":st.column_config.NumberColumn(format="%.2f%%"),
                       "占股票持仓（%）":st.column_config.NumberColumn(format="%.2f%%")})
    with st.expander("查看冻结公式与执行规则"):
        factor=next(f for f in data["contract"]["factors"] if f["id"]==chosen)
        st.code(factor["expression"],language="python")
        st.caption(f'原公式高分买入 · {data["contract"]["protocol_ref"]} · 参与率 {execution["participation_rate"]:.0%}')

with ledger:
    st.subheader("订单与成交")
    controls=st.columns([1.3,1.2,1.5])
    owner=controls[0].selectbox("账户范围",["全部账户"]+metrics["account"].tolist(),key="order_account")
    state=controls[1].selectbox("订单状态",["全部状态"]+all_orders["status_label"].drop_duplicates().tolist(),key="order_status")
    code=controls[2].text_input("证券代码",placeholder="例如 000410",key="order_code")
    orders=all_orders.copy()
    if owner!="全部账户":orders=orders[orders["account"].eq(owner)]
    if state!="全部状态":orders=orders[orders["status_label"].eq(state)]
    if code.strip():orders=orders[orders["instrument"].astype(str).str.contains(code.strip(),regex=False)]
    st.caption(f"当前 {len(orders):,} 笔订单；成交数量为 0 的挂单保留显示。")
    if orders.empty:
        st.info("没有匹配的订单。可清空证券代码或更换账户与状态。")
    else:
        orders["reference_price"]=orders["ref_price_cents"]/100
        table(orders,["account","instrument","exec_date","intent_qty","fill_qty","reference_price","status_label","reason_label"],
            dict(account="因子账户",instrument="证券代码",exec_date="执行日期",intent_qty="委托股数",fill_qty="成交股数",reference_price="参考价（元）",status_label="订单状态",reason_label="处置原因"),"orders_table",420)
        download(orders,"simulation_orders.csv","下载当前筛选订单")
    st.subheader("所选因子的成交明细")
    st.caption(f"关联单因子详情中选择的账户 · {chosen}")
    trades=pd.DataFrame(journal["trades"])
    if trades.empty:
        st.info("此账户当日尚无成交。")
    else:
        trades["price"]=trades["fill_price_cents"]/100
        trades["notional"]=trades["notional_cents"]/100
        trades["commission"]=trades["commission_cents"]/100
        trades["side"]=trades["side"].map({"BUY":"买入","SELL":"卖出"}).fillna(trades["side"])
        table(trades,["instrument","exec_date","side","fill_qty","price","notional","commission"],
            dict(instrument="证券代码",exec_date="成交日期",side="方向",fill_qty="成交股数",price="模拟成交价（元）",notional="成交金额（元）",commission="佣金（元）"),"trades_table",260)
        download(trades,"account_trades.csv","下载所选账户成交")

with evidence:
    st.subheader("本次回放的输入与范围")
    st.write(f'股票池按 {data["signal_day"]} 与 {data["execution_day"]} 当日名单核对，实际纳入 {data["stock_count"]:,} 只股票。各因子独立计算与建仓。')
    st.write("日线开盘参考价配合冻结成本模型模拟撮合，涨停、新股规则和参与率限制保留在订单记录中。")
    st.write("本次已观察 1 个执行日。正式 ΔU 尚未形成，因子有效性评价需要继续积累交易日。")
    if entry["kind"]=="json":
        root=Path(entry["root"])
        st.success("两天全市场输入、455 个账户账本及 13,501 笔成交参考价均已有验收记录。")
        st.caption("鸿特科技配股用于历史复权；光弘科技保留公告到账日与除息日，按账户起跑时的持仓资格处理。参考价差异按获批的 3% 容差逐项留痕。")
        with st.expander("版本、公司行动与验收材料"):
            st.json(dict(合同指纹=data["contract"]["sha256"],股票池=data["stock_count"],账户数=len(metrics),信号日=data["signal_day"],执行日=data["execution_day"]))
            for name,label in [("delivery.json","下载完整验收索引"),("ledger_acceptance.json","下载账本验收"),("special_company_actions.json","下载特殊公司行动说明")]:
                st.download_button(label,(root/name).read_bytes(),file_name=name,mime="application/json",key="proof_"+name)
    else:
        st.info("这是早期 59 只股票的工程回放，页面按该记录的实际范围展示。")
