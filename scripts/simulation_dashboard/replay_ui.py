"""Read-only display of the distinct November 5 retrospective holding replay."""
import json

import pandas as pd
import streamlit as st


def nov5_replay(project):
    root = project / 'certalpha_runs/simulation_dashboard/nov5_replay'
    summary_path = root / 'nov5_holdings_summary.json'
    accounts_path = root / 'nov5_holdings_accounts.json'
    if not summary_path.exists() or not accounts_path.exists():
        return
    summary = json.loads(summary_path.read_text('utf-8'))
    accounts = json.loads(accounts_path.read_text('utf-8'))
    if summary['status'] != 'RETROSPECTIVE_NOV5_HOLDINGS_MARK_COMPLETED' or len(accounts) != summary['factor_count']:
        st.error('11月5日回放数据未通过完整性检查。')
        return
    with st.expander('11月5日样本外持仓回放（事后计算）'):
        st.caption('基于11月4日已验收的模拟持仓，按11月5日行情收盘价和发行人分红公告计算。信号日期为11月3日；此结果不计入正式前向账本。')
        columns = st.columns(4)
        columns[0].metric('冻结因子账户', str(summary['factor_count']))
        columns[1].metric('11月5日收益中位数', f"{summary['nov5_daily_return_median']:.2%}")
        columns[2].metric('11月5日正收益账户', str(summary['nov5_daily_positive']))
        columns[3].metric('两日累计收益中位数', f"{summary['cumulative_return_median']:.2%}")
        frame = pd.DataFrame(accounts)
        frame = frame.rename(columns={'account':'因子账户','nov4_equity_cny':'11月4日净权益（元）',
            'nov5_equity_cny':'11月5日净权益（元）','nov5_cash_dividend_cny':'11月5日分红（元）',
            'nov5_daily_return':'11月5日收益（%）','cumulative_net_return':'两日累计收益（%）',
            'holdings':'持股只数'})
        for field in ('11月5日收益（%）','两日累计收益（%）'):
            frame[field] *= 100
        st.dataframe(frame[['因子账户','持股只数','11月4日净权益（元）','11月5日净权益（元）',
                            '11月5日分红（元）','11月5日收益（%）','两日累计收益（%）']],
                     hide_index=True, width='stretch', column_config={
                         '11月5日收益（%）':st.column_config.NumberColumn(format='%.2f%%'),
                         '两日累计收益（%）':st.column_config.NumberColumn(format='%.2f%%')})
        account = st.selectbox('查看因子累计收益', frame['因子账户'].tolist(), key='nov5_replay_account')
        selected = frame.loc[frame['因子账户'].eq(account)].iloc[0]
        initial = 10_000_000
        curve = pd.DataFrame({'累计净收益（%）': [
            0.0,
            (selected['11月4日净权益（元）'] / initial - 1) * 100,
            (selected['11月5日净权益（元）'] / initial - 1) * 100,
        ]}, index=pd.to_datetime(['2026-11-03', '2026-11-04', '2026-11-05']))
        st.line_chart(curve)
        st.caption('11月3日为初始本金与信号日，收益从11月4日首次模拟成交结算起累计；11月5日接续同一账户的持仓和现金。')
        st.caption('本次为五交易日调仓周期内的持仓估值，11月5日没有新调仓；已计入当天符合条件的现金分红。')
