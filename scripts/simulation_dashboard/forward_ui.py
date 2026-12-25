import streamlit as st

from forward import account_curve, performances, start, status
from review import forward_review
from review_ui import render_review


@st.fragment(run_every='15s')
def daily_forward(root, allow_collection=True):
    st.header('今日全市场前向')
    active = root / 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json'
    try:
        snapshot = status(active)
    except (OSError, ValueError, KeyError) as exc:
        st.error('前向合同或运行程序校验失败：' + str(exc))
        return
    latest = snapshot['latest']
    ledger = snapshot['ledger']
    pending = snapshot.get('pending')
    if pending and pending.get('error'):
        st.warning('候选样本回执暂不可校验。' + pending['error'])
    elif pending:
        message = f"{pending['day']} 候选样本待正式封存"
        if pending['expected'] is not None:
            message += f" · 已通过装配 {pending['qualified']}/{pending['expected']} 只 · 待补 {pending['remaining_jobs']} 项"
        st.info(message + (' · 自动任务运行中' if pending['running'] else ''))
    st.caption(f"数据日 {snapshot['day']} · 15 秒刷新 · 使用冻结前向账户，收盘信号用于下一交易日模拟成交")
    policy=snapshot.get('history_policy',{})
    if policy:
        st.caption(f"历史窗口 {snapshot['history_window']} 个交易日 · 超出窗口的数据保留缺失 · 历史回测暂不补填 · 已跳过 {len(policy.get('skipped_factors',[]))} 个窗口不足的因子")
    st.caption(f"原计划首个信号日 {snapshot['original_planned_first_signal_date']} · 当前版本可封存日 {snapshot['first_signal_date']} · 实际首个信号日 {snapshot['actual_first_signal_date'] or '尚未产生'}")
    if snapshot.get('seal_deadline'):
        st.caption('本次封存截止：'+snapshot['seal_deadline']+'（北京时间，下一交易日集合竞价开始前）')
    if snapshot.get('unsealed_planned_signal_dates'):
        st.warning('原计划信号未封存日期：'+'、'.join(snapshot['unsealed_planned_signal_dates']))
    cols = st.columns(4)
    cols[0].metric('冻结因子账户', ledger['accounts'])
    cols[1].metric('已准入输入日', ledger['inputs'])
    cols[2].metric('有效封存信号', ledger['sealed_signals'])
    cols[3].metric('账户结算记录', ledger['settlements'])
    st.caption(f"计算尝试 {ledger['signals']} 条 · 有效封存 {ledger['sealed_signals']} 条 · 失败 {ledger['failed_signals']} 条 · 状态未知 {ledger['unknown_signals']} 条")
    with st.expander('前向账户决策复盘'):
        try:
            render_review(forward_review(snapshot), root, 'forward_review')
        except (OSError, ValueError, KeyError) as exc:
            st.warning('复盘来源正在更新或暂不可核对，请刷新后重试。' + str(exc))
    if ledger['sealed_signals'] == 0:
        st.warning('尚无此前已封存信号。本版本从 '+snapshot['first_signal_date']+' 开始接受当日信号，通过准入后最早于 '
                   + (snapshot.get('first_execution_date') or snapshot['next_session'] or '下一已核实交易日') + ' 模拟成交并开始累计收益。')
    if snapshot['running']:
        st.info('今日程序正在运行。采集、校验与结算进度将自动刷新。')
    elif latest and latest['day'] == snapshot['day']:
        st.write('最近执行状态：' + latest['status'])
        if latest.get('reason'):
            st.warning('未完成原因：' + latest['reason'])
    else:
        st.info('今日尚未完成。当前交易日门禁：' + snapshot['session_state'])
    if allow_collection and st.button('获取今日全市场样本并执行前向', disabled=snapshot['running'] or bool((pending or {}).get('running')) or snapshot['session_state'] != 'READY'):
        st.info('执行请求：' + start(root, active))
        st.rerun()
    if snapshot['progress']:
        names = {'roster': '交易所名单', 'snapshot': '全市场快照', 'dated': '逐股日线',
                 'seed': '历史数据检查', 'mcp_required': '复权与公司行动', 'mixed_before': '合并校验',
                 'csmar_actions': 'CSMAR 公司行动', 'primary_gaps': '补取缺口', 'mixed_after': '补取后校验', 'admission': '信号与结算准入',
                 'financial': '财务样本'}
        st.caption('本次已进入的阶段：' + ' → '.join(names.get(p['stage'], p['stage']) for p in snapshot['progress']))
    if snapshot['sources']:
        st.dataframe(snapshot['sources'], hide_index=True, width='stretch')
    st.subheader('因子长期表现')
    frame = performances(snapshot['campaign'])
    if frame.empty:
        st.info('尚无合格前向结算，累计收益待形成。历史回放收益单独展示在下方。')
        if ledger.get('latest_audit') and ledger['latest_audit'].get('reason'):
            st.caption('账本最近阻断原因：' + ledger['latest_audit']['reason'])
    else:
        st.dataframe(frame, hide_index=True, width='stretch', column_config={
            '累计净收益（%）': st.column_config.NumberColumn(format='%.2f%%'),
            '最大回撤（%）': st.column_config.NumberColumn(format='%.2f%%')})
        account = st.selectbox('追踪因子的累计收益', frame['因子账户'].tolist())
        st.line_chart(account_curve(snapshot['campaign'], account))
        st.download_button('下载因子长期表现', frame.to_csv(index=False).encode('utf-8-sig'),
                           file_name='forward_performance_' + snapshot['day'] + '.csv')
    with st.expander('前向合同、执行记录与数据范围'):
        st.json({'day': snapshot['day'], 'contract_sha256': snapshot['contract_sha256'],
                 'ledger': ledger, 'latest_attempt': latest})
    st.divider()
