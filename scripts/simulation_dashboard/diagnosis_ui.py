"""Progressive disclosure for the historical, account-specific attribution."""
import streamlit as st

from replay_diagnosis import PARTS,LIMIT,PATH_LIMIT,EVENT_LIMIT,pct,points


def coverage(v):
    return '—' if v is None else f'{v:.1%}'


def table(rows):
    if rows:
        st.dataframe(rows,width='stretch',hide_index=True,height=min(360,40+36*len(rows)))


def event_table(events):
    if not events:
        st.caption('没有匹配到已收录的公告，不能据此认定没有事件。')
        return
    st.dataframe([{'代码':e['instrument'],'公告日':e['published'],'首次收录（上海）':e['seen'][:16].replace('T',' '),
                   '时间关系':e['tag'],'首个可对齐信号':e['next_signal'] or '—','标题':e['title'],
                   '原文':e['url'],'次日持仓日期':e['day'] or '—',
                   '当日个股损益（元）':None if e['pnl_cents'] is None else e['pnl_cents']/100}
                  for e in events],column_config={'原文':st.column_config.LinkColumn(display_text='查看公告')},
                 hide_index=True,width='stretch')


def trace_stock(diag,context,key,focus,stocks):
    names = {s['instrument']:s['name'] for s in context['stocks']}
    targets = diag['targets']
    codes = sorted(set(names)|{r['instrument'] for r in targets},key=lambda c:(stocks.get(c,0),c))
    if not codes:
        st.caption('没有可追踪的目标或持仓。')
        return
    code = st.selectbox('追踪一只股票',codes,format_func=lambda c:c+' '+names.get(c,''),
                        key=key+'_trace',help='默认显示重点日期中亏损最大的股票，可输入代码或简称。')
    selected = [r for r in targets if r['instrument']==code]
    st.caption('先看它何时被选中。目标期损益包含已有持仓，按本轮起点至下轮调仓前一日统计，不能当成这笔买入的独立利润。')
    table([{'信号日':r['signal'],'排名':r['rank'],'行业':r['sector'] or '未覆盖',
            '流通市值（亿元）':round(r['cap']/1e8,2) if r['cap'] else None,
            '次日开盘相对前收':pct(r['opening_gap']),'首次买入':r['first_buy'] or ('已持有' if r['already_held'] else '未买入'),
            '买入股数':r['buy_qty'],'遇到的限制':'、'.join(r['constraints']) or '—',
            '统计截至':r['end'],'目标期损益（元）':r['pnl_cents']/100} for r in selected])
    st.caption('再核对成交。日级模拟账本无法确定盘中时刻。')
    fills = [t for t in context['fills'] if t['instrument']==code]
    table([{'信号日':t['signal_date'],'成交日':t['exec_date'],'方向':'买入' if t['side']=='BUY' else '卖出',
            '股数':t['fill_qty'],'成交价（元）':t['fill_price_cents']/100,
            '佣金与税（元）':(t['commission_cents']+t['stamp_tax_cents'])/100,
            '已含滑点和冲击（元）':(t['slippage_cents']+t['impact_cents'])/100} for t in fills])
    if not fills:
        st.caption('未找到这只股票的模拟成交。')
    st.caption('最后看持有期间的损益。买入当日若期初未持有，不计算持仓相对同行影响。')
    pnl = []
    for day,style in zip(context['daily'],diag['style']):
        if code not in day['stock_pnl_cents']:
            continue
        item = style['contributions'].get(code)
        pnl.append({'日期':day['date'],'个股盈亏（元）':day['stock_pnl_cents'][code]/100,
                    '期初持仓占比':coverage(item['weight']) if item else '—','个股行情':pct(item['value']) if item else '—',
                    '同行平均':pct(item['peer']) if item else '—','市场平均':pct(style['market']),
                    '基准':pct(day['benchmark'])})
    table(pnl)
    event_table([e for e in diag['events'] if e['instrument']==code])
    st.caption(EVENT_LIMIT)


def render_diagnosis(report,key,facts):
    diag = report['diagnosis']
    context = report['replay_context']
    focus = facts['day_pnl']['as_of']
    stocks = next(d['stock_pnl_cents'] for d in context['daily'] if d['date']==focus)
    total = context['initial_cash_cents']
    for problem in diag['missing']:
        st.warning(problem)
    st.markdown('**1　账户损益如何拆开**')
    labels = ['期初持仓跟随市场等权平均涨跌的部分','所持行业相对市场的表现','持有的股票和同行相比多赚或少赚的部分',
              '佣金、印花税、滑点和冲击成本','日内调仓、权益变动及未匹配部分等']
    rows = []
    for (k,label),help_text in zip(PARTS.items(),labels):
        v = diag['parts'][k]
        rows.append({'来源':label,'金额（元）':v/100,'对初始资金的影响':points(v/total),'怎么算':help_text})
    if any(r['matched'] for r in diag['style']):
        table(rows)
        st.caption(LIMIT)
    else:
        st.caption('没有足够的市场和行业对照，暂不展示分项估算。')
    for part,label in [('gain','最大正贡献'),('loss','最大拖累')]:
        if 'trade_'+part in facts:
            st.text(label+' · '+facts['trade_'+part]['value']+'，贡献 '+points(facts[part+'_1']['value'])+'。')
    st.caption(facts['frictions']['value']+'。滑点和冲击已计入成交价。')
    st.markdown('**2　信号出现时，选中的股票有优势吗**')
    st.text(facts['target_execution']['value']+facts['signal_horizons']['value'])
    from research_ui import render_batches
    render_batches(diag['targets'])
    with st.expander('比较 1、3、5、10 日表现与全部目标'):
        st.caption(PATH_LIMIT)
        table([{'期限':str(h['days'])+' 日','已到期':h['mature'],'有行情':h['valid'],'有同行':h['matched'],
                '目标平均':pct(h['raw']),'相对同行':points(h['excess']),'共同样本数':h['common'],
                '共同样本相对同行':points(h['common_excess'])} for h in diag['horizons']])
        table([{'信号日':r['signal'],'排名':r['rank'],'代码':r['instrument'],'行业':r['sector'] or '未覆盖',
                '次日开盘':r['first'],'首次买入':r['first_buy'] or ('已持有' if r['already_held'] else '未买入'),
                '遇到的限制':'、'.join(r['constraints']) or '—',
                **{str(h)+' 日':pct(r['outcomes'][str(h)]['value']) if str(h) in r['outcomes'] else
                   ('未到期' if sum(d['date']>=r['first'] for d in context['daily'])<h else '缺行情')
                   for h in (1,3,5,10)}} for r in diag['targets']])
    st.markdown('**3　重点日期是市场、行业还是个股拖累**')
    for k in ('index_returns','market_path','day_pnl'):
        if k in facts:
            st.text(facts[k]['value']+'。')
    st.text(facts['weak_day_style']['value'])
    if 'day_sensitivity' in facts:
        st.text(facts['day_sensitivity']['value'])
    with st.expander('核对每日风格暴露和数据覆盖率'):
        st.caption(facts['style_coverage']['value']+' 占比以期初股票总市值为分母。空白表示不具备计算条件。')
        table([{'日期':r['date'],'行情下跌占比':coverage(r['breadth']),'期初最大行业':r['lead'] or '—',
                '行业权重':coverage(r['lead_weight']),'行业覆盖':coverage(r['sector_coverage']),
                '同行匹配':coverage(r['coverage']),'市值覆盖':coverage(r['size_coverage']),
                '小盘权重':coverage(r['small_weight']),'小盘减其他':points(r['small_spread']),
                **{label+'（元）':r['parts'][k]/100 for k,label in PARTS.items()}} for r in diag['style']])
        st.caption('小盘取期初流通市值最低两成。“小盘减其他”是两组当日等权收益之差，不能与损益分项相加。')
    st.markdown('**4　回到具体股票核对交易和公告**')
    st.text(facts['event_timing']['value'])
    with st.expander('从选股信号追踪到成交、盈亏与公告'):
        trace_stock(diag,context,key,focus,stocks)
    with st.expander('查看相关公告原文与首次收录时间'):
        st.caption(EVENT_LIMIT)
        event_table(diag['events'])
        st.caption(f"另有 {diag['excluded_events']} 条时间、链接或范围不符合要求的记录未纳入。")
    st.markdown('**5　经济假设与反证**')
    st.code(facts['factor_rule']['value'],language=None)
    from certalpha.stock_attribution import assess_report
    st.text(assess_report(report)['notes'][-1]['text'])
    if 'buy_close' in facts:
        st.caption(facts['buy_close']['value']+'。已含成交价中的滑点和冲击，未扣佣金。')
