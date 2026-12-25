"""Historical, read-only economics workbench inside the decision review tab."""
from __future__ import annotations

from pathlib import Path
from html import escape
import sqlite3
import subprocess

import streamlit as st

import economic_store as store
import economic_study as study
import economic_iteration as iteration
import economic_controls as controls_api
import economic_views as view
from economic_audit import audit,FLAGS,EXCHANGE,inspect_card
from economic_inputs import build_inputs,digest
from economic_mechanisms import REASONS,TOOL_NAMES,FALSIFIER
from attribution_research import batch_analysis
from review import choose_model, configured_settings


def _frame(data,key):
    if data:
        st.dataframe(data,hide_index=True,width='stretch',key=key)
    else:
        st.caption('这项检查没有符合条件的材料。')


def _overview(bundle,reviewed):
    """All interpolated text is escaped. The decomposition uses a single initial-cash base."""
    parts=bundle['report']['diagnosis']['parts']
    initial=bundle['report']['replay_context']['initial_cash_cents']
    cover=bundle['inputs']['size_coverage']
    finding=bundle['study']['verified_finding']
    summary=bundle['study']['review']
    after=study.FOCUS[reviewed['priority']]
    labels={'market':'市场','sector':'行业','selection':'同行内个股','execution':'交易成本','other':'其他差额'}
    cost=(f"{finding['fills']} 笔成交已核对" if finding else '详见下方账本')
    outcome=sum(parts.values())/initial
    cards=[('本期账户净收益',view.fmt(outcome,'%'),cost),
           ('完整持仓市值资料',f"{cover['complete']} / {cover['days']} 天",
            '规模影响仍待排查' if cover['complete']<cover['days'] else '可核对逐日覆盖明细'),
           ('复核结论',after,view.initial_text(bundle))]
    tiles=''.join(f'<div><span>{escape(a)}</span><strong>{escape(b)}</strong><small>{escape(c)}</small></div>'
                  for a,b,c in cards)
    peak=max([abs(p) for p in parts.values()]+[1])
    lines=''
    for k in labels:
        if k not in parts:
            continue
        amount=parts[k]
        title=escape(f"{labels[k]}对初始资金的损益为 {amount/100:+,.2f} 元")
        lines+=(f'<div class="eco-line" title="{title}"><span>{labels[k]}</span><div class="eco-track">'
                f'<div class="eco-{"loss" if amount<0 else "gain"}" style="width:{100*abs(amount)/peak:.2f}%"></div></div>'
                f'<b>{view.fmt(amount/initial)}</b></div>')
    dark=st.query_params.get('appearance','light')=='dark'
    muted,soft,stroke,loss,gain=(('#c3cecc','#192423','#344644','#76c6ab','#ff9788') if dark else
                                ('#50675f','#f4f8f6','#dce7e1','#33806d','#ba5848'))
    st.html(f"""<style>
    .st-key-replay_review_economics [data-testid="stCaptionContainer"],
    .st-key-replay_review_economics [data-testid="stCaptionContainer"] p {{color:{muted}!important;opacity:1}}
    .eco-summary {{--edge:{stroke};--soft:{soft};--muted:{muted};font-size:14px;line-height:1.55;}}
    .eco-summary .eco-metrics {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
    .eco-summary .eco-metrics>div {{background:var(--soft);border:1px solid var(--edge);border-radius:10px;padding:12px 16px}}
    .eco-summary strong {{display:block;font-size:clamp(18px,1.55vw,24px);letter-spacing:-.015em;font-weight:650;line-height:1.45;margin:3px 0;font-variant-numeric:tabular-nums}}
    .eco-summary small,.eco-summary .eco-metrics span {{font-size:13px;color:var(--muted)}}
    .eco-summary .eco-lower {{display:grid;grid-template-columns:1.12fr 1fr;gap:25px;margin:18px 0 3px}}
    .eco-summary .eco-lower>div:nth-child(2) {{border-left:1px solid var(--edge);padding-left:22px}}
    .eco-summary h4 {{font:inherit;font-weight:650;margin:0 0 8px;padding:0;line-height:1.55}}
    .eco-summary .eco-line {{display:grid;grid-template-columns:86px 1fr 60px;gap:10px;align-items:center;font-size:13px;line-height:1.85}}
    .eco-summary b {{text-align:right;font-variant-numeric:tabular-nums;font-weight:550}}
    .eco-summary .eco-track {{background:var(--soft);border-radius:4px;height:8px;overflow:hidden}}
    .eco-summary .eco-track>div {{height:100%;border-radius:4px}}
    .eco-summary .eco-gain {{background:{gain}}}
    .eco-summary .eco-loss {{background:{loss}}}
    .eco-summary .eco-desc {{font-size:14px;line-height:1.8}}
    @media(max-width:780px) {{
    .eco-summary .eco-lower {{grid-template-columns:1fr;gap:12px}}
    .eco-summary .eco-lower>div:nth-child(2) {{border:0;padding-left:0}}
    .eco-summary .eco-metrics>div {{padding:9px}}
    .eco-summary .eco-metrics {{gap:6px}}
    }}
    @media(max-width:550px) {{
    .eco-summary .eco-metrics {{grid-template-columns:1fr}}
    .eco-summary .eco-metrics>div {{display:grid;grid-template-columns:1fr 1fr;align-items:center}}
    .eco-summary .eco-metrics strong {{font-size:17px;grid-row:1/3;grid-column:2;text-align:right}}
    }}
    </style>
    <div class="eco-summary">
      <div class="eco-metrics">{tiles}</div>
      <div class="eco-lower">
        <div><h4>各项对账户收益的贡献　<small>百分点</small></h4>{lines}</div>
        <div><h4>哪些原因还不能确认</h4><div class="eco-desc">{escape(reviewed['conclusion'])}</div></div>
      </div>
    </div>""")
    st.caption('以初始资金为分母，五项加总对应账户净收益。同行内差异还可能含有未控制的风格和偶然波动。')


def _mechanism_table(cards,reviewed):
    # Each row aligns the same economic question. Never render model HTML.
    heads=''.join('<th scope="col">'+escape(c['id']+'　'+c['title'])+'</th>' for c in cards)
    rows=''
    for field,label in view.TOPICS:
        rows+='<tr><th scope="row">'+escape(label)+'</th>'+''.join('<td>'+escape(c[field])+'</td>' for c in cards)+'</tr>'
    st.html(f"""<style>
    .eco-pair {{overflow-x:auto;border:1px solid rgba(124,146,136,.3);border-radius:10px}}
    .eco-pair table {{width:100%;table-layout:fixed;border-spacing:0;border-collapse:collapse;font-size:14px;line-height:1.65;color:inherit}}
    .eco-pair td,.eco-pair th {{text-align:left;vertical-align:top;overflow-wrap:anywhere;white-space:normal;padding:10px 13px;border:0;border-bottom:1px solid rgba(124,146,136,.2)}}
    .eco-pair td+td,.eco-pair th+th {{border-left:1px solid rgba(124,146,136,.15)}}
    .eco-pair th {{font-weight:550}}.eco-pair thead {{background:rgba(108,155,133,.12)}}
    .eco-pair th:first-child {{width:17%;background:rgba(108,155,133,.06)}}
    .eco-pair tbody tr:last-child>* {{border-bottom:0}}
    @media(max-width:650px) {{.eco-pair td,.eco-pair th {{padding:7px}}.eco-pair table {{font-size:13px}}.eco-pair th:first-child {{width:21%}}}}
    </style>
    <div class="eco-pair"><table><thead><tr><th>要回答的问题</th>{heads}</tr></thead><tbody>{rows}</tbody></table></div>""")
    for flag in ('settlement','intraday','direction'):
        ids='、'.join(c['id'] for c in cards if flag in reviewed['flags'][c['id']])
        if ids:
            st.warning(ids+'　'+FLAGS[flag])


def _timeline(bundle,reviewed,key):
    cards=bundle['study']['cards']
    st.caption('先把因子可能生效和失效的原因写清楚，再选择检验。下列人物、资金和心理活动都是待验证的解释。')
    _mechanism_table(cards,reviewed)
    st.caption(FLAGS['ownership'])
    if any('settlement' in f for f in reviewed['flags'].values()):
        st.markdown('[核对上交所交易规则第 3.1.4 至 3.1.5 条]('+EXCHANGE+')')
    st.markdown('**什么结果会改变判断**')
    st.write(FALSIFIER+' 这条规则只决定本期研究顺序。模型另提的盘中观察或行为证据，需要相应数据才能核实。')
    checks=bundle['study']['checks']
    st.write('A 和 B 分别检验两种解释。C 只替换一个条件，尝试推翻 '+bundle['study']['review']['challenge']+'。')
    _frame(view.check_table(checks),key+'_checks')
    st.caption(view.EXPLORE)
    with st.expander('逐批核对检验结果，看去掉什么日期会改变方向'):
        ident=st.radio('选择检验',['A','B','C'],horizontal=True,key=key+'_check')
        c=checks['ABC'.index(ident)]
        st.write(c['label']+'。均值 '+view.fmt(c['mean'],digits=3)+'，不重叠子集均值 '+view.fmt(c['nonoverlap_mean'],digits=3)+'，单位为百分点。')
        if c['tool']=='regime_spread':
            st.caption('每行显示当批同行相对表现，最终比较两类市场状态的批次均值。')
        _frame(view.check_detail(c),key+'_detail')
        for r in c['issues']:
            st.caption(REASONS[r])
    d=reviewed['crossed']
    if d:
        with st.expander('追加区分检验 · 短线买盘和隔夜高开能分开吗'):
            st.write('这项事后探索把目标拆成排名前半高开、前半未高开、后半高开、后半未高开四组。'
                     '比较排名时固定是否高开，比较高开时固定排名组，再把两组差额等权平均。单位为百分点。')
            _frame(view.crossing_rows(d),key+'_crossed')
            for metric,label in [('rank','排名差'),('gap','高开差')]:
                part=d[metric]
                st.write(f"{label}均值 {view.fmt(part['mean'],digits=3)}，完整批次 {part['valid']}，逐批剔除后变号 {len(part['flips'])} 次。")
            st.caption('仅看首日相对同行表现，任何一组为空就跳过该批。使用相同样本，不能作为独立验证。')


def _execution(bundle,key,controls):
    inputs=bundle['inputs']
    coverage=inputs['size_coverage']
    x=[b['execution'] for b in inputs['batches']]
    a,b,c=st.columns(3)
    a.metric('持仓市值资料完整',f"{coverage['complete']} / {coverage['days']} 天")
    b.metric('按持仓金额平均覆盖',view.weight(coverage['mean_weight']))
    c.metric('匹配到价格的买入成交',f"{sum(t['matched_lots'] for t in x)} / {sum(t['lots'] for t in x)} 笔")
    if inputs['warning']:
        st.warning(inputs['warning'])
    if coverage['complete']!=coverage['days']:
        st.caption('没有当日流通市值的股票不会套用其他日期的市值。不能用有资料的少数日期代表全期。')
    if inputs['supplement']:
        st.caption('使用单独核对的回顾性补录数据。原始市值有覆盖 '+str(coverage['original'])+' 天，补录后有覆盖 '+str(coverage['available'])+' 天。')
    st.markdown('**信号出现时，市场整体在涨还是在跌**')
    st.caption('当日可用股票中，上涨数量超过一半记为上涨面较宽。市场等权涨跌与页面所选比较指数口径不同。')
    _frame(view.market_rows(inputs,controls),key+'_market')
    for note in view.supplement_text(controls):
        st.caption(note)
    with st.expander('上涨面较窄时，这批目标是否更弱'):
        st.caption(view.REGIME_NOTE)
        _frame(view.regime_rows(bundle,controls),key+'_regimes')
    st.markdown('**剔除行业和规模影响后，还有多少相对收益**')
    st.caption(view.DESIGN)
    matched=st.radio('比较范围',['四个期限同一名单','纳入各期限所有已到期目标'],horizontal=True,key=key+'_sample')
    _frame(view.style_rows(inputs,matched=='四个期限同一名单'),key+'_style')
    st.caption('单位为百分点。各批等权，第一列收益从计划开盘算起，其余按不同对照计算。空白表示覆盖不足或尚未到期。')
    st.markdown('**买到的股票、时间和价格与计划差多少**')
    st.caption(view.EXECUTION+' 时点差和价格差以百分点计，负值表示在这个对照下表现更差。')
    _frame(view.execution_rows(inputs),key+'_exec')
    with st.expander('从目标名单追到每次买入与持仓'):
        dates=[r['signal'] for r in inputs['batches']]
        day=st.selectbox('信号日',dates,key=key+'_date')
        row=inputs['batches'][dates.index(day)]
        detail=row['execution']['detail']
        signals={r['instrument']:r for r in bundle['report']['diagnosis']['targets'] if r['signal']==day}
        st.caption('没有新增买入可能因为已有持仓。账户偏离按计划成交日收盘计算，包含当日涨跌。')
        _frame([{'代码':r['instrument'],'目标排名':signals[r['instrument']]['rank'],'目标权重':view.weight(r['target']),
                 '收盘权重':view.weight(r['actual']),'原有持仓':'是' if r['already'] else '否',
                 '首次买入':signals[r['instrument']]['first_buy'] or '无新增买入',
                 '可核对买入笔数':len(r['fills'])} for r in detail],key+'_positions')
        fills=bundle['report']['replay_context']['fills']
        _frame([{'账本序号':f['index']+1,'代码':r['instrument'],'计划成交日':row['first'],'实际买入日':f['when'],
                 '股数':fills[f['index']]['fill_qty'],'成交价（元）':fills[f['index']]['fill_price_cents']/100,
                 '时点差':view.fmt(f['delay'],digits=3),'价格差':view.fmt(f['price'],digits=3)}
                for r in detail for f in r['fills']],key+'_lots')
    with st.expander('逐日核对流通市值资料覆盖'):
        _frame([{'持仓日':r['date'],'原有覆盖':view.weight(r['base']),'本轮覆盖':view.weight(r['combined'])}
                for r in coverage['dates']],key+'_exposure')


def _industry(controls,key):
    if not controls:
        st.caption('未保存与本研究完全对应的行业事件材料。')
        return
    groups=controls['groups']
    st.markdown('**哪些行业在同一时间出现多家公司同类披露**')
    st.caption(view.GROUP_NOTE)
    if not groups:
        st.caption('本期没有找到符合条件的同行披露组。')
        return
    dates=sorted({o['signal'] for o in groups})
    a,b=st.columns(2)
    day=a.selectbox('查看信号日的同行披露',dates,key=key+'_peer_day')
    selected=[x for x in groups if x['signal']==day]
    sectors=sorted({o['sector'] for o in selected})
    sector=b.selectbox('选择目标行业',sectors,key=key+'_peer_sector')
    items=[x for x in selected if x['sector']==sector]
    _frame(view.group_rows({'groups':items}),key+'_groups')
    category=st.selectbox('核对一类披露的原始公告',[x['category'] for x in items],key=key+'_peer_cat')
    row=next(x for x in items if x['category']==category)
    st.caption('对应目标　'+'、'.join(row['targets'])+'。各公司保留最先符合条件的一条公告。')
    st.dataframe([{'证券':r['stock'],'发布时间':r['published_day'],'首见时间（上海）':view.shanghai(r['first_seen']),
                   '公告标题':r['title'],'原始编号':r['id'],'来源':r['url']} for r in row['issuers']],
                 column_config={'来源':st.column_config.LinkColumn('来源',display_text='巨潮资讯')},
                 hide_index=True,width='stretch',key=key+'_peer_links')


def _sources(bundle,reviewed,key,controls):
    packet=bundle['packet']
    study_data=bundle['study']
    st.write(view.PIT)
    if packet['unavailable']:
        st.warning(packet['unavailable'])
    _frame(view.retrieval_table(study_data),key+'_directions')
    with st.expander('每个信号日能找到多少篇不同的正反资料'):
        st.caption(view.AVAILABILITY_NOTE)
        _frame(view.availability_rows(bundle),key+'_daily_sources')
    r=study_data['retrieval']
    st.caption(f"有 {r['announcements']} 份目标公告和 {r['industry_events']} 份同行披露在对应信号前可见。"
               f"另有 {r['later_reactions']} 份事后反应记录、{r['background']} 份背景材料。数量按各类来源去重。")
    records=packet['records']
    if not records:
        st.info('没有可展示的资料，不据此推断事件影响。')
        return
    scopes=list(dict.fromkeys(x['scope'] for x in records))
    a,b=st.columns(2)
    window=a.selectbox('资料边界',scopes,format_func=view.WINDOW.get,key=key+'_window')
    kinds=list(dict.fromkeys(x['kind'] for x in records if x['scope']==window))
    selected=b.selectbox('来源类型',kinds,format_func=view.CATEGORY.get,key=key+'_kind')
    items=[x for x in records if x['scope']==window and x['kind']==selected]
    if window=='signal' and any(x['roles'] for x in items):
        labels={'全部':None}
        for c in study_data['cards']:
            for d,direction in view.SIGN.items():
                labels[c['id']+' · '+direction]=[c['mechanism'],d]
        select=st.radio('按假设筛选线索',list(labels),horizontal=True,key=key+'_role')
        if labels[select]:
            items=[x for x in items if labels[select] in x['roles']]
    if items:
        record=st.selectbox('核对一条材料',range(len(items)),format_func=lambda n:
                        (items[n]['signal'] or view.WINDOW[window])+'　'+items[n]['title'][:100],key=key+'_paper')
        item=items[record]
        info=view.evidence_rows(bundle,[item])[0]
        with st.container(border=True):
            st.text(item['title'])
            st.caption(' · '.join([info['证据编号'],info['方向或类别'],'首见时间（上海） '+info['首见时间（上海）']]))
            if 'excerpt' in item:
                st.text(item['excerpt'])
                st.caption(('已核验第 '+str(item['page'])+' 页' if item.get('page') else '页码未核实')
                           +f" · 字符区间 {item['start']} 至 {item['end']} · 检索词 "+'、'.join(item['query']))
            else:
                st.caption('证券 '+item['instrument']+' · 发布日 '+item['published']+' · '+(item.get('sector') or item['category']))
                if window=='reaction':
                    st.write(f"后续观察日 {item['day']}，持仓损益 {item['pnl_cents']/100:+,.2f} 元。无法据此确认公告引发了损益。")
                st.link_button('核对巨潮资讯原始公告',item['url'])
            st.caption('来源指纹 '+item['document_sha256'])
    else:
        st.info('这个方向没有合规命中，不能按零收益或相反观点处理。')
    with st.expander('逐日查看过滤了哪些资料'):
        _frame([{'信号日':s,'片段总量':x['total_chunks'],'未知时间':x['pit_filter_available_at_unknown'],
                 '信号后才可见':x['pit_filter_available_at_future'],'可排序':x['restricted_index_size']}
                for s,x in packet['pit'].items()],key+'_pit')
        st.caption('公告按信号前七个自然日和本机首见时间过滤，按类别限制展示数量，不代表全市场事件频率。')
    with st.expander('核对公告对应的交易目标与行业事件'):
        _frame(view.event_rows(reviewed['events']),key+'_notices')
        _industry(controls,key)



def _critic(project,bundle,reviewed,key):
    if bundle['engine']=='model':
        st.write('反方使用独立的模型任务，只看脱敏统计、可核实的质疑选项和证据类别，看不到研究员的初判。两个任务使用相同的模型配置。')
    else:
        st.caption('本地模式用预设反例规则复查，未调用外部模型。')
    _frame(view.decision_rows(bundle,reviewed),key+'_reason')
    st.info(reviewed['conclusion'])
    st.markdown('**经济推理的哪些环节还缺证据**')
    _frame(view.evaluation_rows(bundle['study']),key+'_eval')
    for code in dict.fromkeys(x for flags in reviewed['flags'].values() for x in flags):
        ids='、'.join(i for i,flags in reviewed['flags'].items() if code in flags)
        st.write(ids+'　'+FLAGS[code])
    with st.expander('查看研究记忆、范围和请求记录'):
        sc=store.scope(bundle)
        m=store.memory(bundle,reviewed)
        st.write(m['category']+'。'+m['inference_limit'])
        st.text(f"{sc['account']} · {sc['first']} 至 {sc['last']} · {sc['benchmark'] or '无基准'}")
        st.code(sc['formula'],language=None)
        st.caption('仅列出同一因子、方向、账户、基准与合同下，在本次信号日前已经完成记录的研究。旧判断不回流为选股奖励。')
        prior=store.prior(project,bundle)
        if not prior:
            st.caption('没有满足时间与合同要求的更早记录。')
        for p in prior:
            st.text(p['scope']['last']+'　'+p['decision'])
        if bundle['calls']:
            _frame([{'步骤':r['step'],'任务':study.STEPS[r['step']-1],'模型':r['returned'] or r['requested'],
                     '独立任务编号':r['task'],'请求指纹':r['request_sha256']} for r in bundle['calls']],key+'_requests')
        st.json(m,expanded=False)


def _experiment(project,bundle,matching,key):
    if not bundle['study']['verified_finding']:
        st.info('这份报告没有通过逐笔成本和损失核对的可交接问题。模型猜测不会触发试验。')
        return None
    try:
        proposal=iteration.propose(bundle)
        trial=iteration.result(project,bundle)
    except (OSError,ValueError,KeyError,TypeError):
        st.warning('母因子、证据或实验收据没有通过核对，已停止交接。')
        return None
    finding=bundle['study']['verified_finding']
    st.markdown('**从问股交给因子迭代的唯一问题**')
    st.write(f"已核实 {finding['fills']} 笔模拟成交共扣减 {finding['cost_cents']/100:,.2f} 元。"+finding['limit'])
    st.write(proposal['hypothesis']+proposal['falsifier'])
    st.caption('使用历史沪深 300 成分，目标 30 只，每五个交易日调仓。2022 年预筛通过后才在 2023 年 1 月至 7 月配对模拟。'+view.LIMIT)
    if not trial and matching and st.button('登记并执行一次本地开发实验',key=key+'_start_exp'):
        with st.spinner('核验成本、母因子与历史成分，锁定预算并执行…'):
            try:
                trial=iteration.start(project,digest(bundle))
            except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired):
                st.error('开发实验未返回完整收据。请核对快照与登记情况，已登记的试验不会重跑。')
                return None
    if trial:
        for note in view.trial_notes(trial):
            st.write(note)
        if 'style' in trial:
            s=trial['style']
            x=s['rankic']['parent']
            st.caption(f"开发期 {s['dates']} 个共同有效截面的排名相关均值。它们仅用于了解这段历史的风格影响。")
            _frame([{'原始':round(x['raw'],5),'仅市值中性':round(x['size'],5),'仅行业中性':round(x['industry'],5),
                      '双中性':round(x['joint'],5)}],key+'_trial_style')
        with st.expander('核对开发协议与每次名单变动'):
            st.caption('试验指纹 '+trial['trial'])
            st.text('预筛 '+iteration.CONFIG['screen']+'　成交 '+iteration.CONFIG['costs'])
            st.caption('数据快照 '+iteration.SNAPSHOT_SHA)
            if 'targets' in trial:
                _frame([{'信号日':r['signal'],'原名单替换':r['baseline'],'缓冲后替换':r['augmented']}
                        for r in trial['targets']['by_date']],key+'_trial_targets')
    return trial


def _generate(report,project,key,journal,sources,expanded):
    with st.expander('开始新研究 · 选择本地复核或调用模型',expanded=expanded):
        mode=st.radio('研究方法',['本地复核','模型研究与独立反方'],horizontal=True,key=key+'_mode')
        external=mode!='本地复核'
        settings=None
        if external:
            try:
                settings=choose_model(st,configured_settings(project),key+'_economic')
            except (OSError, ValueError, KeyError) as exc:
                st.warning(str(exc))
            st.write('研究与反方审查使用上方所选模型，最多 5 次请求，可能计费。仅发送公式、方向、脱敏统计、证据类别与选项。'
                     '证券代码、逐笔交易、公告和文献原文保留在本机。')
        else:
            st.caption('本地按预设机制复算并检索来源，全程不调用外部模型。结果单独归档，原始报告保持不变。')
        st.caption('完成后不会自动改动投资账户或开始新试验。')
        ready=batch_analysis(report['diagnosis']['targets'])['groups']>=2
        if not ready:
            st.warning('共同到期批次不足两批，暂不调用模型。')
        if not st.button('开始五步模型研究' if external else '开始本地复核',
                         key=key+'_run',type='primary',disabled=not ready or (external and settings is None)):
            return None
        with st.status('检查行情日期、账本与历史市值资料…',expanded=True) as status:
            try:
                inputs=build_inputs(report,journal,sources,project)
                study.validate_inputs(report,inputs)
                clients=study.clients(settings) if external else (None,None)
                def progress(text):
                    status.write(text)
                bundle=study.run(report,inputs,sources,author=clients[0],opponent=clients[1],progress=progress)
                ident,_=store.save(project,bundle)
                try:
                    addon=controls_api.build(bundle,sources,project=project)
                    controls_api.save(project,bundle,addon)
                except (OSError,sqlite3.Error,ValueError,TypeError,KeyError):
                    st.warning('主研究已保存，未能核对独立的行业披露和市场补充材料，暂不引用。')
                status.update(label='研究已保存，展开查看每一步',state='complete',expanded=False)
                return ident
            except Exception as exc:
                # Do not display provider bodies, credentials, document content or HTTP URLs.
                status.update(label='研究未完成，保留已有档案，不自动重试',state='error')
                if type(exc)==ValueError and str(exc).startswith(('机制','两条','应在','研究','归档','发表','复核','信号',
                       '持仓','调仓','目标','成交','未找到','请先','当前活动','已','公式','反方','四个','本地')):
                    st.warning(str(exc)[:140])
                else:
                    st.warning('请核对数据、模型配置与各步回执。错误类型为 '+type(exc).__name__+'。')
                return None


@st.fragment
def render_economics(report,project,key,journal,sources):
    if not journal or not sources or 'diagnosis' not in report:
        return
    project=Path(project)
    key+='_economics'
    with st.container(border=True,key=key):
        st.subheader('问股智能体 · 经济机制研究')
        st.caption('先看账本能确认什么，再检查亏损原因。每项解释都可以追到对应的调仓、证据和反例。')
        try:
            history=store.history(project,report)
            chosen=_generate(report,project,key,journal,sources,not any(r['match'] for r in history))
            if chosen:
                history=store.history(project,report)
            if not history:
                st.caption('依次核对经济假设、市场与成交、正反证据、独立复核，最后才决定能否交给因子迭代。')
                return
            rows={r['key']:r for r in sorted(history,key=lambda r:not r['match'])}
            def title(k):
                r=rows[k]
                return ('当前条件' if r['match'] else '历史条件')+' · '+view.MODE[r['engine']]+' · '+view.shanghai(r['created'])+' · '+k[:8]
            if len(rows)==1:
                ident=next(iter(rows))
                st.caption('读取已保存研究　'+title(ident)+'　浏览不调用模型')
            else:
                if chosen:
                    st.session_state[key+'_saved']=chosen
                ident=st.selectbox('已保存研究 · 浏览不调用模型',list(rows),format_func=title,key=key+'_saved')
            matching=rows[ident]['match']
            bundle=store.read(project,ident)
            if not matching:
                sc=store.scope(bundle)
                st.warning(f"以下为历史记录，账户区间、基准、报告或市值资料与当前条件有差异。归档范围为 {sc['first']} 至 {sc['last']}，{sc['benchmark'] or '无基准'}。")
            reviewed=audit(bundle)
            try:
                controls=controls_api.read(project,bundle)
            except (OSError,sqlite3.Error,ValueError,TypeError,KeyError):
                st.warning('市场与行业补充材料未通过核对，以下仅展示冻结的研究。')
                controls=None
            name=key+'_'+ident[:12]
            _overview(bundle,reviewed)
            panels=st.tabs(['01　机制假设','02　风格与成交','03　正反证据','04　反方复核','05　因子迭代'])
            with panels[0]:
                _timeline(bundle,reviewed,name)
            with panels[1]:
                _execution(bundle,name,controls)
            with panels[2]:
                _sources(bundle,reviewed,name,controls)
            with panels[3]:
                _critic(project,bundle,reviewed,name)
            with panels[4]:
                trial=_experiment(project,bundle,matching,name)
            from economic_report import html
            with st.container(horizontal=True):
                st.download_button('下载离线交互报告',html(bundle,trial,controls).encode('utf8'),
                                   file_name='经济归因_'+ident[:12]+'.html',mime='text/html',key=name+'_html',on_click='ignore')
                st.download_button('下载完整经济归因报告',view.markdown(bundle,trial,controls).encode('utf8'),
                                   file_name='经济归因_'+ident[:12]+'.md',mime='text/markdown',key=name+'_download',on_click='ignore')
        except (sqlite3.Error,OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            st.warning('该研究未能通过核验，请保留原始材料。下方账本复盘仍可使用。错误类型为 '+type(exc).__name__+'。')
