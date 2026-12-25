"""Read-only phase-one investigation views."""
import streamlit as st

from attribution_research import (GROUPS, H, LIMIT, READING, SCOPE_NOTE, batch_analysis,
                                  challenge_summary, check_label, check_description, pp)


def batch_chart(base):
    import plotly.graph_objects as go

    batches = [b for b in base['batches'] if b['count']]
    if len(batches)<2:
        return None
    fig = go.Figure()
    buttons = []
    for h in H:
        for field,label,color in [('mean','该批表现','#24947b'),('removed','剔除该批后的均值','#cc8942')]:
            values = [b[field][h]*100 for b in batches]
            fig.add_bar(
                orientation='h',x=values,y=[b['signal'] for b in batches],
                name=label,visible=h=='10',marker_color=color,
                text=[f'{v:+.2f}' for v in values],textposition='outside',cliponaxis=False,
                hovertemplate='%{y} · '+label+' %{x:+.2f} 个百分点<extra></extra>')
        extent = max(abs(b[field][h]*100) for b in batches for field in ('mean','removed'))
        bound = max(.1,extent*1.35)
        buttons.append(dict(label=h+' 日',method='update',args=[
            {'visible':[v==h for v in H for _ in range(2)]},
            {'xaxis.range':[-bound,bound]}]))
    fig.update_layout(
        height=min(720,145+len(batches)*62),barmode='group',bargap=.3,showlegend=True,
        legend=dict(orientation='h',y=-.16,x=.5,xanchor='center',yanchor='top'),
        margin=dict(l=6,r=22,t=54,b=66),dragmode=False,
        xaxis=dict(zeroline=True,zerolinewidth=1,zerolinecolor='#84958e',range=[-bound,bound],fixedrange=True),
        yaxis=dict(type='category',autorange='reversed',fixedrange=True),
        updatemenus=[dict(type='buttons',direction='right',active=3,buttons=buttons,
                          x=0,xanchor='left',y=1,yanchor='bottom',pad=dict(b=8))])
    return fig


def render_batches(targets):
    base = batch_analysis(targets)
    st.markdown('**平均值是否由少数几次调仓决定？**')
    st.write(f"总计 {len(targets)} 个目标名额，四个期限可共同对照的有 {base['count']} 个，"
             f"来自 {base['groups']} 次调仓。"+base['summary'])
    with st.expander('按信号日比较表现与逐批剔除结果'):
        st.write(LIMIT)
        chart = batch_chart(base)
        if chart is not None:
            st.markdown('**选一个持有期限，看看去掉哪一批后方向会改变**')
            st.caption('单位为百分点。每行是一个信号日，零线左边落后于同行，右边跑赢同行。')
            st.plotly_chart(chart,width='stretch',config={'displayModeBar':False,'scrollZoom':False})
        for key,heading in [('mean','每批目标相对同行表现'),('removed','每次单独去掉一批，重算剩余目标的均值')]:
            st.markdown('**'+heading+'（百分点）**')
            rows = []
            for r in base['batches']:
                if key=='removed' and not r['count']:
                    continue
                row = {'信号日':r['signal'],'有效 / 全部':f"{r['count']} / {r['targets']}"} if key=='mean' else {
                    '剔除的信号日':r['signal'],'剩余名额':r['remaining']}
                row.update({h+' 日':pp(r[key][h]) for h in H})
                if key=='removed':
                    row['正负改变的期限'] = '、'.join(h+' 日' for h in H if r['signal'] in base['flips'][h]) or '—'
                rows.append(row)
            if rows:
                st.dataframe(rows,hide_index=True,width='stretch')
        st.caption('信号日是决定下一批目标的日期，当天的持仓损益可能来自上一批。没有完整的十日结果或同行对照时，表中显示不足。')


def render_investigation(report,key):
    from certalpha.stock_attribution import economic_mechanism

    study = report['model_commentary']['research']
    st.subheader('竞争假设与反证')
    st.write('**为什么这个因子可能赚钱或亏钱**　'+economic_mechanism(report['replay_context']))
    st.info(study['conclusion'])
    st.write('**补充检验改变了什么**　'+challenge_summary(study))
    st.write('**影响判断的证据**　'+study['reason'])
    st.caption('模型先提出两种假设，优先检验 A。以下差值由程序按有效批次等权计算，基础批次表按目标名额等权。'+SCOPE_NOTE)
    st.dataframe([{'检验':c['id'],'持有期':str(c['days'])+' 日','检验问题':c['question'],
                   '平均差值（百分点）':pp(c['mean']),'预期同向 / 有效批次':str(len(c['supporting']))+' / '+str(c['valid']),
                   '核对结果':c['status']} for c in study['checks']],hide_index=True,width='stretch',key=key+'_summary')
    for c in study['checks']:
        with st.container(border=True):
            st.markdown('**'+check_label(c)+'**')
            st.text(check_description(c))
            st.caption(READING[c['tool']])
            st.caption('与预期一致　'+('、'.join(c['supporting']) or '无')+'　　与预期相反　'+('、'.join(c['opposing']) or '无'))
            if c['flips']:
                st.caption('单独剔除后均值变号　'+'、'.join(c['flips']))
            if c['by_date']:
                with st.expander('核对 '+c['id']+' 的逐批证据'):
                    groups = GROUPS.get(c['tool'])
                    st.caption('收益及差值单位均为百分点。缺少任一组的批次不参与平均。' if groups else '每批均值由该批全部可比目标计算，单位为百分点。')
                    rows = []
                    for r in c['by_date']:
                        detail = {'信号日':r['signal']}
                        if groups:
                            for k,label in zip(('a','b'),groups):
                                detail[label+'名额'] = r[k]
                                detail[label+'均值'] = pp(r['mean_'+k])
                        else:
                            detail['名额'] = r['a']
                        rows.append({**detail,'当批差值':pp(r['value']),'剔除后均值':pp(r['removed'])})
                    st.dataframe(rows,hide_index=True,width='stretch',key=key+'_test_'+c['id'])
    st.caption('同一历史样本上多次探索，未获得独立样本确认。观察到分组差异不代表已经证明经济机制。')
