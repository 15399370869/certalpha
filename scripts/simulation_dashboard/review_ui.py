"""Readable decision reports backed by program facts and optional model explanations."""
import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from review import choose_model, configured_settings, display, generate_commentary, inquire_attribution, markdown
from review_sources import allowed_roots, read_bound
from review_store import compare, latest_research, observation_day, records, save


def attribution_inputs(data, account, project, journal=None):
    from io import StringIO
    import csv
    specs = [
        ('market', '基准日收益', ['date','benchmark_return'], '可另加 opening_beta、risk_free_return 两列，手工贝塔仅用于条件估算，期初可得性未核验。'),
        ('sector', '行业权重与收益', ['date','sector','portfolio_weight','benchmark_weight','portfolio_return','benchmark_return'], '每个日期、行业一行，现金单列。填写两侧期初权重和当日行业收益，零权重组的参考收益口径须一致。'),
        ('style', '风格暴露与因子收益', ['date','factor','active_exposure','factor_return'], '每个日期、因子一行。填写组合减基准的期初暴露和同尺度因子日收益。')]
    prefix = 'attr_' + data['entry']['id'] + '_' + (account or 'all')
    with st.expander('设置比较基准与归因资料（可选）'):
        st.caption('按本次回放的全部结算日比较。多账户按等初始资金合并。收益用小数填写，首日与账户建仓时点对齐。')
        from attribution_archive import active_index_archive, index_returns, opening_sectors, market_backdrop
        files, source, name = {}, None, ''
        mode = st.radio('基准来源', ['未指定','已登记指数行情','手工上传'], index=1 if account else 0,
                        horizontal=True, key=prefix+'_mode')
        if mode == '已登记指数行情':
            try:
                run, manifest, indices = active_index_archive(project)
                if not indices:
                    raise ValueError('尚无已登记指数')
                code = st.selectbox('选择比较指数', list(indices), index=list(indices).index('000300.SH') if '000300.SH' in indices else 0,
                                    format_func=lambda k: indices[k]+' '+k, key=prefix+'_index')
                csv_bytes, source = index_returns(run, manifest, code, list(data['equity_history']), data['signal_day'])
                if account:
                    source['backdrop'] = market_backdrop(run, manifest, indices, list(data['equity_history']), data['signal_day'])
                files['market'] = csv_bytes
                name = indices[code]+' '+code+'（收盘至收盘价格收益）'
                st.caption('事后比较基准。行情归档观测时间 '+source['observed_at'])
            except (OSError, KeyError, ValueError) as exc:
                st.warning('归档基准不可用。'+str(exc))
        elif mode == '手工上传':
            name = st.text_input('基准名称与收益口径', key=prefix+'_name')
        if journal and st.checkbox('按前收盘持仓生成行业权重草表', key=prefix+'_derive'):
            try:
                import pandas as pd
                from hashlib import sha256
                from io import BytesIO
                parts, bindings = [], []
                for path in sorted((project/'data_csmar/STK_INDUSTRYCLASS').glob('*.parquet')):
                    raw = path.read_bytes()
                    parts.append(pd.read_parquet(BytesIO(raw)))
                    bindings.append({'文件': path.name, 'SHA256': sha256(raw).hexdigest()})
                if not parts:
                    raise ValueError('没有历史行业分类文件')
                weights = opening_sectors(journal, pd.concat(parts, ignore_index=True))
                st.caption('取前一收盘的实际持仓，首日按初始现金。行业按历史生效日匹配，发布日期未核验。基准权重与两侧行业收益留空，补齐后方可分解。')
                st.download_button('下载已填组合权重的行业草表', weights.to_csv(index=False).encode('utf-8-sig'),
                                   file_name='sector_opening_weights.csv', key=prefix+'_weights')
                st.json(dict(账本指纹=journal['sha256'], 行业分类='P0203', 分类文件=bindings), expanded=False)
            except (KeyError, ValueError, OSError) as exc:
                st.warning('行业权重草表不可用。'+str(exc))
        if mode == '未指定':
            return name,files,source
        st.caption('手工上传资料均标为「用户提供，期初可得性未核验」。')
        for col,(role,label,fields,help_text) in zip(st.columns(3), specs):
            with col:
                if role == 'market' and mode != '手工上传':
                    continue
                uploaded = st.file_uploader(label, type='csv', key=prefix+role, help=help_text)
                buf = StringIO()
                writer = csv.writer(buf)
                writer.writerow(fields)
                writer.writerows([[day]+['']*(len(fields)-1) for day in data['equity_history']])
                st.download_button('下载'+label+'模板', buf.getvalue().encode('utf-8-sig'),
                    file_name=role+'.csv',key=prefix+role+'_template')
                if uploaded: files[role] = uploaded.getvalue()
        st.caption('三种分解并列解释超额收益。行业重构差额包含费用、期内交易或数据差异，差额较大时应先检查原表。')
    return name.strip(),files,source


def source_panel(report, project, key):
    with st.expander('逐项核对事实与原始材料'):
        by_id = {f['id']: f for f in report['facts']}
        selected = st.selectbox('选择要核对的事实', list(by_id),
                                format_func=lambda ident: by_id[ident]['label'], key=key + '_source_fact')
        item = by_id[selected]
        st.write(item['label'] + '：' + display(item) + '，截至 ' + item['as_of'])
        relevant = [e for e in report['evidence'] if e['id'] in item['evidence_ids']]
        for evidence in relevant:
            st.markdown('**' + evidence['label'] + '**')
            st.caption(evidence['status'])
            refs = evidence.get('artifacts', [])
            if evidence.get('csv_inputs'):
                for role, content in evidence['csv_inputs'].items():
                    st.download_button('下载归因输入 · '+{'market':'基准','sector':'行业','style':'风格'}[role], content.encode('utf-8-sig'), file_name=role+'.csv',key=key+'_'+selected+'_'+role)
            elif evidence['id']=='research' and 'diagnosis' in report:
                st.caption('日线清单以及行业、市值文件的校验指纹')
                st.json(report['diagnosis']['sources'],expanded=False)
                st.download_button('下载信号、持仓、风格与公告对照明细',
                                   json.dumps(report['diagnosis'],ensure_ascii=False,indent=2).encode(),
                                   file_name='research_evidence.json',key=key+'_evidence_'+selected)
            elif not refs:
                st.caption('该项为账本查询或既有快照结果，可结合事实表与结构化报告核对；本记录未绑定可下载的原始文件。')
            for index, ref in enumerate(refs):
                try:
                    raw = read_bound(ref, allowed_roots(project))
                    st.download_button('下载原始材料 · ' + ref['label'], raw, file_name=ref['filename'],
                        mime='text/csv' if ref['filename'].endswith('.csv') else 'application/json',
                        key=f'{key}_{selected}_{evidence["id"]}_{index}_source')
                    st.caption('已核对组装时文件指纹 · ' + ref['sha256'])
                except (OSError, ValueError, KeyError) as exc:
                    st.error('此来源暂不可下载，请核对原始材料。' + str(exc))


def history_panel(report, project, key):
    path = project / 'certalpha_runs/simulation_dashboard/reviews.sqlite3'
    with st.expander('已保存报告与后续变化'):
        st.caption('保存的是当时可见内容。后续变化只比较同一类型、合同与账户范围，AI 解读继续保留待复核状态。')
        search = st.text_input('搜索已保存报告', placeholder='输入因子编号、日期或关键词', key=key + '_history_search')
        try:
            entries = records(path, search=search.strip())
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            st.error('已保存报告校验失败，请核对独立报告库。' + str(exc))
            return
        if not entries:
            st.info('没有匹配的已保存报告。可先保存当前报告，或清空搜索词。')
            return
        labels = {}
        for entry in entries:
            body = entry['report']
            stamp = datetime.fromisoformat(entry['saved_at_utc']).astimezone(ZoneInfo('Asia/Shanghai'))
            labels[entry['id']] = (stamp.strftime('%m-%d %H:%M:%S') + ' · ' +
                ('历史回放' if body['kind'] == 'historical_replay' else '前向账户') + ' · ' +
                str(body['scope'].get('account') or '全部账户') + ' · 截至 ' + observation_day(body)
                + ' · ' + ('模型深度研究' if (body.get('model_commentary') or {}).get('research')
                           else '问股智能体归因' if (body.get('model_commentary') or {}).get('subagent')
                           else '含 AI 解读' if body.get('model_commentary') else '事实报告') + ' · ' + entry['id'][:6])
        ident = st.selectbox('选择已保存报告', list(labels), format_func=labels.get, key=key + '_history_record')
        stored = next(row for row in entries if row['id'] == ident)['report']
        outcome = compare(stored, report)
        if outcome['compatible']:
            st.info(outcome['message'])
            st.caption('程序状态：' + outcome['state_before'] + ' → ' + outcome['state_now'])
            st.dataframe(outcome['rows'], hide_index=True, width='stretch', key=key + '_comparison')
        else:
            st.warning(outcome['message'])
        st.caption('事实变化不自动构成预测命中、因果归因、独立有效性或正式 ΔU。')
        if stored['schema'] == 'decision-review/v1' and stored.get('model_commentary'):
            st.warning('历史版本的解释未做方向校验，仅作原始记录。')
        study = (stored.get('model_commentary') or {}).get('research')
        if study:
            from research_ui import render_investigation
            with st.expander('回看已保存的假设与反证'):
                render_investigation(stored,key+'_stored')
        with st.expander('阅读当时保存的完整报告'):
            st.markdown(markdown(stored))
        if stored.get('model_commentary'):
            st.caption('本份 AI 解读仍待复核，以下引用来自当时保存的事实。')
        source_panel(stored, project, key + '_saved')
        st.download_button('下载选中报告 JSON', json.dumps(stored, ensure_ascii=False, indent=2).encode('utf-8'),
                           file_name='saved_review_' + ident[:12] + '.json', mime='application/json', key=key + '_saved_json')


def replay_detail(report, key, project):
    from certalpha.stock_attribution import assess_report
    context = report['replay_context']
    facts = {f['id']: f for f in report['facts']}
    days = {d['date']:d for d in context['daily']}
    fills = context['fills']
    names = {s['instrument']:s['name'] for s in context['stocks']}
    key += report['report_sha256'][:12]
    st.subheader('这次盈亏从哪里来')
    st.caption(report['scope']['account'] + ' · ' + facts['fill_summary']['value'])
    if report['scope'].get('benchmark'):
        st.caption('比较基准 · ' + report['scope']['benchmark'] + '　可在上方更换。')
        for col, ident, label in zip(st.columns(3), ('net_return','relative_benchmark','relative_excess'),
                                     ('账户净收益','基准收益','超额收益')):
            col.metric(label, display(facts[ident]))
    else:
        st.warning('没有可用的同期基准。下方只解释账户自身盈亏，无法判断跑赢或跑输市场。')
    if 'diagnosis' in report:
        from diagnosis_ui import render_diagnosis
        try:
            previous = latest_research(project / 'certalpha_runs/simulation_dashboard/reviews.sqlite3',report)
        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error):
            previous = None
            st.warning('未能核验历史研究。下方只展示当前回放。')
        if previous:
            from research_ui import render_investigation
            note = previous['model_commentary']
            when = datetime.fromisoformat(note['generated_at_utc']).astimezone(ZoneInfo('Asia/Shanghai'))
            with st.expander('查看已完成的深度研究 · 无需再次调用模型'):
                st.caption(f"同一账户、区间、基准与报告指纹 · {when:%Y-%m-%d %H:%M} · {note['model'] or note['requested_model']} · 待复核")
                render_investigation(previous,key+'_previous')
                st.download_button('下载这次深度研究报告',markdown(previous).encode('utf-8'),
                                    file_name='research_'+previous['report_sha256'][:12]+'.md',
                                    mime='text/markdown',key=key+'_previous_md')
        render_diagnosis(report,key,facts)
    else:
        notes = assess_report(report)['notes']
        for title, i in [('哪些股票影响最大',0),('市场和账户当时怎样走',2),('交易成本吃掉了多少收益',1),
                         ('这个因子为什么可能赚钱或亏钱',3)]:
            st.markdown('**'+title+'**')
            if i == 3:
                st.code(facts['factor_rule']['value'], language=None)
            st.text(notes[i]['text'])
    with st.expander('按日核对市场、账户与个股盈亏'):
        indices = report['scope'].get('benchmark_source',{}).get('backdrop',[])
        rows = []
        for date,d in days.items():
            row = {'日期':date, '账户':f"{d['portfolio']:+.2%}",
                   '基准':f"{d['benchmark']:+.2%}" if d['benchmark'] is not None else '未指定',
                   '账户盈亏（元）':d['pnl_cents']/100, '成交笔数':d['fills']}
            row.update({r['name']:f"{r['daily'][date]:+.2%}" for r in indices if r['available']})
            rows.append(row)
        st.dataframe(rows, hide_index=True, width='stretch')
        date = st.selectbox('查看哪一天的盈亏',list(days),index=list(days).index(facts['day_pnl']['as_of']),key=key+'_day')
        day = days[date]
        st.caption(f"当日盈亏 {day['pnl_cents']/100:+,.2f} 元，含未到账权益变动 {day['rights_change_cents']/100:+,.2f} 元。"
                   '个股盈亏按持仓市值变动加卖出净收入、减买入支出、加现金分红计算。')
        st.dataframe([{'证券代码':code, '简称（最近成交日）':names.get(code,'未收录'), '当日盈亏（元）':v/100}
                      for code,v in sorted(day['stock_pnl_cents'].items(),key=lambda pair:pair[1])],
                     hide_index=True,width='stretch')
    with st.expander(f'逐笔查成交 · 共 {len(fills)} 笔'):
        left,right = st.columns(2)
        code = left.selectbox('证券', ['全部']+sorted(names),format_func=lambda c:c+' '+names.get(c,''),key=key+'_code')
        date = right.selectbox('成交日',['全部']+list(days),key=key+'_date')
        selected = [t for t in fills if code in ('全部',t['instrument']) and date in ('全部',t['exec_date'])]
        if selected:
            st.dataframe([{'信号日':t['signal_date'],'成交日':t['exec_date'],'代码':t['instrument'],'简称':t['name'],
                           '方向':'买入' if t['side']=='BUY' else '卖出','目标排名':t['rank'],
                           '股数':t['fill_qty'],'成交价（元）':t['fill_price_cents']/100,'成交额（元）':t['notional_cents']/100,
                           '佣金（元）':t['commission_cents']/100,'印花税（元）':t['stamp_tax_cents']/100,
                           '滑点（元）':t['slippage_cents']/100,'冲击成本（元）':t['impact_cents']/100}
                          for t in selected],hide_index=True,width='stretch')
        else:
            st.caption('所选条件下没有成交，持仓市值仍可能变化。')
        st.caption('仅列实际模拟成交。排名来自信号日目标名单，滑点和冲击已计入成交价。')
    with st.expander('查看全部个股贡献与期末持仓'):
        st.dataframe([{'证券代码':s['instrument'],'简称（最近成交日）':s['name'],
                       '对初始资金贡献（百分点）':round(s['contribution']*100,4),'期末股数':s['quantity']}
                      for s in context['stocks']],hide_index=True,width='stretch')


def render_review(report, project, key):
    st.subheader(report['title'])
    st.caption('账本事实与程序判定自动整理；AI 补充解释单独标记并绑定事实。')
    if report['state'] in ('ATTENTION_REQUIRED', 'NO_SEALED_SIGNAL'):
        st.warning(report['state_label'] + '。' + report['conclusion'])
    else:
        st.info(report['state_label'] + '。' + report['conclusion'])
    st.caption('报告类型：' + ('历史模拟回放' if report['kind'] == 'historical_replay' else '冻结前向账户')
               + ' · 因子有效性待评价 · 正式 ΔU 待评价')
    if 'replay_context' in report:
        replay_detail(report,key,project)
        extra = st.expander('核对账户统计、数据限制和未成交订单')
    else:
        extra = st.container()
    facts, risk = extra.columns([1.5, 1], gap='large')
    with facts:
        st.markdown('**已核对事实**')
        st.dataframe([{'事实': f['label'], '结果': display(f), '截至日期': f['as_of'], '输入口径': f.get('input_timing','')}
                      for f in report['facts']], hide_index=True, width='stretch', key=key + '_facts')
    with risk:
        st.markdown('**风险与限制**')
        for text in report['risks']:
            st.write('• ' + text)
    if report.get('unfilled_reasons'):
        extra.markdown('**未完全成交的原因**')
        extra.dataframe([{'原因': reason, '订单数': count} for reason, count in report['unfilled_reasons'].items()],
                     hide_index=True, width='stretch', key=key + '_reasons')
    extra.markdown('**下一步按什么条件处理**')
    for i, text in enumerate(report['next_conditions'], 1):
        extra.write(f'{i}. {text}')
    st.divider()
    historical = report['kind'] == 'historical_replay'
    st.subheader('归因分项与对账' if 'replay_context' in report else '历史业绩归因' if historical else '前向账户归因资料')
    if historical:
        scope = report['scope']
        st.caption(f"首次信号 {scope['signal_day']} · 估值截至 {scope['valuation_day']} · 基准 {scope.get('benchmark') or '未指定'}")
        by_id = {f['id']: f for f in report['facts']}
        if 'portfolio_net' in by_id:
            for col,ident in zip(st.columns(3), ('gross','cost_drag','portfolio_net')):
                col.metric(by_id[ident]['label'].split(' · ')[-1],display(by_id[ident]))
            st.caption('按实际成交计算。' + ('本表按各账户等初始资金合并，前文另列账户净收益中位数。' if not scope['account'] else '费用已反映在净收益中。'))
        contributions = [f for f in report['facts'] if f.get('unit') == 'return' and f['id'] not in ('gross','cost_drag','portfolio_net')]
        from certalpha.stock_attribution import relative_key, SECTOR_RESIDUAL
        by_metric = {relative_key(f): f for f in contributions}
        sector_gap = by_metric.get(SECTOR_RESIDUAL)
        link_gap = by_metric.get('relative_sector_gap')
        if sector_gap and link_gap:
            left, right = st.columns(2)
            left.metric('行业重构与组合账本差额', display(sector_gap))
            right.metric('多期链接对账差额', display(link_gap))
            st.caption('左侧衡量行业输入未解释的净收益。右侧检查分项加总，已计入左侧差额。右侧为零也可能有未解释收益。')
        if contributions:
            st.dataframe([{'归因项目':f['label'],'结果':display(f),'截至':f['as_of'],'输入口径':f.get('input_timing','')} for f in contributions],hide_index=True,width='stretch')
        if not scope['account']:
            st.caption('选择单因子账户可查看个股正负贡献和期末最大单股权重。')
    else:
        st.caption('本视图只提供信号与结算计数，尚不能分解前向收益。')
    panel = st.container(border=True)
    panel.markdown('**问股智能体 · 历史业绩归因**' if historical else '**前向账户解读**')
    panel.caption('按当前账户、估值区间和基准核对收益来源。每条结论可展开查看账本事实。' if historical
                  else '模型只解释当前前向记录，生成内容待复核。')
    deep = False
    insufficient = False
    if 'diagnosis' in report:
        mode = panel.radio('研究方式',['本地账本','模型快速解读','模型深度研究'],horizontal=True,key=key+'_research_mode')
        deep = mode=='模型深度研究'
        use_model = mode!='本地账本'
        if deep:
            from attribution_research import batch_analysis
            insufficient = batch_analysis(report['diagnosis']['targets'])['groups']<2
            if insufficient:
                panel.warning('四个期限的共同样本不足两批，无法做逐批剔除，暂不调用模型。')
            panel.write('点击后最多发起 3 轮模型对话，可能产生费用。发送当前因子、公式、归因摘要和分批统计。'
                        '逐笔记录、原始公告及本地路径留在本机。')
            with panel.expander('查看研究步骤和可用工具'):
                from attribution_research import TOOLS
                st.write('先让模型给出两种可能的解释和各自预期的结果。程序从已有账本计算，模型看完结果后换一个条件寻找反例，最后引用一条证据说明判断。')
                st.write('每次只读当前报告，不操作交易账户。研究不会改变选股规则。')
                for method in TOOLS.values():
                    st.write('• '+method+'。')
        elif not use_model:
            panel.caption('直接使用本地账本和逐批统计，不调用外部模型。')
    else:
        use_model = (panel.checkbox('使用 AI 选择归因重点', value=False, key=key+'_use_model')
                     if historical else True)
    if 'replay_context' in report and use_model and not deep:
        total = report['replay_context']['total_fills']
        if 'diagnosis' in report:
            panel.caption('同时发送目标排名、持仓与风格对照、公告编号、分类及时间关系。公告原文和本地路径保留在本机。')
        panel.caption(f'上方解读由本地账本生成。勾选后点击归因，将向所选模型发送公式、个股贡献、每日行情摘要与 {min(total,500)}/{total} 笔成交'
                      '（超过 500 笔时取首尾各 250 笔）。模型选择待验证的经济假设并排列重点，数字与文字由程序核对填入。')
    settings = None
    if use_model:
        try:
            settings = choose_model(panel, configured_settings(project), key)
        except (OSError, ValueError, KeyError) as exc:
            panel.caption(str(exc))
    cache_key = key + '_commentary_v2'
    cached = st.session_state.get(cache_key)
    if cached and (cached['source_report_sha256'] != report['report_sha256'] or
                   bool(cached.get('research')) != deep or
                   (use_model and settings and cached.get('requested_model')!=settings['model']) or
                   (historical and (cached.get('task_kind') != 'performance_attribution'
                    or (cached.get('engine') == 'model') != use_model))):
        st.session_state.pop(cache_key, None)
        cached = None
    label = ('开始深度研究' if deep else '请问股智能体归因') if not cached else '重新运行业绩归因'
    if panel.button(label if historical else '生成前向账户解读', type='primary', key=key + '_generate', disabled=insufficient or (use_model and settings is None)):
        # Clear an old answer first so a failed replacement cannot masquerade as new.
        st.session_state.pop(cache_key, None)
        cached = None
        try:
            from certalpha.task_llm import client
            with st.spinner('正在根据本份报告整理解释…'):
                if deep:
                    from review import research_client
                    bound = research_client(settings)
                    with st.status('问股正在研究本期收益来源',expanded=True) as status:
                        cached = inquire_attribution(report,bound,deep=True,progress=status.write)
                        status.update(label='已完成两项假设检验和一项反证检验',state='complete')
                else:
                    bound = (client(settings, 'stock_inquiry_attribution' if historical else 'decision_review',
                                    max_retries=1, timeout_s=45, max_tokens=1200) if use_model else None)
                    cached = inquire_attribution(report, bound) if historical else generate_commentary(report, bound)
            st.session_state[cache_key] = cached
            try:
                save(project / 'certalpha_runs/simulation_dashboard/reviews.sqlite3', {**report, 'model_commentary': cached})
                st.success('本次解释与对应事实已保存，可在“已保存报告与后续变化”中回读。')
            except (OSError, ValueError, sqlite3.Error) as exc:
                st.warning('AI 解释已生成，但归档未成功，请下载保留后重试。' + str(exc))
        except ValueError:
            st.error('解读未通过报告、结构或引用检查。已核对事实仍可查看和下载，可重新生成解释。')
        except Exception:
            st.error('AI 模型请求未完成，请检查连接与模型设置。已核对事实仍可查看和下载。')
    if cached:
        report = {**report, 'model_commentary': cached}
        if cached.get('subagent'):
            st.caption('问股智能体 · 历史业绩归因 · 任务 ' + cached['subagent']['taskId'][:12])
        if cached.get('engine') == 'ledger_rules':
            st.caption('账本规则解读 · 待复核 · ' + cached['generated_at_utc'])
        else:
            st.caption('AI 解释待复核 · 请求模型 ' + cached['requested_model'] + ' · 返回型号 '
                   + (cached['model'] or '服务未回传') + ' · ' + cached['generated_at_utc'])
        if cached.get('research'):
            from research_ui import render_investigation
            render_investigation(report,key+'_active')
            st.markdown('**原始账本解读（由程序生成）**')
        labels = {f['id']: f['label'] for f in report['facts']}
        by_id = {f['id']: f for f in report['facts']}
        for index, note in enumerate(cached['notes']):
            st.text(note['text'])
            st.caption('对应事实：' + '、'.join(labels[ident] for ident in note['fact_ids']))
            with st.expander('查看本段解释引用的事实'):
                st.dataframe([{'事实': by_id[ident]['label'], '结果': display(by_id[ident]), '截至日期': by_id[ident]['as_of']}
                              for ident in note['fact_ids']], hide_index=True, width='stretch')
    st.markdown('**核对与导出**')
    evidence_col, scope_col = st.columns(2)
    with evidence_col:
        source_panel(report, project, key)
    with scope_col.expander('查看来源、版本与报告范围'):
        st.json(report['scope'])
        st.dataframe([{k:v for k,v in e.items() if k != 'csv_inputs'} for e in report['evidence']], hide_index=True, width='stretch', key=key + '_evidence')
        if report.get('latest_audit'):
            st.json(report['latest_audit'])
        st.code(report['report_sha256'], language=None)
        st.caption('报告指纹绑定程序事实、范围和版本；AI 解释引用此指纹，仍需人工核对语义。')
    actions = st.container(horizontal=True, gap="small")
    actions.download_button('下载复盘报告', markdown(report).encode('utf-8'), file_name=key + '.md',
                         mime='text/markdown', key=key + '_md')
    actions.download_button('下载结构化事实与证据', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'),
                          file_name=key + '.json', mime='application/json', key=key + '_json')
    if actions.button('保存本份复盘', key=key + '_save'):
        try:
            ident, created = save(project / 'certalpha_runs/simulation_dashboard/reviews.sqlite3', report)
            st.success(('已保存本份复盘。' if created else '相同内容已经保存，未重复登记。') + ' 记录 ' + ident[:12])
        except (OSError, ValueError, sqlite3.Error) as exc:
            st.error('报告保存失败，当前内容仍可下载。' + str(exc))
    history_panel(report, project, key)
