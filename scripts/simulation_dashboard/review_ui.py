"""Readable decision reports backed by program facts and optional model explanations."""
import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

from review import configured_settings, display, generate_commentary, inquire_attribution, markdown
from review_sources import allowed_roots, read_bound
from review_store import compare, observation_day, records, save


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
        from attribution_archive import active_index_archive, index_returns, opening_sectors
        files, source, name = {}, None, ''
        mode = st.radio('基准来源', ['未指定','已登记指数行情','手工上传'], horizontal=True, key=prefix+'_mode')
        if mode == '已登记指数行情':
            try:
                run, manifest, indices = active_index_archive(project)
                code = st.selectbox('选择比较指数', list(indices), format_func=lambda k: indices[k]+' '+k, key=prefix+'_index')
                csv_bytes, source = index_returns(run, manifest, code, list(data['equity_history']), data['signal_day'])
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
                + ' · ' + ('问股智能体归因' if (body.get('model_commentary') or {}).get('subagent') else '含 AI 解读' if body.get('model_commentary') else '事实报告') + ' · ' + entry['id'][:6])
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
        with st.expander('阅读当时保存的完整报告'):
            st.markdown(markdown(stored))
        if stored.get('model_commentary'):
            st.caption('本份 AI 解读仍待复核，以下引用来自当时保存的事实。')
        source_panel(stored, project, key + '_saved')
        st.download_button('下载选中报告 JSON', json.dumps(stored, ensure_ascii=False, indent=2).encode('utf-8'),
                           file_name='saved_review_' + ident[:12] + '.json', mime='application/json', key=key + '_saved_json')


def render_review(report, project, key):
    st.subheader(report['title'])
    st.caption('账本事实与程序判定自动整理；AI 补充解释单独标记并绑定事实。')
    if report['state'] in ('ATTENTION_REQUIRED', 'NO_SEALED_SIGNAL'):
        st.warning(report['state_label'] + '。' + report['conclusion'])
    else:
        st.info(report['state_label'] + '。' + report['conclusion'])
    st.caption('报告类型：' + ('历史模拟回放' if report['kind'] == 'historical_replay' else '冻结前向账户')
               + ' · 因子有效性待评价 · 正式 ΔU 待评价')
    facts, risk = st.columns([1.5, 1], gap='large')
    with facts:
        st.markdown('**已核对事实**')
        st.dataframe([{'事实': f['label'], '结果': display(f), '截至日期': f['as_of'], '输入口径': f.get('input_timing','')}
                      for f in report['facts']], hide_index=True, width='stretch', key=key + '_facts')
    with risk:
        st.markdown('**风险与限制**')
        for text in report['risks']:
            st.write('• ' + text)
    if report.get('unfilled_reasons'):
        st.markdown('**未完全成交的原因**')
        st.dataframe([{'原因': reason, '订单数': count} for reason, count in report['unfilled_reasons'].items()],
                     hide_index=True, width='stretch', key=key + '_reasons')
    st.markdown('**下一步按什么条件处理**')
    for i, text in enumerate(report['next_conditions'], 1):
        st.write(f'{i}. {text}')
    st.divider()
    historical = report['kind'] == 'historical_replay'
    st.subheader('历史业绩归因' if historical else '前向账户归因资料')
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
    use_model = (panel.checkbox('使用当前模型补充表述', value=False, key=key+'_use_model')
                 if historical else True)
    settings = None
    if use_model:
        try:
            settings = configured_settings(project)
            panel.caption('当前模型：' + settings['model'])
        except (OSError, ValueError, KeyError) as exc:
            panel.caption(str(exc))
    cache_key = key + '_commentary_v2'
    cached = st.session_state.get(cache_key)
    if cached and (cached['source_report_sha256'] != report['report_sha256'] or
                   (historical and (cached.get('task_kind') != 'performance_attribution'
                    or (cached.get('engine') == 'model') != use_model))):
        st.session_state.pop(cache_key, None)
        cached = None
    if panel.button(('请问股智能体归因' if not cached else '重新运行业绩归因') if historical else '生成前向账户解读', type='primary', key=key + '_generate', disabled=use_model and settings is None):
        # Clear an old answer first so a failed replacement cannot masquerade as new.
        st.session_state.pop(cache_key, None)
        cached = None
        try:
            from certalpha.task_llm import client
            with st.spinner('正在根据本份报告整理解释…'):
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
        labels = {f['id']: f['label'] for f in report['facts']}
        by_id = {f['id']: f for f in report['facts']}
        for index, note in enumerate(cached['notes']):
            st.write(note['text'])
            st.caption('对应事实：' + '、'.join(labels[ident] + ' ' + display(by_id[ident]) for ident in note['fact_ids'][:4]))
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
