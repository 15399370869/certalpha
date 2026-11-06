from datetime import datetime
import json
from zoneinfo import ZoneInfo

import streamlit as st

from disclosures import CATEGORIES, read_records, start


@st.fragment(run_every='30s')
def decision_reports(project):
    root = project / 'certalpha_runs/decision_reports'
    today = datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()
    st.header('新增决策公告')
    st.caption('监控财报、并购重组、增减持、分红、退市与风险提示。按公告编号去重，保存首次发现时间及原文。')
    st.caption('定时查询：交易日 15:40 及次日 08:40（北京时间）。早间补查前一日及当日公告，均只执行一次。')
    latest = root / 'latest.json'
    report = json.loads(latest.read_text('utf-8')) if latest.exists() else None
    records = read_records(root)
    today_records = [r for r in records if r['published_day'] == today]
    cols = st.columns(3)
    cols[0].metric('今日已收录公告', len(today_records))
    cols[1].metric('涉及股票', len({r['stock'] for r in today_records}))
    cols[2].metric('最近扫描新增', report['new_records'] if report else '待扫描')
    if report:
        finished = datetime.fromisoformat(report['finished_at_utc']).astimezone(ZoneInfo('Asia/Shanghai'))
        st.caption('最近扫描：' + finished.strftime('%Y-%m-%d %H:%M:%S') + ' · 数据日 ' + report['day'])
        if report['status'] != 'COMPLETED':
            st.warning('最近扫描未完整完成，已收录记录不代表当日全部公告。' + report.get('error', report['status']))
        elif report['day'] != today:
            st.info('今天尚未完成扫描，下面可查阅已保存的公告。')
    else:
        st.info('尚无公告扫描记录。')
    if st.button('扫描今日新增公告', key='scan_decision_reports'):
        result = start(root, project)
        st.info({'STARTED': '已开始扫描，完成后自动刷新。', 'ALREADY_RUNNING': '扫描正在进行。',
                 'ALREADY_STARTING': '扫描已提交，请稍候。'}[result])
    selected_day = st.selectbox('公告日期', sorted({today, *(r['published_day'] for r in records)}, reverse=True))
    categories = st.multiselect('公告类型', list(CATEGORIES), default=list(CATEGORIES))
    search = st.text_input('搜索股票代码、名称或公告标题')
    rows = [{'股票代码': r['stock'], '股票名称': r['name'], '类型': '、'.join(r['categories']),
             '公告日期': r['published_day'], '首次发现': datetime.fromisoformat(r['first_seen']).astimezone(
                 ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S'), '公告标题': r['title'], '原文': r['url']}
            for r in records if r['published_day'] == selected_day and set(categories).intersection(r['categories'])
            and search.strip().casefold() in (r['stock'] + r['name'] + r['title']).casefold()]
    if rows:
        st.dataframe(rows, hide_index=True, width='stretch', column_config={'原文': st.column_config.LinkColumn(display_text='查看原文')})
    else:
        st.info('当前筛选下没有已收录的公告。')
    st.caption('来源：巨潮资讯公开公告。类别按标题关键词标记，可同时属于多个类别；计划、进展、完成或终止状态请以原文为准。')
    st.divider()
