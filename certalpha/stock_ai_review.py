"""Single-model interpretation of an immutable daily observation; no raw bars leave the workspace."""
import json
import re

from .observation_refs import read, resolve
from .task_llm import client
from . import response_style

SYSTEM = response_style.FIELDS + """
你是证券研究助手。依据匿名日频收盘及财报指标选择三组相关证据，严格三条。每组选择 1–3 个不同指标编号。
第一组只选不同周期的价格变动或均线位置，优先对比短期与中期。第二组选回撤、财务分歧或风险依据。
第三组选下一次应跟踪的指标。不能单独选择行情日。由程序计算方向和填入数值。
只输出 JSON 对象 {"items":[{"refs":["E2","E3"]},{"refs":["E4"]},{"refs":["E3"]}]}，不写文字和数值。"""


def evidence(report):
    sections={s['title']:s['rows'] for s in report['sections']}
    rows=[('行情日', report['date'])]
    for k,v in sections.get('行情与区间表现',[]):
        if re.fullmatch(r'(?:1|5|20|60) 个交易观测日（[\d -]+ 至 [\d -]+）',k) and re.fullmatch(r'-?[\d,.]+%',v):
            rows.append((k,v))
    chart=report.get('chart') or []
    if len(chart)>=20:
        last=[x['close'] for x in chart[-20:]]
        rows.append(('收盘相对20日均线', '高于' if last[-1]*20>sum(last) else '低于' if last[-1]*20<sum(last) else '持平'))
    for k,v in sections.get('基本面',[])[:2]:
        m=re.search(r'同比 (-?[\d,.]+%)，披露 ([\d-]{10})',v)
        if re.fullmatch(r'[\d-]{10} (营业总收入|归母净利润)',k) and m:
            rows.append((k+'同比',m[1]+'，披露 '+m[2]))
    for k,v in sections.get('风险与数据边界',[]):
        if k=='近 60 个观测日内最大回撤' and re.fullmatch(r'-?[\d,.]+%',v):
            rows.append((k,v))
    return {f'E{i}':{'label':k,'value':v} for i,(k,v) in enumerate(rows,1)}

def _render(part, position, facts):
    # Never display a provider-written claim, even when its citation IDs exist.
    if not isinstance(part,dict) or set(part) != {"refs"}:
        raise ValueError()
    ids=part["refs"]
    if not isinstance(ids,list) or not 1<=len(ids)<=3 or len(set(ids))!=len(ids):
        raise ValueError()
    rows=[facts[key] for key in ids]
    if any(r["label"]=="行情日" for r in rows):
        raise ValueError()
    changes=[r for r in rows if "个交易观测日（" in r["label"]]
    labels="、".join(r["label"] for r in rows)
    detail="；".join(r["label"]+" "+r["value"] for r in rows)
    if position==0:
        if any(r not in changes and "均线" not in r["label"] for r in rows):
            raise ValueError()
        values=[float(r["value"].removesuffix("%").replace(",","")) for r in changes]
        conclusion="选取的区间不足以判断多周期方向。"
        if len(values)>1:
            if min(values)<0<max(values):
                conclusion="不同观察期涨跌方向相反。"
            elif min(values)>0 or max(values)<0:
                conclusion="所选观察期均上涨。" if min(values)>0 else "所选观察期均下跌。"
            else:
                conclusion="部分区间在当前显示精度下接近持平。"
        text=detail+"。"+conclusion
    elif position==1:
        if "回撤" in labels:
            caveat="收盘回撤无法反映盘中最大跌幅。"
        elif "同比" in labels:
            caveat="财报反映已披露报告期，不能单凭同比变化解释近期价格。"
        else:
            caveat="这些日线指标不足以判断资金流向或下跌原因。"
        text=detail+"。"+caveat
    else:
        watch=[]
        for r in rows:
            label=r["label"]
            if "同比" in label:
                watch.append("下次披露时核对"+label[11:]+"是否改善")
            elif "均线" in label:
                watch.append("跟踪收盘相对20日均线的位置是否改变")
            elif "回撤" in label:
                watch.append("比较下一交易日同窗口最大回撤是否扩大")
            else:
                watch.append("核对下一交易日滚动"+label.split("（")[0]+"的涨跌方向是否改变")
        text="；".join(watch)+"。"
    return {"text":text,"evidence":rows}


def interpret(root,body,settings):
    parent=body.get('parentRef')
    refs=resolve(root,[body.get('observation')],parent)
    report=read(root,refs[0]['taskId'])['snapshot'].get('report')
    if not report: raise ValueError('请选择一份日频诊断')
    facts=evidence(report)
    if not settings.get('api_key'): raise ValueError('尚未配置模型，日频图表和本地数据仍可查看。')
    model=client(settings,'stock_daily_interpretation',max_retries=1,timeout_s=100,max_tokens=3500,temperature=.25,stream=False,response_format={'type':'json_object'})
    try:
        raw=model.chat(SYSTEM,json.dumps(facts,ensure_ascii=False))
    except Exception as e:
        raise ValueError('模型未返回解读，请检查模型连接后重试。') from e
    # Retain final output only, so syntax and citation validation can be replayed offline.
    if re.fullmatch(r"[a-f0-9]{32}", model.task["task_id"]):
        log=root/"stock_analysis_responses"
        log.mkdir(parents=True,exist_ok=True)
        (log/(model.task["task_id"]+".json")).write_text(json.dumps({"content":raw,
            "snapshotSha256":refs[0]["snapshotSha256"]},ensure_ascii=False),encoding="utf8")
    try:
        parts=json.loads(re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw.strip()))['items']
        if not isinstance(parts,list) or len(parts)!=3: raise ValueError()
        items=[_render(p,i,facts) for i,p in enumerate(parts)]
    except (ValueError,TypeError,KeyError) as e: raise ValueError('模型回复缺少可核对的数据引用，本次未展示。') from e
    return {'items':items,
            'model':model.last_model or model.model,'taskId':model.task['task_id'],'snapshotSha256':refs[0]['snapshotSha256']}

