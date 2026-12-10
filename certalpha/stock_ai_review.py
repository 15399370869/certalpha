"""Single-model interpretation of an immutable daily observation; no raw bars leave the workspace."""
import json
import re

from .observation_refs import read, resolve
from .task_llm import client

SYSTEM = """你是证券研究助手。输入是匿名观测，每项有 id。请只根据这些数据写三段简明中文：近期走势、风险与分歧、下一步观察建议。区分财报期和行情日。指出哪些观察会支持或削弱判断。禁止补造行情、新闻、行业、估值和交易建议。建议必须可核查。只输出 JSON 对象 {"items":[{"text":"...","refs":["E1"]}, ...]}，严格三条，每条 1-3 个有效引用。避免泛泛重复；数字可直接由界面引用显示。"""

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
        for p in parts:
            if not isinstance(p,dict) or not isinstance(p['text'],str) or not 0<len(p['text'].strip())<=1200 or not isinstance(p['refs'],list) or not 1<=len(p['refs'])<=len(facts) or any(k not in facts for k in p['refs']): raise ValueError()
    except (ValueError,TypeError,KeyError) as e: raise ValueError('模型回复缺少可核对的数据引用，本次未展示。') from e
    return {'items':[{'text':p['text'],'evidence':[facts[k] for k in p['refs']]} for p in parts],
            'model':model.last_model or model.model,'taskId':model.task['task_id'],'snapshotSha256':refs[0]['snapshotSha256']}

