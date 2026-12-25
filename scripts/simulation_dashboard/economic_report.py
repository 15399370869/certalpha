"""Standalone, no-network reading copy of a verified historical review."""
from html import escape

import economic_views as v
import economic_controls as controls_api
from economic_audit import EXCHANGE,FLAGS,audit
from economic_inputs import digest
from economic_study import verify

CSS="""
:root{--text:#183832;--muted:#516961;--line:#d5e1db;--green:#11634f;--mint:#f0f7f3;--sand:#f9f3e9;--paper:#fff;--canvas:#f5f7f5;--gold:#9a552c}
*{box-sizing:border-box}html{scroll-padding-top:80px}body{margin:0;background:var(--canvas);color:var(--text);font:15px/1.75 "Microsoft YaHei UI","PingFang SC",sans-serif}
main,nav>div,header>div{max-width:1140px;margin:auto;padding:0 26px}
header{background:#0a4139;color:#fff;padding:32px 0 26px}
.kicker{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap;color:#bbdfd4;font-size:14px}
.kicker b{font-size:21px;color:#fff;letter-spacing:.01em}
h1{font-size:clamp(24px,3vw,34px);line-height:1.38;margin:23px 0 8px;font-weight:650;letter-spacing:-.02em}
.sub{color:#cfe3da;font-size:15px;overflow-wrap:anywhere}
nav{background:var(--paper);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}
nav>div{display:flex;align-items:center;gap:24px;overflow-x:auto;white-space:nowrap}
a{color:var(--green);text-underline-offset:3px}nav a{display:block;color:var(--muted);font-weight:600;padding:14px 0 11px;border-bottom:3px solid transparent;text-decoration:none}
nav a:hover,nav a:focus,nav a.on{color:var(--green);border-color:var(--green)}
main{margin:24px auto 52px}article,section{background:var(--paper);padding:24px 28px;border:1px solid var(--line);border-radius:14px;margin:18px 0}
h2,h3,h4,p{margin:0 0 12px}h2{font-size:21px;line-height:1.45}h3{font-size:17px;line-height:1.5;margin-top:21px}
h2 span{font-size:13px;font-weight:700;background:#e2f1e9;color:#195e49;border-radius:6px;padding:5px 8px;vertical-align:middle;margin-right:12px}
.tiles,.pair{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.pair{grid-template-columns:1fr 1fr;gap:26px}
.tile{padding:16px 19px;background:var(--mint);border-radius:10px}.tile strong{display:block;font-size:24px;line-height:1.5;overflow-wrap:anywhere;margin:3px 0;color:var(--text)}
small,.muted,.tile,footer{font-size:13px;color:var(--muted)}.num,.tile,td{font-variant-numeric:tabular-nums}
p,h1,h2,h3,summary,footer,aside{overflow-wrap:anywhere}.pair>*,.tiles>*{min-width:0}
aside{padding:13px 17px;background:var(--sand);border-left:3px solid #bd8c58;margin:14px 0;border-radius:0 7px 7px 0}
.line{display:grid;grid-template-columns:120px 1fr 66px;gap:10px;align-items:center;font-size:14px;margin:6px 0}
.line b{text-align:right;font-weight:600}.track{height:10px;background:var(--mint);border-radius:4px}
.track i{display:block;background:#278069;height:100%;border-radius:4px}.track i.pos{background:#b45f3c}
.scroll{overflow:auto;max-width:100%;margin:9px 0 14px;border:1px solid var(--line);border-radius:9px}
table{width:100%;text-align:left;border-collapse:collapse;font-size:14px}th,td{padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:var(--mint);color:#255849;white-space:nowrap;font-weight:600;position:sticky;top:0}
tr:last-child td{border-bottom:none}td{min-width:62px}td:first-child{font-weight:550;white-space:nowrap}tr:hover td{background:#f5f9f7}
.small td{white-space:nowrap}.small{max-height:480px}.compare td{width:42%}.compare td:first-child{width:16%;color:var(--muted)}
details{border:1px solid var(--line);margin:12px 0;border-radius:9px;padding:0 14px}
summary{cursor:pointer;color:var(--green);font-weight:600;padding:11px 0}summary:focus-visible,a:focus-visible{outline:2px solid #42a789}
code{font:13px/1.5 Consolas,monospace;overflow-wrap:anywhere}input{max-width:100%;padding:10px;border-radius:7px;border:1px solid #9eb6ae;color:var(--text);font:inherit;width:360px;margin:3px 0}
[hidden]{display:none!important}.pill{font-size:13px;font-weight:550;white-space:nowrap;color:var(--green);background:var(--mint);border-radius:5px;padding:4px 8px}
@media(max-width:760px){main,nav>div,header>div{padding:0 13px}nav>div{gap:18px}nav a{font-size:14px}
header{padding:18px 0}article,section{padding:15px;margin:12px 0}.tiles,.pair{grid-template-columns:1fr;gap:8px}h2{font-size:19px}
.tile{padding:12px 14px;display:grid;grid-template-columns:1fr 1fr}.tile strong{font-size:21px;grid-column:2;grid-row:1/3;text-align:right;align-self:center}
.compare table{min-width:600px}th,td{padding:8px 10px}.line{grid-template-columns:106px 1fr 55px;font-size:13px}details{padding:0 9px}
}
@media print{header{background:#fff;color:#133b30}.kicker,.kicker b,.sub{color:#1a4b3f}nav,input{display:none}body{font-size:11pt;background:white}
main,section,article,header>div{margin:0;padding:8px;border:0}tr,.tile,aside,h2,h3{break-inside:avoid}h2,h3{break-after:avoid}.scroll{max-height:none;overflow:visible}th,td,.small td{white-space:normal;overflow-wrap:anywhere;font-size:9pt;padding:4px}}
"""
JS="""
const links=Array.from(document.querySelectorAll('nav a'));
function focusLink(){let hit=links[0]; for(const item of links){if(document.querySelector(item.hash).getBoundingClientRect().top<=115)hit=item}
for(const item of links)item.classList.toggle('on',item===hit)}
addEventListener('scroll',focusLink,{passive:true});focusLink();
document.querySelectorAll('input[data-filter]').forEach(input=>{
 const rows=Array.from(document.querySelectorAll('#'+input.dataset.filter+' tbody tr'));
 input.addEventListener('input',()=>{const word=input.value.trim().toLowerCase();
 for(const row of rows){row.hidden=!row.textContent.toLowerCase().includes(word)}
 input.closest('label').nextElementSibling.textContent='　共 '+rows.filter(r=>!r.hidden).length+' 条';});
});
"""


def e(x):
    return escape(str(x),quote=True)


def grid(rows,cls='',ident=''):
    if not rows:
        return '<p class="muted">没有可用的匹配记录。</p>'
    html='<div class="scroll '+cls+'" id="'+ident+'"><table><thead><tr>'
    html+=''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'
    for row in rows:
        html+='<tr>'
        for name,value in row.items():
            if name=='出处' and str(value).startswith('https://static.cninfo.com.cn/'):
                body='<a href="'+e(value)+'" target="_blank" rel="noreferrer noopener">原始公告</a>'
            else:
                body=e(value)
            html+='<td>'+body+'</td>'
        html+='</tr>'
    return html+'</tbody></table></div>'


def details(title,body):
    return '<details><summary>'+e(title)+'</summary>'+body+'</details>'


def note(text):
    return '<p class="muted">'+e(text)+'</p>'


def search(ident,title,rows):
    return ('<label>'+e(title)+' <input type="search" data-filter="'+ident+'" placeholder="输入关键词筛选"></label>'
            '<small aria-live="polite">　共 '+str(len(rows))+' 条</small>'+grid(rows,'small',ident))


def lead(bundle,reviewed):
    f={x['id']:x['value'] for x in bundle['report']['facts']}
    p=bundle['report']['diagnosis']['parts']
    cash=bundle['report']['replay_context']['initial_cash_cents']
    labels={'market':'市场共同涨跌','sector':'行业差异','selection':'同行内个股差异','execution':'交易成本','other':'其他差额'}
    c=bundle['inputs']['size_coverage']
    before,after=bundle['study']['review']['before'],reviewed['priority']
    entries=[('账户净收益',v.fmt(f['net_return'],'%'),'比较基准 '+v.fmt(f.get('relative_benchmark'),'%')),
             ('持仓市值资料完整',f"{c['complete']} / {c['days']} 天",'平均覆盖持仓金额 '+v.weight(c['mean_weight'])),
             ('复核结论',v.FOCUS[after],v.initial_text(bundle))]
    tiles=''.join(f'<div class="tile">{e(k)}<strong>{e(a)}</strong><small>{e(b)}</small></div>' for k,a,b in entries)
    bars=''
    peak=max(1,*[abs(y) for y in p.values()])
    for k,label in labels.items():
        if k not in p:
            continue
        value=p[k]
        sign='pos' if value>0 else 'neg'
        bars+=f'<div class="line num" title="{value/100:+,.2f} 元"><span>{e(label)}</span><div class="track"><i class="{sign}" style="width:{100*abs(value)/peak:.2f}%"></i></div><b>{v.fmt(value/cash)}</b></div>'
    return (f'<article id="main"><div class="tiles">{tiles}</div><div class="pair"><div><h3>损益来自哪里　<small>百分点</small></h3>{bars}</div>'
            '<div><h3>哪些解释还缺证据</h3><p>'+e(reviewed['conclusion'])+'</p></div></div>'+
            details('核对账本金额与分母',note('各项损益除以初始资金，加总为账户净收益。指数超额收益采用另一比较口径。')+grid(v.cost_bridge(bundle)))+
            note(reviewed['boundary'])+'</article>')


def html(bundle,trial=None,controls=None):
    verify(bundle)
    if controls:
        controls_api.validate(bundle,controls)
    sc=v.scope(bundle)
    study=bundle['study']
    evaluated=audit(bundle)
    inp=bundle['inputs']
    cards=study['cards']
    headings=['机制假设','风格与成交','正反证据','反方复核','因子迭代']
    def section(n,title):
        return '<section id="p'+str(n)+'"><h2><span>0'+str(n)+'</span>'+e(title)+'</h2>'
    title=sc['account'].removeprefix('qlib_alpha158_').upper()+' · 经济机制复核'
    nav=''.join(f'<a href="#p{i}">{name}</a>' for i,name in enumerate(headings,1))
    parts=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">',
        '<title>'+e(title)+'</title><style>'+CSS+'</style></head><body>',
        '<header><div><div class="kicker"><b>CertAlpha</b><span>历史业绩归因　/　'+v.MODE[bundle['engine']]+'　/　待复核</span></div>',
        '<h1>'+e(title)+'</h1><div class="sub">'+e(sc['first'])+' 至 '+e(sc['last'])+'　·　'+e(sc['benchmark'] or '无基准')+'　·　公式 '+e(sc['formula'])+'</div></div></header>',
        '<nav><div><a href="#main">核心结果</a>'+nav+'</div></nav><main>',lead(bundle,evaluated),
        section(1,'价格为何可能偏离，怎样用历史数据检验'),
        note('左右两列均为研究假设。账户数据不包含其他交易者的身份或资金来源。'),
        grid([{'研究问题':label,cards[0]['id']+'　'+cards[0]['title']:cards[0][k],
               cards[1]['id']+'　'+cards[1]['title']:cards[1][k]} for k,label in v.TOPICS],'compare')]
    if any('settlement' in f for f in evaluated['flags'].values()):
        parts.append('<aside>'+e(FLAGS['settlement'])+' <a href="'+EXCHANGE+'" target="_blank" rel="noreferrer">核对上交所交易规则</a></aside>')
    parts+=[note(v.FALSIFIER),' <h3>两项主检验与一次反例检验</h3>',grid(v.check_table(study['checks']),'small'),note(v.EXPLORE)]
    for c in study['checks']:
        parts.append(details(c['id']+'　'+c['label']+'　·　逐批查看',note(' '.join(v.REASONS[t] for t in c['issues']))+grid(v.check_detail(c),'small')))
    if evaluated['crossed']:
        parts.append(details('事后检验　同时控制排名与是否高开',note('将排名和高开分别二分，固定另一项之后对两个组间差额等权平均。仅看首日，单位为百分点。')+grid(v.crossing_rows(evaluated['crossed']),'small')))
    parts+=['</section>',section(2,'市场、行业、规模与成交分别贡献多少'),
            '<h3>每次调仓的市场环境</h3>',grid(v.market_rows(inp,controls),'small'),*[note(t) for t in v.supplement_text(controls)],
            details('比较上涨面较窄与较宽的批次',note(v.REGIME_NOTE)+grid(v.regime_rows(bundle,controls),'small')),
            '<h3>在共同名单上控制行业与流通市值</h3>',note(v.DESIGN+' 各批等权，单位为百分点。'),
            grid(v.style_rows(inp),'small'),details('使用每个持有期各自全部到期目标',grid(v.style_rows(inp,False),'small')),
            '<h3>目标名单与实际买入</h3>',note(v.EXECUTION+' 时点差和价格差以百分点计。'),grid(v.execution_rows(inp),'small'),
            '</section>',section(3,'哪些资料在信号出现时已经可见'),note(v.PIT),grid(v.retrieval_table(study)),
            grid(v.availability_rows(bundle),'small'),note(v.AVAILABILITY_NOTE),
            details('查找正反资料、证据编号及可见时间',search('clues','证据目录',v.evidence_rows(bundle))),
            details('从目标公告回查首日相对表现',grid(v.event_rows(evaluated['events']),'small'))]
    if controls and controls['groups']:
        filings=[{'信号日':g['signal'],'行业':g['sector'],'类别':g['category'],'证券代码':o['stock'],
                '首次可见（上海）':v.shanghai(o['first_seen']),'标题':o['title'],'编号':o['id'],'出处':o['url']}
                for g in controls['groups'] for o in g['issuers']]
        parts+=['<h3>同行同类披露</h3>', note(v.GROUP_NOTE),
                details('按行业与信号日核对覆盖和表现',search('groups','披露分组',v.group_rows(controls))),
                details('查找每组引用的原始公告',search('notices','逐组公告',filings))]
    parts+=['</section>',section(4,'反方指出了什么，判断有没有改变'),
            grid(v.decision_rows(bundle,evaluated)),note('初判、反方选择和修订分别留档。模型模式使用同一配置的两个独立任务，反方没有看到初判。'),
            grid(v.evaluation_rows(study)),
            details('研究范围和复核记录',grid([{'检查项':k,'内容':value} for k,value in [
                ('研究版本',study['version']),('报告指纹',study['report_sha256']),('输入指纹',study['inputs_sha256']),
                ('检索指纹',study['evidence_sha256']),('账本指纹',inp['journal_sha256']),('执行合同',sc['contract'] or '待补全'),
                ('补充检验',digest(controls) if controls else '无'),('研究指纹',digest(bundle))]],'small')),
            '</section>',section(5,'哪个已核实的问题可以交给因子迭代')]
    cost=study.get('verified_finding')
    if cost:
        parts.append('<p>'+e(f"原账本共有 {cost['fills']} 笔成交，成本 {cost['cost_cents']/100:,.2f} 元，拖累 {abs(cost['drag'])*100:.2f} 个百分点。"+cost['limit'])+'</p>')
    if trial:
        parts+=['<p>在历史沪深 300 成分中，仍每五日选 30 只，仅保留上次名单中仍在前 35 名的目标。</p>',
                note(v.LIMIT),'<aside>'+e(' '.join(v.trial_notes(trial)))+'</aside>']
        if trial.get('style'):
            x=trial['style']['rankic']['parent']
            data={'原始':x['raw'],'仅市值中性':x['size'],'仅行业中性':x['industry'],'双中性':x['joint']}
            parts+=['<h3>开发期同样本的排名相关均值</h3>',grid([{k:f'{y:+.5f}' for k,y in data.items()}]),
                    note('上表仅描述开发区间。与本次回放使用的股票池、区间和统计量不同。')]
        if 'targets' in trial:
            parts.append(details('逐次查看目标名单替换数',grid([{'信号日':r['signal'],'原名单':r['baseline'],'保留缓冲':r['augmented']}
                 for r in trial['targets']['by_date']],'small')))
        parts.append(note('本地试验编号 '+trial['trial']))
    else:
        parts.append(note('没有可配对的开发实验收据。'))
    parts+=['</section>','<footer>本地只读报告 · 完成于上海时间 '+e(v.shanghai(bundle['created_at']))+
        ' · 每项研究记忆仅作带条件的实验观察。报告不自动连接外部服务，原始公告在点击后打开。</footer>',
        '</main><script>'+JS+'</script></body></html>']
    return ''.join(parts)
