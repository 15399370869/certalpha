import {useState} from 'react'
import {ChevronRight, Download} from 'lucide-react'
import type {Row, Study, Jump} from './AutoResearch'
import './research-log.css'

type Receipt = {state:string;model?:string;returned?:string;tokens?:number;http?:number;error?:string;duration_ms?:number}
export type Trace = {attempt?:string;proposal?:string;result?:string;requested?:boolean;available?:number;reserve?:string
  eligible_edits?:string[];queue_ms?:number;evaluation_ms?:number
  invalid?:string;phase?:string;error?:string;status?:string;formula_hash?:string;diagnostic_digest?:string;menu_digest?:string
  total_ms?:number;result_ms?:number;proposal_ms?:number;receipt?:Receipt}
export type LogProtocol = {panel?:string;files?:number;top?:number;holding?:number;warmup?:number;timing?:string;buy?:number;sell?:number;gate?:{min_pairs?:number;min_coverage?:number;min_net_gain?:number;max_ic_loss?:number}}
type Event = NonNullable<Study['activity']>[number]
type Item = {id:string;task:string;row?:Row;events:Event[]}
const names:Record<string,string>={RUN:'登记研究',ATTEMPT:'列出候选',PROPOSAL:'登记提案',RESULT:'记录结果',SELECTION:'选定版本',FREEZE:'锁定版本',AUDIT:'历史复核',ABORT:'中止研究',END:'写入结束记录'}
const verdict:Record<string,string>={baseline:'初始基线',keep:'保留',discard:'淘汰',insufficient:'证据不足',failed:'失败',unchanged:'沿用基线'}
const receiptNames:Record<string,string>={matched:'模型匹配',mismatch:'模型不匹配',failed:'请求失败',pending:'缺少结束回执',unmatched:'回执关联冲突'}
const causality:Record<string,string>={development_thresholds_met:'通过开发筛选',net_gain_below_minimum:'净增量未达标',ic_guard_failed:'单式 IC 未达标',composite_ic_guard_failed:'合成 IC 未达标',different_ic_dates:'IC 日期没有对齐',too_few_common_observations:'共同样本不足',no_directed_edit:'缺少可用修改',invalid_json:'提案格式错误',transport_failed:'模型请求失败',no_child_retained:'没有子式获保留',model_mismatch:'模型身份未核实',invalid_option_id:'模型选择的编号无效'}
const clock = new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Shanghai',hour12:false,month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'})
const time=(s?:string|null)=>s&&Number.isFinite(Date.parse(s))?clock.format(new Date(s)):'时间未记录'
const ms=(v?:number)=>v==null?'未记录':v<1000?v+' ms':(v/1000).toFixed(2)+' 秒'
const number=(v?:number|null)=>v==null?'—':v.toFixed(5)
const bp=(v?:number|null)=>v==null?'—':(v*10000).toFixed(2)+' bp'
const cause=(v?:string)=>v?(causality[v]||v):'原因未记录'
const httpLabel=(http?:number)=>http==null?'':'HTTP '+http+(http===429?' 请求受限':http===502?' 网关错误':'')
const origin=(r:Row)=>r.id.endsWith('/0')?'初始公式':r.origin==='reserve'?'备用规则':r.origin==='model'?'模型选择':r.origin==='rule'?'预设规则':r.trace?.requested?'计划请求模型':'来源未记录'
const code=(c:Row['code'])=>c?[c.expression,'条件 '+c.condition,c.modifier,'变换 '+c.curve].filter(Boolean).join(' · '):'未记录'
function group(s:Study){
  const byId=new Map<string,Item>()
  for(const row of s.rows)byId.set(row.id,{id:row.id,task:row.id.split('/')[0],row,events:[]})
  for(const e of s.activity||[]){
    const id=e.row || (e.task && s.selected[e.task]?.candidate)
    const item=id && byId.get(id)
    if(item)item.events.push(e)
    else byId.set('#'+e.seq,{id:'#'+e.seq,task:e.task||'',events:[e]})
  }
  return Array.from(byId.values()).reverse().sort((a,b)=>(b.events.at(-1)?.seq??-1)-(a.events.at(-1)?.seq??-1))
}

function Checks({row,gate,single}:{row:Row;gate:LogProtocol['gate'];single:boolean}){
  const d=row.decision
  if(!d || !gate || d.status==='baseline'||d.status==='failed')return null
  const min=gate.min_net_gain, loss=gate.max_ic_loss
  const pairs=d.n_scheduled!=null&&gate.min_coverage!=null&&gate.min_pairs!=null?Math.max(gate.min_pairs,Math.ceil(gate.min_coverage*d.n_scheduled)):null
  const lines:[string,string,string,boolean|undefined][]=[
    ['共同周期',(d.n_pairs??'—')+' / '+(d.n_scheduled??'—'),pairs==null?'—':'至少 '+pairs,d.n_pairs!=null&&pairs!=null?d.n_pairs>=pairs:undefined],
    ...(['parent','root'] as const).map((k):[string,string,string,boolean|undefined]=>{
      const v=d[k+'_net_delta' as 'parent_net_delta'|'root_net_delta']
      return [k==='parent'?'较父版净增量':'较基线净增量',bp(v),min==null?'—':'≥ '+bp(min),v!=null&&min!=null?v>=min:undefined]
    }),
  ]
  for(const [title,value,parent,base,count] of [
    ['单式',d.child_ic,d.parent_ic_delta,d.root_ic_delta,d.n_ic],
    ['合成',d.composite_child_ic,d.composite_parent_ic_delta,d.composite_root_ic_delta,d.composite_n_ic]
  ] as const){
    if(single&&title==='合成')continue
    lines.push([title+' IC 样本',String(count??'—'),gate.min_pairs==null?'—':'至少 '+gate.min_pairs,count!=null&&gate.min_pairs!=null?count>=gate.min_pairs:undefined])
    lines.push([title+' IC',number(value),'> 0',value!=null?value>0:undefined])
    const v=parent!=null&&base!=null?Math.min(parent,base):null
    lines.push([title+' IC 较父版 / 基线',number(parent)+' / '+number(base),loss==null?'—':'均 ≥ '+number(-loss),v!=null&&loss!=null?v>=-loss:undefined])
  }
  return <div className="rl-checks"><b>开发门槛对照</b><small>每五日平均净增量，1 bp 为 0.01 个百分点。仅对照已有数值，最终决定以原始记录为准。</small>
    {lines.map(([title,value,limit,ok])=><div key={title}><span>{title}</span><span>{value}</span><span>{limit}</span>
      <strong data-pass={ok}>{ok===undefined?'缺记录':ok?'达到':'未达到'}</strong></div>)}</div>
}

function RoundRecord({row:r,study:s,parent}:{row:Row;study:Study;parent?:Row}){
  const t=r.trace, receipt=t?.receipt,d=r.decision, trade=r.diagnostics?.trading
  const choices=t?.eligible_edits??r.choices
  const evidence=Object.entries(r.contract?.evidence||{})
  const frozen=s.selected[r.id.split('/')[0]]
  const audit=frozen?.candidate===r.id?frozen.audit:undefined
  return <>
    <div className="rl-grid"><div><b>修改依据</b>
      <p>{r.hypothesis||('prediction' in r && typeof r.prediction==='string' && r.prediction)||(r.id.endsWith('/0')?'建立比较基线':'没有记录有效假说')}</p>
      {r.contract?.anomaly&&<p>诊断发现　{r.contract.anomaly}</p>}
      {r.source&&<p>诊断来自　{r.source}</p>}
      {evidence.map(([k,v])=><small key={k}>{k}　{typeof v==='number'?number(v):v&&typeof v==='object'?number(v.mean)+(v.days!=null?' · '+v.days+' 天':''):'未记录'}</small>)}
      {!r.id.endsWith('/0')&&<p>可选修改　{t?.available??choices?.length??'未记录'}　{r.option_id!=null&&'选中第 '+r.option_id+' 项'}</p>}
      {!!choices?.length&&<ol>{choices.map((x,i)=><li key={i} className={x===r.edit?'rl-choice':''}>{x}{x===r.edit?' · 已采用':''}</li>)}</ol>}
      {!choices?.length&&!!t?.available&&<small>本轮只保存了候选数量，未记录可展开的清单。</small>}
      {t?.reserve&&<p>预留备选　{t.reserve}</p>}
      {r.parent&&<p>父版 {r.parent}<code>{code(parent?.code)}</code></p>}
      <p>{r.parent?'本轮实际公式':'公式'}<code>{code(r.code)}</code></p>
      {r.contract?.falsifier&&<p>判定条件　{r.contract.falsifier}</p>}
    </div><div><b>调用与耗时</b>
      <p>{origin(r)} · {receipt?receiptNames[receipt.state]:t?.requested?'计划请求模型，缺少可关联回执':t?.requested===false?'本轮未安排模型请求':'未记录模型请求'}</p>
      {receipt&&<><p>请求模型　{receipt.model||'未记录'}<br/>返回模型　{receipt.returned||'未记录'}</p>
      <p>请求耗时 {ms(receipt.duration_ms)} · 用量 {receipt.tokens==null?'未记录':receipt.tokens+' tokens'}{receipt.http!=null&&' · '+httpLabel(receipt.http)}</p></>}
      {(r.model_error||receipt?.error)&&<p className="rl-warn">模型异常　{cause(r.model_error||receipt?.error)}</p>}
      <p>提案准备 {ms(t?.proposal_ms)}<br/>提案至结果 {ms(t?.result_ms)}<br/>本轮合计 {ms(t?.total_ms)}</p>
      {t?.evaluation_ms!=null&&<p>其中排队 {ms(t.queue_ms)} · 回测计算 {ms(t.evaluation_ms)}</p>}
      <small>按本轮账本时间计算，包含排队及写入等待。模型耗时单独取自回执。</small>
      <b>开发阶段结果</b>
      <p>{d?verdict[d.status]||d.status:'尚无结果'}{d&&d.status!=='baseline'?' · '+cause(d.reason):''}</p>
      {t?.phase&&<p className="rl-warn">异常阶段　{t.phase==='proposal'?'生成提案':t.phase==='evaluation'?'回测计算':t.phase} · {t.error||t.invalid||'未记录'}</p>}
      {trade&&<p>平均净收益 {bp(trade.net)} · 平均费用 {bp(trade.mean_fee)}<br/>买入受阻 {trade.blocked_entries} 次 · 退出缺失 {trade.missing_exits} 期</p>}
      {r.incumbent&&<p>当前对照版　{r.incumbent} {d?.incumbent_check&&cause(d.incumbent_check.reason)}</p>}
      {frozen?.candidate===r.id&&<p>分支选定本轮 · {frozen.stop_label||frozen.stop||'停止原因未记录'}</p>}
      {audit&&<p>历史复核　{verdict[audit.status]||audit.status} · 较基线 {bp(audit.root_net_delta)} · {cause(audit.reason)}</p>}
    </div></div>
    <Checks row={r} gate={s.trace_protocol?.gate} single={s.contract_version==='v2.13'}/>
  </>
}

function download(s:Study,items:Item[],parents:Map<string,Row>){
  const records=items.map(({events,row:r,id,task})=>({
    id,task,events:events.map(({kind,at,seq,digest,error})=>({kind,at,seq,digest,error})),
    ...(r && {parent:r.parent,source:r.source,origin:r.origin,edit:r.edit,option:r.option_id,choices:r.choices,
      before:code(r.parent?parents.get(r.parent)?.code:undefined),after:code(r.code),trace:r.trace,model_error:r.model_error,
      decision:r.decision,trading:r.diagnostics?.trading,selection:s.selected[task]?.candidate===id?s.selected[task]:undefined})
  }))
  const json=JSON.stringify({schema:'research-log/v1',run:s.id,verified:s.verified,state:s.state,scope:'filtered',
    search:s.search,audit:s.audit_dates,protocol:s.trace_protocol,records},(k,v)=>{
      if(/prompt|endpoint|authorization|api.?key|secret|password|raw|payload|response|headers|message|url|path/i.test(k))return undefined
      if(typeof v==='string'&&/https?:\/\/|[a-z]:[\\/]|bearer\s|sk-[\w-]+|api.?key\s*[:=]|@|[\\/](?:home|users|tmp)\//i.test(v))return '[已脱敏]'
      return v
    },2)
  const url=URL.createObjectURL(new Blob([json],{type:'application/json'}))
  const link=document.createElement('a')
  link.href=url;link.download=s.id+'-log.json';link.click()
  window.setTimeout(()=>URL.revokeObjectURL(url),2000)
}

export function ResearchLog({s,jump,describe,edit}:{s:Study;jump:Jump;describe:(task:string)=>string;edit:(row:Row)=>string}){
  const [branch,setBranch]=useState(''), [filter,setFilter]=useState(''), [query,setQuery]=useState('')
  const [limit,setLimit]=useState(12)
  const parents=new Map(s.rows.map(r=>[r.id,r]))
  const all=group(s)
  const shown=all.filter(({task,row:r,events,id})=>{
    if(branch && branch!==task)return false
    if(filter==='missing'&&(!r||r.decision))return false
    if(filter==='error'&&!(events.some(e=>e.kind==='ABORT')||r?.decision?.status==='failed'||r?.model_error||
        (r?.trace?.receipt&&['failed','mismatch','unmatched'].includes(r.trace.receipt.state))))return false
    if(filter==='model'&&!r?.trace?.requested&&!r?.trace?.receipt&&r?.origin!=='model')return false
    if(filter==='reserve'&&r?.origin!=='reserve')return false
    if(filter==='audit'&&!events.some(e=>e.kind==='AUDIT'))return false
    if(['keep','discard','insufficient'].includes(filter)&&r?.decision?.status!==filter)return false
    const text=[id,r?.edit,r?.hypothesis,r?.code?.expression,r?.decision?.reason,r?.model_error,r?.trace?.error,
      r?.trace?.receipt?.error,httpLabel(r?.trace?.receipt?.http),r?.trace?.receipt?.model,r?.trace?.receipt?.returned,
      r&&code(r.code),r&&cause(r.decision?.reason),task&&describe(task),...events.map(e=>names[e.kind])].join(' ')
    return text.toLowerCase().includes(query.trim().toLowerCase())
  })
  const meta=s.trace_protocol
  const missing=s.rows.filter(r=>!r.decision).length
  return <div className="rl-log" aria-label="自主研究日志">
    <div className="rl-top"><h3>研究日志</h3><span>{s.rows.length} 个版本 · {s.activity?.length??0} 条事件 · {missing} 个版本待回执</span>
      <button type="button" disabled={!shown.length} onClick={()=>download(s,shown,parents)}><Download size={15}/>导出筛选结果</button></div>
    <p>数据 {meta?.panel||'未记录'}　探索 {s.search?.join(' 至 ')||'未记录'}　历史复核 {s.audit_dates?.join(' 至 ')||'未记录'}</p>
    {meta&&<small>协议 {s.contract_version||'未记录'} · 预热 {meta.warmup??'—'} 天 · Top {meta.top??'—'} · 持有 {meta.holding??'—'} 天 · {meta.timing==='next_open'?'下个交易日开盘':meta.timing||'执行时间未记录'} · 买入费率 {bp(meta.buy)} / 卖出费率 {bp(meta.sell)}</small>}
    <div className="rl-filters">
      <input type="search" aria-label="搜索研究日志" placeholder="搜索公式、轮次编号、异常原因" value={query} onChange={e=>{setQuery(e.target.value);setLimit(12)}}/>
      <select aria-label="日志分支" value={branch} onChange={e=>{setBranch(e.target.value);setLimit(12)}}>
        <option value="">全部分支</option>{s.tasks.map(t=><option key={t} value={t}>{describe(t)}</option>)}
      </select>
      <select aria-label="日志类别" value={filter} onChange={e=>{setFilter(e.target.value);setLimit(12)}}>
        {Object.entries({'':'全部记录',keep:'开发保留',discard:'开发淘汰',insufficient:'开发证据不足',error:'异常记录',missing:'尚无结果',model:'模型请求',reserve:'备用规则',audit:'历史复核'}).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select>
    </div>
    <small>已筛选 {shown.length} / {all.length} 项 · 按最近写入倒序 · 北京时间 · 点击展开</small>
    <div className="rl-list">
    {shown.slice(0,limit).map(({row:r,events,task,id})=>{
      const last=events.at(-1), d=r?.decision, audit=last?.kind==='AUDIT'?s.selected[task]?.audit:undefined
      const receipt=r?.trace?.receipt
      const issue=receipt && receipt.state!=='matched' ? ' · '+receiptNames[receipt.state]+(receipt.http!=null?' · '+httpLabel(receipt.http):'') : ''
      const decision=audit||d
      const status=decision?.status
      return <details key={id} className="rl-entry">
        <summary><ChevronRight size={16}/><time>{time(last?.at)}</time>
          <span><strong>{r?describe(task)+' · 第 '+id.split('/')[1]+' 轮':names[last?.kind||'']||'其他记录'}</strong>
            <small>{r?(r.edit?edit(r):origin(r))+(audit?' · 历史复核':last?.kind==='SELECTION'?' · 选定版本':'')+(decision?.reason?' · '+cause(decision.reason):'')+issue:last?.error}</small></span>
          <span className="rl-outcome" data-status={status}>{audit&&d?'开发'+(verdict[d.status]||d.status):status?verdict[status]||status:r?'尚无结果':'任务事件'}
            {audit&&d&&<small>复核{verdict[audit.status]||audit.status}</small>}
            {!audit&&d?.parent_net_delta!=null&&<small>较父版 {bp(d.parent_net_delta)}</small>}</span>
        </summary>
        <div className="rl-body">
          {r&&<div className="rl-top"><code>{id}</code><button onClick={()=>jump(task,id)}>定位到逐轮决策</button></div>}
          <div className="rl-events">{events.map(e=><div key={e.seq} title={e.digest}><small>#{e.seq}　{time(e.at)}</small>{names[e.kind]||e.kind} {e.error}</div>)}</div>
          {!events.length&&<p>旧版记录未提供事件时间。</p>}
          {r?<RoundRecord row={r} study={s} parent={parents.get(r.parent||'')}/>:<p>研究编号 {s.id} · {s.tasks.length} 条分支 · 每分支预算 {s.budget} · {s.verified?'账本核验通过':'尚无核验结论'}</p>}
          <small>事件摘要　{last?.digest||'未记录'}</small>
        </div>
      </details>
    })}
    </div>
    {!shown.length&&<p>{all.length?'没有符合筛选条件的记录。':'尚无可显示的账本事件。'}</p>}
    {shown.length>limit&&<button className="rg-link" onClick={()=>setLimit(limit+30)}>再显示 {Math.min(30,shown.length-limit)} 项</button>}
    <small>导出包含全部筛选结果的 JSON，省略原始提示词、模型原文和连接配置。空值表示没有可核对的记录。</small>
  </div>
}
