import { afterCommit } from '../lib/afterCommit'
import { normalizeWeights } from '../lib/multifactorWeights'
import { IndexBacktest } from '../components/IndexBacktest'
import { ExpressionBacktest } from '../components/ExpressionBacktest'
import { SimulationDashboard } from '../components/SimulationDashboard'
import { useEffect, useRef, useState } from 'react'
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip } from 'recharts'
type Attempt = {at:string;action:string;detail:string}
type Row = {id:string;name:string;status:string;last_day:string;equity_cny:number;forward_days:number;last_attempt?:Attempt|null}
type Event = {day:string;mode:string;equity_cny:number;net_return:number;journal?:{positions?:Array<{date:string;instrument:string;quantity?:number;market_value_cents:number}>;trades?:Array<Record<string,unknown>>;orders?:Array<Record<string,unknown>>;daily?:Array<Record<string,unknown>>}}
type SourceBinding = {direction?:number; factor_id?:string; definition_sha256?:string}
type Detail = {version_draft?:{review:string;proposal:unknown}|null;target_to_close?:{signal_date:string;exec_date:string;stocks:{code:string;target:number;close:number}[]}|null;contract:{name:string;anchor:string;claim_boundary:string;known_limits:string[];allocation?:{mode:string;max_weight:number;industry_deviation:number}|null;research_sources?:Array<{runId:string;name:string;verdict?:string;verdict_zh?:string;metrics?:{rankic?:number|null;icir?:number|null;coverage?:number|null}}>};status:string;events:Event[];last:Event;forward_days:number;code_binding_matches:boolean;last_attempt?:Attempt|null}
type AutoState = {enabled:boolean|null;at?:string;last_run_at?:string|null;last_run_date?:string|null;results?:Array<{id?:string;name?:string;outcome?:string;advanced?:number;reason?:string}>;disabled_reason?:string|null;last_error?:string|null}
async function request<T>(path='', body?:unknown):Promise<T> {
  const r=await fetch('/api/workspace/paper-trading'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const d=await r.json(); if(!r.ok) throw new Error(d.error||'请求失败'); return d as T
}
const VIEWS = [['replay','历史回放'],['index','指数回测'],['forward','前向账户'],['expression','表达式回测']] as const
export function PaperTradingPage(){
 const [view,setView]=useState<'replay'|'index'|'forward'|'expression'>('replay')
const [rows,setRows]=useState<Row[]>([]),[id,setId]=useState(''),[detail,setDetail]=useState<Detail|null>(null),[error,setError]=useState(''),[notice,setNotice]=useState(''),[busy,setBusy]=useState(false)
 const [search,setSearch]=useState(''),[status,setStatus]=useState(''),[listOpen,setListOpen]=useState(true),[detailOpen,setDetailOpen]=useState(true)
 const selection=useRef(0)
 const labels:Record<string,string>={WAITING_DATA:'等待数据',OBSERVING:'观察中',BLOCKED_CODE_DRIFT:'代码版本变更',PAUSED:'已暂停'}
 const filtered=rows.filter(r=>(!status||r.status===status)&&[r.name,r.id].some(v=>v.toLowerCase().includes(search.trim().toLowerCase())))
 const [auto,setAuto]=useState<AutoState|null>(null)
 const [name,setName]=useState('前向观察策略'),[expr,setExpr]=useState('rank(-ts_delta(close,5)*ts_delta(volume,5))'),[universe,setUniverse]=useState('hs300'),[capital,setCapital]=useState('1000000'),[top,setTop]=useState('30'),[hold,setHold]=useState('5'),[start,setStart]=useState('2022-01-01')
 const [weightText,setWeightText]=useState('1')
 const [draftSources,setDraftSources]=useState<Array<SourceBinding & {runId:string;name:string;verdict?:string;expression?:string;metrics?:{rankic?:number|null;icir?:number|null;coverage?:number|null}}>>([])
 const [allocOn,setAllocOn]=useState(false),[allocMax,setAllocMax]=useState('0.05'),[allocDev,setAllocDev]=useState('0.05')
 const load=async()=>{const d=await request<{accounts:Row[];auto?:AutoState}>();setRows(d.accounts);setAuto(d.auto||null)}
 useEffect(()=>afterCommit(() => {void load().catch(e=>setError(String(e)))}),[])
 useEffect(()=>afterCommit(() => {
  try {
   const raw=sessionStorage.getItem('certalpha.multifactor.draft.v1'); if(!raw)return
   const d=JSON.parse(raw) as {name?:unknown;expression?:unknown;universe?:unknown;capital?:unknown;top?:unknown;hold?:unknown;start?:unknown;weights?:unknown;sources?:Array<SourceBinding & {name?:string;runId?:string;verdict?:string;expression?:string;metrics?:{rankic?:number|null;icir?:number|null;coverage?:number|null}}>}
   if(typeof d.name!=='string'||typeof d.expression!=='string'||typeof d.universe!=='string'||typeof d.capital!=='string'||typeof d.top!=='string'||typeof d.hold!=='string'||typeof d.start!=='string'||!['hs300','a500','zz1000'].includes(d.universe))throw Error('草案字段无效')
   const expressions=d.expression.split('\n').filter(x=>x.trim()); const weightValues=Array.isArray(d.weights)?d.weights.map(String):expressions.map(()=> '1'); normalizeWeights(expressions,weightValues)
   if(!Array.isArray(d.sources)||d.sources.length!==expressions.length||d.sources.some(s=>!s?.runId||!s.expression))throw Error('组合来源不完整')
   setWeightText(weightValues.join('\n'))
   setName(d.name);setExpr(d.expression);setUniverse(d.universe);setCapital(d.capital);setTop(d.top);setHold(d.hold);setStart(d.start);setView('forward')
   if(Array.isArray(d.sources))setDraftSources(d.sources.filter(s=>s&&typeof s.runId==='string').map(s=>({direction:s.direction,factor_id:s.factor_id,definition_sha256:s.definition_sha256,runId:String(s.runId),name:String(s.name||''),verdict:s.verdict,expression:s.expression,metrics:s.metrics})))
   setNotice('已带入多因子组合草案，请核对后自行冻结；冻结时将逐一核对研究来源和方向。来源：'+(Array.isArray(d.sources)?d.sources.map(x=>`${x.name || '因子'}（${x.runId || '记录待核实'}）`).join('、'):'待核实'))
   sessionStorage.removeItem('certalpha.multifactor.draft.v1')
  } catch {setError('组合草案无法读取，请返回多因子组合页重新交接。')}
 }),[])

 const select=async(key:string)=>{const token=++selection.current; setError('');setId(key);setDetail(null);setDetailOpen(true);try{const next=await request<Detail>('/'+key);if(token===selection.current)setDetail(next)}catch(e){if(token===selection.current)setError(String(e))}}
 const remove=async(r:Row)=>{if(busy||!window.confirm('删除模拟账户“'+r.name+'”（'+r.id+'）？账户将移出列表并停止推进，历史流水保留。'))return
  setBusy(true);setError('');try{await request('/'+r.id+'/remove',{confirm_id:r.id});if(id===r.id){++selection.current;setId('');setDetail(null)}setRows(prev=>prev.filter(x=>x.id!==r.id));setNotice('已删除账户“'+r.name+'”，历史流水已保留。');await load()}catch(e){setError(String(e))}finally{setBusy(false)}}
 const act=async(create:boolean)=>{setBusy(true);setError('');setNotice('');try{
  if(create){const d=await request<Detail>('',{name,universe,history_start:start,capital_cny:Number(capital),top_n:Number(top),rebalance_days:Number(hold),source_mode:draftSources.length?'research':'custom',sources:draftSources,allocation:allocOn?{mode:'constrained',max_weight:Number(allocMax),industry_deviation:Number(allocDev)}:undefined,factors:normalizeWeights(expr.split('\n').filter(x=>x.trim()),weightText.split('\n'))});setId((d as Detail & {contract:{id:string}}).contract.id);setDetail(d);setNotice('策略已冻结，等待下一个可用交易日。')}
  else{const d=await request<{advanced:number}>('/'+id+'/advance',{});setNotice(d.advanced?`已追加 ${d.advanced} 个数据日。`:'尚无新增数据，账户未产生交易。');await select(id)}await load()
 }catch(e){setError(String(e))}finally{setBusy(false)}}
 const positions=detail?.last.journal?.positions?.filter(p=>p.date===detail.last.day)||[]
 const latestCash=detail?.last.journal?.daily?.[0]?.cash_cents
 return <div className="mx-auto max-w-[1440px] space-y-5">
  <header><h1 className="text-xl font-semibold">模拟交易</h1><p className="mt-2 text-sm text-muted">查看历史回放、跟踪独立账户，核对每一笔模拟成交。</p></header>
  <div role="tablist" aria-label="模拟交易工作区" className="flex gap-6 border-b border-line" onKeyDown={event=>{
   if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return
   event.preventDefault()
   const current=VIEWS.findIndex(([key])=>key===view)
   const next=event.key==='Home'?0:event.key==='End'?VIEWS.length-1:(current+(event.key==='ArrowRight'?1:-1)+VIEWS.length)%VIEWS.length
   setView(VIEWS[next][0]);document.getElementById(`simulation-tab-${VIEWS[next][0]}`)?.focus()
  }}>
   {VIEWS.map(([key,label])=><button key={key} role="tab" id={`simulation-tab-${key}`} aria-controls={`simulation-panel-${key}`} aria-selected={view===key} tabIndex={view===key?0:-1} onClick={()=>setView(key)} className={`border-b-2 px-1 pb-3 text-sm ${view===key?'border-brand font-semibold text-brand':'border-transparent text-muted hover:text-ink'}`}>{label}</button>)}
  </div>
  <div role="tabpanel" id="simulation-panel-replay" aria-labelledby="simulation-tab-replay" hidden={view!=='replay'}><SimulationDashboard /></div>
  <div role="tabpanel" id="simulation-panel-expression" aria-labelledby="simulation-tab-expression" hidden={view!=='expression'}><ExpressionBacktest /></div>
  <div role="tabpanel" id="simulation-panel-index" aria-labelledby="simulation-tab-index" hidden={view!=='index'}><IndexBacktest /></div>
  <div role="tabpanel" id="simulation-panel-forward" aria-labelledby="simulation-tab-forward" hidden={view!=='forward'} className="space-y-5">
  {error&&<div role="alert" className="rounded-lg border border-red-500/50 p-4 text-red-300 whitespace-pre-wrap">{error}</div>}
  {notice&&<p role="status" className="text-sm text-brand">{notice}</p>}
  {auto&&<div className="space-y-1 text-xs text-muted">
   <p>收盘后自动推进：{auto.enabled===false?`未启用（${auto.disabled_reason||'服务未开调度'}）`:auto.last_run_at?`最近 ${auto.last_run_at.slice(0,19).replace('T',' ')}`:`已启用，每个交易日 ${auto.at||'15:40'} 后自动运行`}</p>
   {auto.results?.filter(r=>r.outcome!=='ADVANCED').map((r,i)=><p key={r.id||i}>· {r.name}：{r.outcome==='REJECTED'?'数据门拒绝':r.outcome==='NO_NEW_DATA'?'无新增数据':'跳过'}{r.reason?` — ${r.reason}`:''}</p>)}
   {auto.results?.some(r=>r.outcome==='ADVANCED')&&<p>· 已推进：{auto.results.filter(r=>r.outcome==='ADVANCED').map(r=>`${r.name}（+${r.advanced} 日）`).join('、')}</p>}
  </div>}
  <section className="rounded-xl border border-line bg-panel p-5 space-y-3"><h2 className="font-semibold">新建冻结策略</h2>
   <div className="grid gap-3 grid-cols-5">{[['策略名称',name,setName],['初始资金（元）',capital,setCapital],['持股数 Top-K',top,setTop],['调仓间隔（会话）',hold,setHold]].map(([label,value,setter])=><label key={String(label)} className="text-xs text-muted">{String(label)}<input className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={String(value)} onChange={e=>(setter as (s:string)=>void)(e.target.value)}/></label>)}
   <label className="text-xs text-muted">历史成员池<select className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={universe} onChange={e=>setUniverse(e.target.value)}><option value="hs300">沪深300可用数据</option><option value="a500">中证A500可用数据</option><option value="zz1000">中证1000可用数据</option></select></label></div>
   <label className="block text-xs text-muted">预热数据起始日<input type="date" className="ml-3 rounded border border-line bg-panel2 p-2 text-ink" value={start} onChange={e=>setStart(e.target.value)}/></label>
   <label className="block text-xs text-muted">因子表达式：每行一个<textarea rows={3} className="mt-1 w-full rounded border border-line bg-panel2 p-3 font-mono text-sm text-ink" value={expr} onChange={e=>setExpr(e.target.value)}/></label>
   {draftSources.some(s=>!s.expression || expr.split('\n').filter(e=>e.trim()===s.expression!.trim()).length!==1) && <p role="status">公式已变更，无法按原研究组合冻结。请恢复原公式，或切换为自定义研究。</p>}
   {draftSources.length>0 ? <div className="text-xs text-muted">
     <p>研究来源核验 · {draftSources.map(s=>s.name+'（'+(s.direction===-1?'反向':s.direction===1?'正向':'以来源为准')+'）').join('、')}</p>
     <button type="button" onClick={()=>{setDraftSources([]);setNotice('已切换为自定义研究。使用当前公式原始方向，独立反向的公式请自行加负号。')}}>切换为自定义研究并解除来源绑定</button>
   </div> : <p className="text-xs text-muted">自定义研究 · 公式未经研究准入核验</p>}
   <label className="block text-xs text-muted">因子权重：每行一个，与表达式顺序对应<textarea rows={3} className="mt-1 w-full rounded border border-line bg-panel2 p-3 font-mono text-sm text-ink" value={weightText} onChange={e=>setWeightText(e.target.value)}/></label>
   <p className="text-xs text-muted">权重必须大于零，提交时按总和归一化；修改表达式后请同时核对权重行。</p>
   <label className="flex items-center gap-2 text-xs text-muted"><input type="checkbox" checked={allocOn} onChange={e=>setAllocOn(e.target.checked)}/>启用行业/单股约束（目标权重优化，需行业分类）</label>
   {allocOn&&<div className="flex gap-3 text-xs text-muted">
     <label>单股上限<input type="number" step="0.01" min="0.005" max="0.2" value={allocMax} onChange={e=>setAllocMax(e.target.value)} className="ml-2 w-20 rounded border border-line bg-panel2 p-1 text-ink"/></label>
     <label>行业偏离<input type="number" step="0.01" min="0" max="0.2" value={allocDev} onChange={e=>setAllocDev(e.target.value)} className="ml-2 w-20 rounded border border-line bg-panel2 p-1 text-ink"/></label>
   </div>}
   <p className="text-xs text-muted">仅支持已挂载字段与受限公式；成本协议 portfolio_execution@6.0.0、参与率1%。修改策略须新建账户。此处不会修改原确证或封存合同。</p>
   <button disabled={busy} onClick={()=>void act(true)} className="rounded bg-brand px-4 py-2 text-sm text-white disabled:opacity-50">{busy?'处理中…':'冻结并开始观察'}</button>
   {busy&&<p role="status" className="text-xs text-muted">正在加载历史数据并核对冻结状态，请勿重复提交。耗时取决于股票池和预热区间。</p>}
  </section>
  <div className="grid gap-4 md:grid-cols-[260px_minmax(0,1fr)]"><aside className="space-y-2">
   <button type="button" aria-expanded={listOpen} aria-controls="paper-account-list" onClick={()=>setListOpen(!listOpen)} className="font-semibold">{listOpen?'▾':'▸'} 模拟账户（{rows.length}）</button>
   <div id="paper-account-list" hidden={!listOpen} className="space-y-2">
    <input aria-label="搜索账户名称或 ID" placeholder="搜索账户名称或 ID" value={search} onChange={e=>setSearch(e.target.value)} className="w-full rounded border border-line bg-panel p-2 text-sm"/>
    <select aria-label="账户状态" value={status} onChange={e=>setStatus(e.target.value)} className="w-full rounded border border-line bg-panel p-2 text-sm"><option value="">全部状态</option>{Object.entries(labels).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>
    {!filtered.length&&<p className="text-sm text-muted">{rows.length?'没有符合条件的账户。':'尚无账户。先冻结一组公式。'}</p>}
    {filtered.map(r=><div key={r.id} className={`rounded-lg border p-2 ${id===r.id?'border-brand bg-brand/10':'border-line bg-panel'}`}>
     <button type="button" disabled={busy} onClick={()=>void select(r.id)} className="block w-full text-left"><strong className="text-sm">{r.name}</strong><small className="block text-muted">{labels[r.status]||r.status} · 前向 {r.forward_days} 日</small><small className="block text-muted">{r.last_day} · {r.id}</small></button>
     <button type="button" aria-label={'删除账户 '+r.name} disabled={busy} onClick={()=>void remove(r)} className="mt-2 text-xs text-warn">删除账户</button></div>)}
   </div></aside>
  <section className="min-w-0 rounded-xl border border-line bg-panel p-5">{detail?<><button type="button" aria-expanded={detailOpen} aria-controls="paper-account-detail" onClick={()=>setDetailOpen(!detailOpen)} className="mb-3 text-sm text-brand">{detailOpen?'收起':'展开'}账户详情 · {detail.contract.name}</button><div id="paper-account-detail" hidden={!detailOpen}>
   <div className="flex flex-wrap items-center justify-between gap-3"><h2 className="font-semibold">{detail.contract.name}</h2><button disabled={busy||!detail.code_binding_matches} onClick={()=>void act(false)} className="rounded border border-brand px-3 py-2 text-sm text-brand disabled:opacity-50">检查新增数据并推进</button></div>
   {!detail.code_binding_matches&&<div className="mt-3 text-sm">
    <p role="alert" className="text-warn">执行代码已变，原账户停止推进。历史记录保留，新版草案尚未冻结。</p>
    {detail.version_draft ? <details className="mt-2">
      <summary className="cursor-pointer text-brand">查看新版草案</summary>
      <p className="my-2 text-muted">{detail.version_draft.review}</p>
      <a className="text-brand underline" download={id+'.draft.json'} href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(detail.version_draft,null,2))}>下载草案 JSON</a>
      <pre className="mt-2 max-h-64 overflow-auto text-xs">{JSON.stringify(detail.version_draft.proposal,null,2)}</pre>
    </details> : <p className="text-muted">原合同需人工复核，暂无法生成草案。</p>}
   </div>}
   {detail.last_attempt&&detail.last_attempt.action!=='CREATE'&&<p className={`mt-3 text-sm ${detail.last_attempt.action==='ADVANCE_REJECTED'?'text-warn':'text-muted'}`}>
    {detail.last_attempt.action==='ADVANCE_REJECTED'?`上次自动/手动推进被拒：${detail.last_attempt.detail}`:detail.last_attempt.action==='NO_NEW_DATA'?`上次检查无新增数据（${detail.last_attempt.at.slice(0,19).replace('T',' ')}）`:`上次推进 +${detail.last_attempt.detail} 个数据日（${detail.last_attempt.at.slice(0,19).replace('T',' ')}）`}
   </p>}
   <div className="mt-4 grid gap-4 grid-cols-4">{[['账户权益',detail.last.equity_cny.toLocaleString('zh-CN',{maximumFractionDigits:2})+' 元'],['累计净收益',(detail.last.net_return*100).toFixed(2)+'%'],['前向观察',detail.forward_days+' 日'],['最近数据',detail.last.day]].map(([k,v])=><div key={k}><p className="text-xs text-muted">{k}</p><p className="mt-1 text-lg font-semibold">{v}</p></div>)}</div>
   <p className="mt-3 text-sm text-muted">现金余额：{(latestCash===undefined?detail.last.equity_cny:Number(latestCash)/100).toLocaleString('zh-CN',{maximumFractionDigits:2})} 元</p>
   {detail.events.length>1?<div className="mt-5 h-56" aria-label="模拟权益曲线"><ResponsiveContainer><LineChart data={detail.events}><XAxis dataKey="day" minTickGap={45}/><YAxis domain={['auto','auto']} width={75}/><Tooltip/><Line dataKey="equity_cny" name="账户权益（元）" stroke="#a69aff" dot={false}/></LineChart></ResponsiveContainer></div>:<div className="mt-5 rounded border border-dashed border-line p-8 text-center text-sm text-muted">等待首个执行日。当前只有初始资金，尚无交易净值曲线。</div>}
   <p className="mt-3 text-xs text-muted">{detail.contract.claim_boundary}</p>
   {detail.contract.allocation&&<p className="mt-1 text-xs text-muted">目标权重约束（创建时冻结）：单股 ≤ {(detail.contract.allocation.max_weight*100).toFixed(2)}% · 行业主动偏离 ±{(detail.contract.allocation.industry_deviation*100).toFixed(2)}%</p>}
   {detail.target_to_close ? <details><summary>账户目标与执行日收盘持仓</summary><p>信号日 {detail.target_to_close.signal_date} · 执行日 {detail.target_to_close.exec_date}。收盘权重含成交、费用及日内价格变化。</p><div className="ho-scroll"><table className="multi-table"><thead><tr><th>股票</th><th>账本目标</th><th>收盘权重</th></tr></thead><tbody>{detail.target_to_close.stocks.map(s=><tr key={s.code}><td>{s.code}</td><td>{(100*s.target).toFixed(2)}%</td><td>{(100*s.close).toFixed(2)}%</td></tr>)}</tbody></table></div></details> : <p>此账户暂无可对账的调仓目标与执行日收盘持仓。</p>}
   {!!detail.contract.research_sources?.length&&<details className="mt-3 text-sm"><summary>研究来源快照（{detail.contract.research_sources.length} 条，创建时冻结）</summary><ul className="my-2 space-y-1 text-xs text-muted">{detail.contract.research_sources.map(s=><li key={s.runId}>{s.runId} · {s.name} · {s.verdict_zh||s.verdict||'判定未记录'}{s.metrics?.icir!=null?` · ICIR ${Number(s.metrics.icir).toFixed(3)}`:''}</li>)}</ul></details>}
   <div className="mt-5 overflow-auto"><h3 className="mb-2 text-sm font-semibold">最新持仓</h3><table className="w-full text-left text-sm"><thead><tr><th>证券</th><th>市值（元）</th></tr></thead><tbody>{positions.map(p=><tr key={p.instrument} className="border-t border-line"><td className="py-2">{p.instrument}</td><td>{(p.market_value_cents/100).toFixed(2)}</td></tr>)}</tbody></table>{!positions.length&&<p className="mt-2 text-sm text-muted">当前空仓，等待新增交易日或有效成交。</p>}</div>
   <details className="mt-4 text-sm"><summary>每日观察、成交记录与使用边界</summary><ul className="my-3 space-y-1 text-xs text-muted">{detail.contract.known_limits.map(x=><li key={x}>{x}</li>)}</ul><pre className="max-h-80 overflow-auto whitespace-pre-wrap text-xs">{JSON.stringify({daily:detail.events,latest_trades:detail.last.journal?.trades,latest_orders:detail.last.journal?.orders,cash_and_costs:detail.last.journal?.daily},null,2)}</pre></details>
  </div></>:<p className="text-sm text-muted">选择账户查看冻结后的每日记录。新增行情尚未导入时，账户保持等待。</p>}</section></div>
 </div></div>
}
