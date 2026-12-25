import { useRef, useState } from 'react'

type Row = Record<string, unknown>
type Evidence = { evidence_id:string; observed_at:string; data_date:string; observations_sha256:string; status:string; run_status:string; coverage:number; missing:number; price_conflicts:number; invalid:number; examples:Row[]; expected_source_rows:number }
type Side = { answer:string; as_of:string|null; evidence_sha256?:string; parent_message_id?:string }

export function ChatInspection({sessionId, asOf}:{sessionId:string;asOf:string}) {
  const [tab,setTab]=useState('')
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const epoch=useRef(0)
  const [market,setMarket]=useState<Evidence|null>(null)
  const [reference,setReference]=useState('')
  const [code,setCode]=useState('')
  const [day,setDay]=useState('')
  const [rows,setRows]=useState<Row[]|null>(null)
  const [audit,setAudit]=useState<Row[]|null>(null)
  const [question,setQuestion]=useState('本期收益是多少？')
  const [reply,setReply]=useState<Side|null>(null)
  async function read<T>(route:string, params:Record<string,string>, commit:(v:T)=>void) {
    const id=++epoch.current
    setError('');setBusy(true)
    try {
      const q=new URLSearchParams({sessionId,...params})
      const r=await fetch('/api/workspace/'+route+'?'+q,{cache:'no-store'})
      const body=await r.json()
      if(!r.ok)throw Error(body.error||'读取失败')
      if(epoch.current===id)commit(body)
    } catch(e){if(epoch.current===id)setError(String(e instanceof Error?e.message:e))}
    finally{if(epoch.current===id)setBusy(false)}
  }
  const cut=asOf?{as_of:asOf+'T00:00:00+08:00'}:{} as Record<string,string>
  const button='rounded border border-line px-2 py-1 text-xs disabled:opacity-50'
  return <section className="my-2 text-xs" aria-label="对话查询">
    <div className="flex flex-wrap gap-2">{['工具结果回查','供应商调用明细','运行中旁问'].map(t=><button type="button" key={t} className={button} aria-expanded={tab===t} onClick={()=>{
      epoch.current++;setError('');setBusy(false);setTab(tab===t?'':t)
      if(t==='供应商调用明细'&&tab!==t)void read<{attempts:Row[]}>('chat-attempts',{},d=>setAudit(d.attempts))
    }}>{t}</button>)}</div>
    {tab&&<div className="mt-2 space-y-2 rounded border border-line p-3">
    {tab==='工具结果回查'&&<>
      <div className="flex flex-wrap gap-2"><input aria-label="归档证据编号" className="min-w-0 flex-1 rounded border border-line px-2" placeholder="粘贴历史证据编号，留空读取最新归档" disabled={busy} value={reference} onChange={e=>{setReference(e.target.value);setMarket(null);setRows(null)}}/>
      <button type="button" className={button} disabled={busy} onClick={()=>{setMarket(null);setRows(null);void read<Evidence>('chat-market-evidence',{...cut,ref:reference.trim()},d=>{setMarket(d);setDay(d.data_date)})}}>读取三源对账摘要</button></div>
      {market&&<><p>行情截至 {market.data_date} · 对账 {market.status} · 归档任务 {market.run_status} · 覆盖率 {(market.coverage*100).toFixed(2)}% · 缺失 {market.missing} · 价格冲突 {market.price_conflicts} · 无效 {market.invalid}</p>
      <p className="break-all">证据编号 {market.evidence_id} · 归档于 {market.observed_at}</p>
      {market.examples.map((r,i)=><button key={i} disabled={busy} className={button} onClick={()=>{setCode(String(r.instrument));setDay(String(r.date));setRows(null)}}>{String(r.instrument)} {String(r.date)} {String(r.reason)}</button>)}
      <div className="flex flex-wrap gap-2"><input disabled={busy} aria-label="回查证券代码" placeholder="六位证券代码" value={code} maxLength={6} onChange={e=>{setCode(e.target.value);setRows(null)}}/><input disabled={busy} type="date" aria-label="回查日期" value={day} onChange={e=>{setDay(e.target.value);setRows(null)}}/>
      <button type="button" className={button} disabled={busy||!/^\d{6}$/.test(code)||!day} onClick={()=>{setRows(null);void read<{rows:Row[]}>('chat-market-evidence',{...cut,ref:market.evidence_id,code,date:day},d=>setRows(d.rows))}}>回查原始行情</button></div>
      {rows&&<div className="overflow-x-auto"><table><thead><tr>{['代码','日期','来源','开','高','低','收','成交量','成交额'].map(k=><th className="px-2" key={k}>{k}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{['instrument','date','source','open','high','low','close','volume','amount'].map(k=><td className="px-2" key={k}>{String(r[k]??'缺失')}</td>)}</tr>)}</tbody></table>{!rows.length&&<p>该日无原始行。</p>}</div>}</>}
    </>}
    {tab==='供应商调用明细'&&<><button type="button" className={button} disabled={busy} onClick={()=>void read<{attempts:Row[]}>('chat-attempts',{},d=>setAudit(d.attempts))}>刷新调用记录</button>
      {audit?.length===0&&<p>本会话暂无已登记的供应商调用。</p>}
      {audit?.slice().reverse().map(row=><details key={String(row.attempt_id)}><summary>{String(row.started_at_utc)} · {String(row.requested_model)} · 第 {String(row.attempt_number??'未知')} 次尝试 · {String(row.status)}{row.http_status?' · HTTP '+row.http_status:''}</summary>
      <p>请求编号 {String(row.request_id??'未登记')} · 调用编号 {String(row.call_id??'未登记')}</p><p>本次调用前等待 {String(row.wait_before_s??'未知')} 秒 · 供应商用量 {row.provider_usage?JSON.stringify(row.provider_usage):'未返回'}</p><pre className="overflow-auto">{JSON.stringify(row,null,2)}</pre></details>)}</>}
    {tab==='运行中旁问'&&<><p>可查询主对话进度，以及本轮开始时已结算的历史回放。</p>
      <form className="flex gap-2" onSubmit={e=>{e.preventDefault();setReply(null);void read<Side>('chat-side-question',{question},setReply)}}><input disabled={busy} className="min-w-0 flex-1 rounded border border-line px-2" aria-label="旁问内容" value={question} maxLength={500} onChange={e=>{setQuestion(e.target.value);setReply(null)}}/><button className={button} disabled={busy||!question.trim()}>查询</button></form>
      {reply&&<div><p>{reply.answer}</p><p className="break-all text-muted">{reply.as_of&&'查询边界 '+reply.as_of} {reply.evidence_sha256&&' · 证据 '+reply.evidence_sha256}</p></div>}</>}
    {busy&&<p role="status">查询中…</p>}{error&&<p role="alert">{error}</p>}</div>}
  </section>
}
