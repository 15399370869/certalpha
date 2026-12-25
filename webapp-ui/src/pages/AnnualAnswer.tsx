import { GenerationModelSelect } from '../components/GenerationModelSelect'
import { afterCommit } from '../lib/afterCommit'
import {useState,useEffect} from 'react'
import {splitAnnualBars,type Bar} from '../lib/annualBars'
type Evidence={report:{period:string;day:string;calendarSource:string}|null;citation?:{url:string;quote:string;page:number;sha256:string};note?:string}
const number=(n:number)=>n.toLocaleString('zh-CN',{maximumFractionDigits:4})
import { annualData } from '../lib/annualData'

export function AnnualAnswer({code,bars,source,archive}:{code:string;bars:Bar[];source:string;archive:boolean}){
  const [e,setE]=useState<Evidence|null>(null),[error,setError]=useState('')
  const [model,setModel]=useState('')
  const [review,setReview]=useState<string[]>([]),[aiError,setAIError]=useState(''),[running,setRunning]=useState(false)
  async function ask(){setRunning(true);setAIError('');try{
    const r=await fetch('/api/workspace/market-tools/annual-review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:model||undefined,code,start:bars[0].date,end,archive,displayed:bars.map(b=>[b.date,b.open,b.high,b.low,b.close,b.volume])})})
    const d=await r.json();if(!r.ok)throw Error(d.error);setReview(d.observations)
  }catch(err){setAIError(String(err))}finally{setRunning(false)}}
  const end=bars.at(-1)!.date
  useEffect(()=>afterCommit(() => {const ac=new AbortController();setE(null);setError('')
    annualData(code,end,false,ac.signal).then(d=>{if(!ac.signal.aborted)setE(d)}).catch(err=>{if(!ac.signal.aborted)setError(String(err))})
    return ()=>ac.abort()}),[code,end])
  const day=e?.report?.day,c=e?.citation
  let segments
  try {segments=splitAnnualBars(bars,day)} catch(err){return <p role="alert">{String(err)}</p>}
  return <section aria-label="所选走势解释" className="rounded border border-line bg-panel p-4 space-y-3 text-sm">
    <h3 className="font-semibold">所选走势解释 · {bars[0].date} 至 {end}</h3>
    <p>{source} · {bars.length} 根日线。{e?.report&&<>{e.report.period.slice(0,4)} 年年报于 {day} 披露，记录来自 {e.report.calendarSource}。具体时刻未知，当天单列。</>}</p>
    {!e&&!error&&<p role="status">正在核对年报披露日期与原文…</p>}
    {error&&<p role="alert">{error}。以下仅描述所选行情。</p>}
    {e?.note&&<p>{e.note}</p>}
    {segments.map(s=><p key={s.label}><strong>{s.label}</strong>（{s.first.date} 至 {s.last.date}，{s.count} 日）从首日开盘 {number(s.first.open)} 元到末日收盘 {number(s.last.close)} 元，{s.change>0?'上涨':s.change<0?'下跌':'持平'} {number(Math.abs(s.change))}%。成交量合计 {number(s.volume)} 股，日均 {number(s.average)} 股。</p>)}
    {c&&<blockquote className="border-l-2 border-brand pl-3">年报原文（仅供披露后分析）：{c.quote} <a target="_blank" rel="noreferrer" className="text-brand underline" href={c.url+'#page='+c.page}>查看年报原件第 {c.page} 页</a></blockquote>}
    <p><strong>下跌原因</strong>　— <span className="text-muted">没有足够证据建立因果关系，留空。</span></p>
    {c&&<div className="space-y-2"><div><GenerationModelSelect label="证据解读模型" disabled={running} value={model}
      onChange={m=>{setModel(m);setReview([]);setAIError('')}}/></div><button className="rounded border border-line px-3 py-2" disabled={running} onClick={()=>void ask()}>{running?'正在核对…':'让工作台 AI 选择并解读关键证据'}</button>
    {review.length>0&&<div><strong>模型选出的并读证据</strong>{review.map(x=><p key={x}>{x}</p>)}<p>财报描述经营情况，这组证据不足以确定股价变动原因。</p></div>}{aiError&&<p role="alert">{aiError}</p>}</div>}
    <details><summary>查看逐日数据和复算口径</summary><p>分段涨跌幅 =（末日收盘 ÷ 首日开盘 − 1）× 100%。每段独立计算，段间隔夜跳空未计入。日均量 = 分段成交量合计 ÷ 实际日线根数。</p>
      {c&&<p className="break-all">年报原件 SHA-256 · {c.sha256}</p>}
      <div className="overflow-x-auto"><table><thead><tr>{['交易日','开盘','最高','最低','收盘','成交量（股）'].map(h=><th key={h} className="pr-4">{h}</th>)}</tr></thead><tbody>{bars.map(b=><tr key={b.date}>{[b.date,b.open,b.high,b.low,b.close,b.volume].map((v,i)=><td key={i} className="pr-4">{v}</td>)}</tr>)}</tbody></table></div></details>
  </section>
}
