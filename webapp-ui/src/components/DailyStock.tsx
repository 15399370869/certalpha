import { GenerationModelSelect } from './GenerationModelSelect'
import {useState} from 'react'
import {api,type ObservationRef} from '../lib/api'
type Report=Awaited<ReturnType<typeof api.dailyStock>>['report']
type Analysis=Awaited<ReturnType<typeof api.analyzeStock>>
const titles=['走势解读','风险与分歧','下一步观察']
function PriceChart({bars}:{bars:Report['chart']}){
  const [hover,setHover]=useState<number|null>(null)
  const [window,setWindow]=useState(60)
  const d=bars.slice(-window), lo=Math.min(...d.map(p=>p.close)), hi=Math.max(...d.map(p=>p.close))
  if(d.length<2)return null
  const x=(i:number)=>5+i*480/(d.length-1), y=(v:number)=>hi===lo?65:117-(v-lo)/(hi-lo)*103
  const i=Math.min(hover??d.length-1,d.length-1),pt=d[i]
  const path=d.map((p,j)=>`${x(j)},${y(p.close)}`).join(' ')
  return <figure className="rounded-xl border border-line bg-panel p-4"><div className="flex flex-wrap items-center justify-between gap-2">
    <figcaption className="font-medium">收盘走势 <span className="text-xs text-muted">元</span></figcaption><div>{[20,60].map(w=><button type="button" key={w} aria-pressed={w===window} className={'rounded px-2 py-1 text-xs '+(w===window?'bg-panel2 text-brand':'text-muted')} onClick={()=>{setWindow(w);setHover(null)}}>{w} 日</button>)}</div></div>
    <p className="text-xs text-muted">{pt.date} · {pt.close.toFixed(2)} 元</p>
    <svg viewBox="0 0 545 135" aria-label="日频收盘走势" role="img" className="w-full text-brand" onPointerLeave={()=>setHover(null)} onPointerMove={e=>{const r=e.currentTarget.getBoundingClientRect();setHover(Math.max(0,Math.min(d.length-1,Math.round(((e.clientX-r.left)/r.width*545-5)/480*(d.length-1)))))}}>
      {[0,.5,1].map(t=><g key={t}><line x1="5" x2="485" y1={14+103*t} y2={14+103*t} stroke="currentColor" opacity=".16" strokeDasharray="3 4"/><text x="491" y={17+103*t} fontSize="10" fill="currentColor">{(hi-t*(hi-lo)).toFixed(2)}</text></g>)}
      <polygon points={`5,120 ${path} 485,120`} fill="currentColor" opacity=".07"/><polyline points={path} fill="none" stroke="currentColor" strokeWidth="2"/><circle cx={x(i)} cy={y(pt.close)} r="3.5" fill="currentColor"/></svg>
    <div className="flex justify-between text-xs text-muted"><span>{d[0].date}</span><span>{d[d.length-1].date}</span></div></figure>
}

export function DailyStock({parentRef,onReturn}:{parentRef:string;onReturn?:(s:string,ref?:ObservationRef)=>void}){
  const [symbol,setSymbol]=useState(''),[report,setReport]=useState<Report|null>(null),[ref,setRef]=useState<ObservationRef>()
  const [model,setModel]=useState('')
  const [ai,setAi]=useState<Analysis|null>(null),[aiError,setAiError]=useState(''),[withAI,enableAI]=useState(true)
  const [busy,setBusy]=useState(false),[reading,setReading]=useState(false),[error,setError]=useState('')
  async function analyze(r:ObservationRef){
    setReading(true);setAiError('')
    try {const a=await api.analyzeStock(parentRef,r,model||undefined);if(a.snapshotSha256!==r.snapshotSha256)throw Error('解读与当前报告不匹配');setAi(a)}
    catch(e){setAiError((e as Error).message)} finally{setReading(false)}
  }
  async function ask(){
    setBusy(true);setError('');setAiError('');setReport(null);setAi(null);setRef(undefined)
    try{const r=await api.dailyStock(parentRef,symbol.trim());setReport(r.report);setRef(r.observationRef);if(withAI)await analyze(r.observationRef)}
    catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  const locked=busy||reading, bars=report?.chart??[]
  return <section className="space-y-4"><form onSubmit={e=>{e.preventDefault();if(!locked&&symbol.trim())void ask()}}>
    <label className="block text-sm font-medium">A 股名称或代码<input className="mt-2 w-full rounded-lg border border-line bg-bg px-3 py-2" placeholder="例如，冰山冷热 或 000530" value={symbol} maxLength={40} disabled={locked} onChange={e=>{setSymbol(e.target.value);setReport(null);setAi(null);setError('');setAiError('')}}/></label>
    <div className="mt-2 flex flex-wrap items-center justify-between gap-2"><label className="text-xs text-muted"><input type="checkbox" disabled={locked} checked={withAI} onChange={e=>enableAI(e.target.checked)}/> 使用 AI 分析匿名指标摘要</label>
    {(withAI||report)&&<GenerationModelSelect label="问股模型" disabled={locked} value={model} onChange={m=>{setModel(m);setAi(null);setAiError('')}}/>}
    <button disabled={locked||!symbol.trim()} className="rounded-lg bg-brand px-4 py-2 text-sm text-white disabled:opacity-50">{reading?'AI 正在分析…':busy?'读取数据中…':'查看诊断'}</button></div></form>
    {error&&<p role="alert" className="text-sm text-bad">{error}</p>}
    {report&&<article className="space-y-4"><header className="border-b border-line pb-3"><p className="text-xs text-muted">个股诊断 · 日频 · {report.date}</p><h3 className="mt-1 text-xl font-semibold">{report.name} <small className="text-sm font-normal text-muted">{report.code}</small></h3></header>
    <div className="grid grid-cols-3 gap-2">{[['归档收盘',bars.length?bars[bars.length-1].close.toFixed(2)+' 元':'—'],...[5,20].map(w=>['近 '+w+' 日',report.sections[0].rows.find(r=>r[0].startsWith(w+' 个'))?.[1]??'—'])].map(([k,v])=><div key={k} className="rounded-lg border border-line p-2.5"><p className="text-xs text-muted">{k}</p><strong className="tabular-nums">{v}</strong></div>)}</div>
    <PriceChart bars={bars}/>
    <section className="rounded-xl border border-brand/40 bg-panel2 p-4"><h4 className="font-semibold">AI 解读与观察建议</h4>
    {ai?<><p className="mt-1 text-xs text-muted">模型 {ai.model} · 基于本次归档数据</p>{ai.items.map((item,i)=><div key={i} className="mt-4 border-t border-line pt-3"><h5 className="text-sm font-semibold">{titles[i]}</h5><p className="mt-1 whitespace-pre-line text-sm leading-6">{item.text}</p><details className="mt-1 text-xs text-muted"><summary>查看引用指标</summary>{item.evidence.map(e=><p key={e.label}>{e.label}　{e.value}</p>)}</details></div>)}</>:<p role="status" className="my-2 text-sm text-muted">{reading?'模型正在对照走势、财报与风险指标…':aiError||'本次仅显示本地计算结果。'}</p>}
    {!ai&&!locked&&ref&&<button type="button" className="text-sm text-brand" onClick={()=>void analyze(ref)}>用所选模型解读匿名指标</button>}</section>
    <div><h4 className="font-semibold">本地数据与依据</h4><p className="my-2 text-sm leading-6">{report.summary}</p>{report.sections.map(s=><details key={s.title} className="border-b border-line py-2"><summary className="cursor-pointer text-sm font-medium">{s.title}</summary><p className="my-2 text-xs text-muted">{s.source}</p><dl>{s.rows.map(([k,v],i)=><div key={i} className="grid grid-cols-[2fr_3fr] gap-2 py-1 text-sm"><dt className="text-muted">{k}</dt><dd>{v}</dd></div>)}</dl></details>)}</div>
    {ref&&onReturn&&<button className="rounded border border-line px-3 py-1 text-sm" onClick={()=>onReturn([report.summary,...(ai?['AI 解读（'+ai.model+'）',...ai.items.map((x,i)=>titles[i]+'　'+x.text)]:[])].join('\n'),ref)}>附上这次观察</button>}</article>}
  </section>
}
