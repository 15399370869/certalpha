import { IndexBacktest } from '../components/IndexBacktest'
import { useEffect, useState } from 'react'
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip } from 'recharts'
type Row = {id:string;name:string;status:string;last_day:string;equity_cny:number;forward_days:number}
type Event = {day:string;mode:string;equity_cny:number;net_return:number;kelly_decision?:{weights:Record<string,number>;execution_weights:Record<string,number>;execution_cash_weight:number;diagnostics:{status:string;full_kelly?:number;hmm?:{status:string;probability:number;sample_count:number}}};journal?:{positions?:Array<{date:string;instrument:string;quantity?:number;market_value_cents:number}>;trades?:Array<Record<string,unknown>>;orders?:Array<Record<string,unknown>>;daily?:Array<Record<string,unknown>>}}
type Detail = {contract:{name:string;anchor:string;claim_boundary:string;known_limits:string[];sizing?:string;kelly?:{fraction:number;lookback:number;min_samples:number;max_exposure:number;max_weight:number;hmm_enabled:boolean;hmm_lookback:number;hmm_min_samples:number}};status:string;events:Event[];last:Event;forward_days:number;code_binding_matches:boolean}
async function request<T>(path='', body?:unknown):Promise<T> {
  const r=await fetch('/api/workspace/paper-trading'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const d=await r.json(); if(!r.ok) throw new Error(d.error||'请求失败'); return d as T
}
export function PaperTradingPage(){
 const [rows,setRows]=useState<Row[]>([]),[id,setId]=useState(''),[detail,setDetail]=useState<Detail|null>(null),[error,setError]=useState(''),[notice,setNotice]=useState(''),[busy,setBusy]=useState(false)
 const [name,setName]=useState('前向观察策略'),[expr,setExpr]=useState('rank(-ts_delta(close,5)*ts_delta(volume,5))'),[universe,setUniverse]=useState('hs300'),[capital,setCapital]=useState('1000000'),[top,setTop]=useState('30'),[hold,setHold]=useState('5'),[start,setStart]=useState('2022-01-01')
 const [sizing,setSizing]=useState('equal'),[fraction,setFraction]=useState('0.1'),[lookback,setLookback]=useState('10'),[minSamples,setMinSamples]=useState('10'),[maxExposure,setMaxExposure]=useState('0.25'),[maxWeight,setMaxWeight]=useState('0.05'),[hmmEnabled,setHmmEnabled]=useState(false),[hmmLookback,setHmmLookback]=useState('60'),[hmmMinSamples,setHmmMinSamples]=useState('30')
 const load=async()=>setRows((await request<{accounts:Row[]}>()).accounts)
 useEffect(()=>{void load().catch(e=>setError(String(e)))},[])
 const select=async(key:string)=>{setError('');setId(key);try{setDetail(await request<Detail>('/'+key))}catch(e){setError(String(e))}}
 const act=async(create:boolean)=>{setBusy(true);setError('');setNotice('');try{
  if(create){const d=await request<Detail>('',{name,universe,history_start:start,capital_cny:Number(capital),top_n:Number(top),rebalance_days:Number(hold),factors:expr.split('\n').filter(x=>x.trim()).map(expression=>({expression,weight:1})),sizing,...(sizing==='kelly'?{kelly:{fraction:Number(fraction),lookback:Number(lookback),min_samples:Number(minSamples),max_exposure:Number(maxExposure),max_weight:Number(maxWeight),hmm_enabled:hmmEnabled,hmm_lookback:Number(hmmLookback),hmm_min_samples:Number(hmmMinSamples)}}:{})});setId((d as Detail & {contract:{id:string}}).contract.id);setDetail(d);setNotice('策略已冻结，等待下一个可用交易日。')}
  else{const d=await request<{advanced:number}>('/'+id+'/advance',{});setNotice(d.advanced?`已追加 ${d.advanced} 个数据日。`:'尚无新增数据，账户未产生交易。');await select(id)}await load()
 }catch(e){setError(String(e))}finally{setBusy(false)}}
 const positions=detail?.last.journal?.positions?.filter(p=>p.date===detail.last.day)||[]
 const latestCash=detail?.last.journal?.daily?.[0]?.cash_cents
 return <div className="mx-auto max-w-6xl space-y-5">
  <header><h1 className="text-xl font-semibold">模拟交易</h1><p className="mt-2 text-sm text-muted">冻结策略 → 每日新增数据 → 次日模拟成交 → 持仓与净值留痕。历史追赶单独标记，不计为前向观察。</p></header>
  <IndexBacktest />
  {error&&<div role="alert" className="rounded-lg border border-red-500/50 p-4 text-red-300 whitespace-pre-wrap">{error}</div>}
  {notice&&<p role="status" className="text-sm text-brand">{notice}</p>}
  <section className="rounded-xl border border-line bg-panel p-5 space-y-3"><h2 className="font-semibold">新建冻结策略</h2>
   <div className="grid gap-3 grid-cols-5">{[['策略名称',name,setName],['初始资金（元）',capital,setCapital],['持股数 Top-K',top,setTop],['调仓间隔（会话）',hold,setHold]].map(([label,value,setter])=><label key={String(label)} className="text-xs text-muted">{String(label)}<input className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={String(value)} onChange={e=>(setter as (s:string)=>void)(e.target.value)}/></label>)}
   <label className="text-xs text-muted">历史成员池<select className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={universe} onChange={e=>setUniverse(e.target.value)}><option value="hs300">沪深300可用数据</option><option value="a500">中证A500可用数据</option><option value="zz1000">中证1000可用数据</option></select></label></div>
   <label className="block text-xs text-muted">预热数据起始日<input type="date" className="ml-3 rounded border border-line bg-panel2 p-2 text-ink" value={start} onChange={e=>setStart(e.target.value)}/></label>
   <label className="block text-xs text-muted">因子表达式：每行一个，固定等权组合<textarea rows={3} className="mt-1 w-full rounded border border-line bg-panel2 p-3 font-mono text-sm text-ink" value={expr} onChange={e=>setExpr(e.target.value)}/></label>
   <fieldset className="rounded-lg border border-line p-4 space-y-3"><legend className="px-1 text-sm font-semibold">仓位管理</legend>
    <label className="block text-xs text-muted">目标仓位方式<select className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={sizing} onChange={e=>setSizing(e.target.value)}><option value="equal">Top-K 等权，满仓目标</option><option value="kelly">分数凯利，保留现金</option></select></label>
    {sizing==='kelly'&&<><p className="text-xs text-muted">使用同策略等权模拟账户的已实现净收益估计总仓位，入选股票等权分配，并受单票上限约束。样本不足时目标为空仓。</p>
     <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">{[['凯利折扣',fraction,setFraction],['收益窗口（日）',lookback,setLookback],['最少样本（日）',minSamples,setMinSamples],['总仓位上限',maxExposure,setMaxExposure],['单票上限',maxWeight,setMaxWeight]].map(([label,value,setter])=><label key={String(label)} className="text-xs text-muted">{String(label)}<input type="number" step="any" className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={String(value)} onChange={e=>(setter as (s:string)=>void)(e.target.value)}/></label>)}</div>
     <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={hmmEnabled} onChange={e=>setHmmEnabled(e.target.checked)}/>使用两状态 HMM 调节仓位</label>
     {hmmEnabled&&<div className="grid gap-3 sm:grid-cols-2">{[['HMM 训练窗口（日）',hmmLookback,setHmmLookback],['HMM 最少样本（日）',hmmMinSamples,setHmmMinSamples]].map(([label,value,setter])=><label key={String(label)} className="text-xs text-muted">{String(label)}<input type="number" step="1" className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" value={String(value)} onChange={e=>(setter as (s:string)=>void)(e.target.value)}/></label>)}</div>}
     <p className="text-xs text-muted">HMM 仅使用决策前已完成的模拟净收益训练。趋势状态概率越低，目标仓位越低；训练样本不足时保持现金。</p></>}
   </fieldset>
   <p className="text-xs text-muted">仅支持已挂载字段与受限公式；成本协议 portfolio_execution@6.0.0、参与率1%。修改策略须新建账户。此处不会修改原确证或封存合同。</p>
   <button disabled={busy} onClick={()=>void act(true)} className="rounded bg-brand px-4 py-2 text-sm text-white disabled:opacity-50">{busy?'处理中…':'冻结并开始观察'}</button>
   {busy&&<p role="status" className="text-xs text-muted">正在加载历史数据并核对冻结状态，请勿重复提交。耗时取决于股票池和预热区间。</p>}
  </section>
  <div className="grid gap-4 grid-cols-[240px_1fr]"><aside className="space-y-2"><h2 className="text-sm font-semibold">模拟账户</h2>{!rows.length&&<p className="text-sm text-muted">尚无账户。先冻结一组公式。</p>}{rows.map(r=><button key={r.id} disabled={busy} onClick={()=>void select(r.id)} className={`block w-full rounded-lg border p-3 text-left ${id===r.id?'border-brand bg-brand/10':'border-line bg-panel'}`}><div className="text-sm">{r.name}</div><div className="mt-1 text-xs text-muted">{r.last_day} · 前向 {r.forward_days} 日</div></button>)}</aside>
  <section className="min-w-0 rounded-xl border border-line bg-panel p-5">{detail?<>
   <div className="flex flex-wrap items-center justify-between gap-3"><h2 className="font-semibold">{detail.contract.name}</h2><button disabled={busy||!detail.code_binding_matches} onClick={()=>void act(false)} className="rounded border border-brand px-3 py-2 text-sm text-brand disabled:opacity-50">检查新增数据并推进</button></div>
   {!detail.code_binding_matches&&<p role="alert" className="mt-3 text-sm text-warn">代码版本已变，此账户停止推进。请新建策略版本；历史记录保留。</p>}
   <div className="mt-4 grid gap-4 grid-cols-4">{[['账户权益',detail.last.equity_cny.toLocaleString('zh-CN',{maximumFractionDigits:2})+' 元'],['累计净收益',(detail.last.net_return*100).toFixed(2)+'%'],['前向观察',detail.forward_days+' 日'],['最近数据',detail.last.day]].map(([k,v])=><div key={k}><p className="text-xs text-muted">{k}</p><p className="mt-1 text-lg font-semibold">{v}</p></div>)}</div>
   <p className="mt-3 text-sm text-muted">现金余额：{(latestCash===undefined?detail.last.equity_cny:Number(latestCash)/100).toLocaleString('zh-CN',{maximumFractionDigits:2})} 元</p>
   {detail.contract.sizing==='kelly'&&<div className="mt-3 rounded-lg border border-line bg-panel2 p-3 text-sm"><p className="font-medium">凯利仓位决策</p><p className="mt-1 text-muted">目标总仓位 {((1-(detail.last.kelly_decision?.execution_cash_weight??1))*100).toFixed(1)}% · 目标现金 {((detail.last.kelly_decision?.execution_cash_weight??1)*100).toFixed(1)}% · 凯利折扣 {detail.contract.kelly?.fraction}</p>{detail.last.kelly_decision?.diagnostics.hmm&&<p className="mt-1 text-muted">HMM 趋势概率 {(detail.last.kelly_decision.diagnostics.hmm.probability*100).toFixed(1)}% · 样本 {detail.last.kelly_decision.diagnostics.hmm.sample_count} 日</p>}</div>}
   {detail.events.length>1?<div className="mt-5 h-56" aria-label="模拟权益曲线"><ResponsiveContainer><LineChart data={detail.events}><XAxis dataKey="day" minTickGap={45}/><YAxis domain={['auto','auto']} width={75}/><Tooltip/><Line dataKey="equity_cny" name="账户权益（元）" stroke="#a69aff" dot={false}/></LineChart></ResponsiveContainer></div>:<div className="mt-5 rounded border border-dashed border-line p-8 text-center text-sm text-muted">等待首个执行日。当前只有初始资金，尚无交易净值曲线。</div>}
   <p className="mt-3 text-xs text-muted">{detail.contract.claim_boundary}</p>
   <div className="mt-5 overflow-auto"><h3 className="mb-2 text-sm font-semibold">最新持仓</h3><table className="w-full text-left text-sm"><thead><tr><th>证券</th><th>市值（元）</th></tr></thead><tbody>{positions.map(p=><tr key={p.instrument} className="border-t border-line"><td className="py-2">{p.instrument}</td><td>{(p.market_value_cents/100).toFixed(2)}</td></tr>)}</tbody></table>{!positions.length&&<p className="mt-2 text-sm text-muted">当前空仓，等待新增交易日或有效成交。</p>}</div>
   <details className="mt-4 text-sm"><summary>每日观察、成交记录与使用边界</summary><ul className="my-3 space-y-1 text-xs text-muted">{detail.contract.known_limits.map(x=><li key={x}>{x}</li>)}</ul><pre className="max-h-80 overflow-auto whitespace-pre-wrap text-xs">{JSON.stringify({daily:detail.events,latest_trades:detail.last.journal?.trades,latest_orders:detail.last.journal?.orders,cash_and_costs:detail.last.journal?.daily},null,2)}</pre></details>
  </>:<p className="text-sm text-muted">选择账户查看冻结后的每日记录。新增行情尚未导入时，账户保持等待。</p>}</section></div>
 </div>
}
