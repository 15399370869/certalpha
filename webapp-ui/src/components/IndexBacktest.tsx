import { useEffect, useState } from 'react'
import { indexNotice, useIndexCatalog } from '../lib/indexCatalog'
type Daily={date:string;members:number;expected:number|null;missing_market_rows:number}
type Status={cross_source?:{secondary?:string;status:string;counts:Record<string,number>};config?:{universe:string;start:string;end:string;expression:string;top_n:number;rebalance_days:number;capital_cny?:number;capital_usd?:number};id:string;status:string;reasons?:string[];error?:string;daily?:Daily[];contract_sha256?:string;historical_publication_verified?:boolean;first_execution?:string;last_execution?:string;summary?:Record<string,unknown>}
async function call<T>(action:string,body:unknown={}):Promise<T>{const r=await fetch('/api/workspace/index-backtest/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||'请求失败');return d}
export function IndexBacktest(){
 const {indices,catalogError}=useIndexCatalog()
 const [universe,setUniverse]=useState('hs300'),[start,setStart]=useState('2025-12-01'),[end,setEnd]=useState('2026-06-12'),[expression,setExpression]=useState('rank(-ts_std(close / delay(close, 1) - 1, 20))'),[top,setTop]=useState('30'),[hold,setHold]=useState('5'),[capital,setCapital]=useState('1000000'),[s,setS]=useState<Status|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false),[day,setDay]=useState(''),[members,setMembers]=useState<Array<{instrument:string;has_market_row:boolean;gap_reason:string}>>([])
 const selected=indices.find(x=>x.id===universe)
 const usd = universe==='SP500'||universe==='NASDAQ100'
 const selectIndex=(id:string)=>{
   const nextUsd=id==='SP500'||id==='NASDAQ100'
   setUniverse(id);setS(null);setDay('');setMembers([]);setError('')
   if (nextUsd!==usd) setCapital(nextUsd?'100000':'1000000')
 }
 const example=()=>{
   setStart('2024-01-08');setEnd('2024-01-12');setTop('5');setHold('5')
   setExpression('rank(close) - rank(delay(close, 5))')
   setS(null);setDay('');setMembers([]);setError('')
 }
 const pollingId = s && ['PREPARING','RUNNING'].includes(s.status) ? s.id : null
 useEffect(() => {
   if (!pollingId) return
   let active = true
   let timer: number
   async function poll() {
     try {
       const next = await call<Status>('status', {id:pollingId})
       if (!active) return
       if (next.id !== pollingId) throw Error('回测编号不匹配')
       setS(next)
       setError('')
       const first = next.daily?.[0]?.date
       if (first) setDay(previous => previous || first)
       if (!['PREPARING','RUNNING'].includes(next.status)) return
     } catch (e) {
       if (active) setError(String(e))
     }
     if (active) timer = window.setTimeout(poll, 2000)
   }
   timer = window.setTimeout(poll, 2000)
   return () => { active = false; window.clearTimeout(timer) }
 }, [pollingId])
 const [past,setPast]=useState<Status[]>([])
 useEffect(() => {
   let active = true
   void call<{runs:Status[]}>('history').then(d => {
     if (active) setPast(d.runs)
   }).catch(e => { if (active) setError(String(e)) })
   return () => { active = false }
 }, [s?.status])
 const openPast=async(id:string)=>{setBusy(true);setError('');try{const d=await call<Status>('status',{id});if(d.id!==id)throw Error('回测编号不匹配');setS(d);if(d.config){setUniverse(d.config.universe);setStart(d.config.start);setEnd(d.config.end);setExpression(d.config.expression);setTop(String(d.config.top_n));setHold(String(d.config.rebalance_days));setCapital(String(d.config.capital_usd??d.config.capital_cny))}setDay(d.daily?.[0]?.date||'');setMembers([])}catch(e){setError(String(e))}finally{setBusy(false)}}
 const working=busy||!!s&&['PREPARING','RUNNING'].includes(s.status)
 const prepare=async()=>{setBusy(true);setError('');setMembers([]);setDay('');try{const next=await call<Status>('prepare',{universe,start,end,expression,...(usd?{}:{pit_source:'v1.2'}),top_n:Number(top),rebalance_days:Number(hold),[usd?'capital_usd':'capital_cny']:Number(capital)});setS(next);setDay(next.daily?.[0]?.date||'')}catch(e){setError(String(e))}finally{setBusy(false)}}
 const execute=async()=>{if(s?.status!=='READY'||!s.contract_sha256||working)return;setBusy(true);setError('');try{setS(await call<Status>('execute',{id:s.id,contract_sha256:s.contract_sha256}))}catch(e){setError(String(e))}finally{setBusy(false)}}
 const inspect=async()=>{if(!s||!day||working)return;setBusy(true);setMembers([]);setError('');try{setMembers((await call<{rows:typeof members}>('members',{id:s.id,date:day})).rows)}catch(e){setError(String(e))}finally{setBusy(false)}}
 const download=async()=>{if(!s)return;setBusy(true);try{const d=await call<{filename:string;base64:string}>('export',{id:s.id});const blob=new Blob([Uint8Array.from(atob(d.base64),c=>c.charCodeAt(0))],{type:'application/zip'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=d.filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}catch(e){setError(String(e))}finally{setBusy(false)}}
 const labels:Record<string,string>={PREPARING:'正在检查数据',READY:'检查通过，可以开始回测',BLOCKED:'暂不能回测（条件未满足）',FAILED_PRECHECK:'数据检查失败',RUNNING:'正在回测',COMPLETED:'回测已完成',FAILED_EXECUTION:'回测失败（记录已保留）'}
 const statusLabel=(status:string)=>labels[status]||'状态待确认'
 const historyLabel=(run:Status,index:number)=>{
  const names:Record<string,string>={hs300:'沪深300',zz500:'中证500',zz1000:'中证1000',a500:'中证A500'}
  const name=indices.find(item=>item.id===run.config?.universe)?.name||names[run.config?.universe||'']||'指数名称暂缺'
  const period=run.config?.start&&run.config?.end?`${run.config.start} 至 ${run.config.end}`:'回测日期暂缺'
  return `记录 ${index+1} · ${name} · ${period} · ${statusLabel(run.status)}`
 }
 return <section className="rounded-xl border border-line bg-panel p-5 space-y-4">
 <header><h2 className="text-lg font-semibold">历史指数回测</h2><p className="mt-2 text-sm text-muted">{usd?'美元历史探索 · 2026-12-12 快照。FRED 价格指数仅作基准，逐日成分来自标普社区历史档案或 Nasdaq SOD，个股行情与公司行动独立核对。':'选择指数与区间，核对逐日成分后回测。CSMAR 用于回测，RESSET 用于隔离交叉验证；未通过对账时阻止执行。这里的结果属于历史探索。'}</p></header>
 {catalogError&&<p role="alert" className="text-sm text-bad">{catalogError}</p>}
 {!usd&&selected&&<p role="status" className="text-xs leading-5 text-muted">新建回测使用{indexNotice(selected,start,end)} 开始日前需预留 252 个交易日。历史记录仍使用原合同。</p>}
 {!!past.length&&<div><label className="block text-sm" htmlFor="index-backtest-history">查看以前的回测</label><select id="index-backtest-history" disabled={working} className="mt-2 w-full border border-line bg-panel2 p-2" value={s?.id||''} onChange={e=>void openPast(e.target.value)}><option value="" disabled>请选择一条回测记录</option>{past.map((x,i)=><option value={x.id} key={x.id}>{historyLabel(x,i)}</option>)}</select><p className="mt-1 text-xs text-muted">按回测指数、日期和当前状态选择；选择记录只查看结果，不会重新运行。</p></div>}
 {error&&<p role="alert" className="text-red-300 whitespace-pre-wrap">{error}</p>}
 <fieldset disabled={working} className="grid min-w-0 gap-3 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 disabled:opacity-60">
 <label className="text-sm">指数<select className="mt-1 w-full border border-line bg-panel2 p-2" value={universe} onChange={e=>selectIndex(e.target.value)}>{indices.map(x=><option key={x.id} value={x.id}>{x.name} · {x.code}</option>)}</select></label>
 {[['开始日期',start,setStart,'date'],['结束日期',end,setEnd,'date'],['持股数量',top,setTop,'number'],['调仓间隔（交易日）',hold,setHold,'number'],[usd?'初始资金（美元）':'初始资金（元）',capital,setCapital,'number']].map(([label,v,setter,type])=><label className="text-sm" key={String(label)}>{String(label)}<input type={String(type)} className="mt-1 w-full border border-line bg-panel2 p-2" value={String(v)} onChange={e=>{(setter as (x:string)=>void)(e.target.value);setS(null)}}/></label>)}
 <label className="text-sm col-span-full">因子表达式<textarea className="mt-1 w-full border border-line bg-panel2 p-2 font-mono" rows={2} value={expression} onChange={e=>{setExpression(e.target.value);setS(null)}}/></label></fieldset>
 {usd?<div className="text-xs text-muted space-y-2">
 <p>收盘信号，下个交易日开盘等权买卖整股。单边费用 5 基点，不计冲击、税费和汇率。拆股按已核实比例处理，现金分配在除息日计应收，支付日收盘后可用。缺价、离池无法结算或公司行动待核实时阻断。</p>
 <p>仅支持日线 OHLCV 与受限算子。数据从 2016-12-12 到 2026-12-11，开始前需预留 253 个交易日。公告时点和永久证券身份未获完整认证。</p>
 <button type="button" disabled={working} className="text-brand underline" onClick={example}>填入一周示例（替换日期、持股数、调仓间隔和公式）</button></div>:
 <p className="text-xs text-muted">固定成本协议 portfolio_execution@6.0.0，参与率 1%；收盘信号、下一数据交易日模拟成交。公式先在区间成员并集上计算，最后按每日成员过滤并排序。交易日来自 CSMAR 已观察日期，尚未认证独立日历完整性。</p>}
 <div className="flex flex-wrap gap-3"><button disabled={working || !indices.some(i=>i.id===universe)} onClick={()=>void prepare()} className="rounded bg-brand px-4 py-2 text-white disabled:opacity-50">核查成分与缺口</button><button disabled={working||s?.status!=='READY'||!s.contract_sha256} onClick={()=>void execute()} className="rounded border border-brand px-4 py-2 disabled:opacity-50">执行已冻结回测</button>{s&&!working&&<button onClick={()=>void download()} className="rounded border border-line px-4 py-2">导出证据与账本 ZIP</button>}</div>
 {s&&<div className="space-y-3"><p role="status" className="font-semibold">{s.status==='READY' && !s.contract_sha256 ? '缺少冻结合同指纹，请重新核查成分与缺口。' : statusLabel(s.status)}</p>{s.status==='BLOCKED'&&<p className="text-sm text-muted">这次回测还不能运行，请先处理下面列出的问题。</p>}{s.status==='COMPLETED'&&<p className="text-sm text-muted">本次历史模拟已运行结束，不表示策略已经通过正式验证。</p>}<details className="text-xs text-muted"><summary className="cursor-pointer">查看记录编号与技术状态</summary><p className="mt-2 font-mono">记录编号：{s.id} · 技术状态：{s.status}</p></details>{s.error&&<p role="alert" className="text-red-300">{s.error}</p>}{s.reasons?.map(x=><p key={x} className="text-warn">{x}</p>)}{s.cross_source&&<p className="text-sm">CSMAR × {s.cross_source.secondary||'RESSET'}：{s.cross_source.status==='PASS'?'所查日线字段一致':'存在差异或缺失，禁止执行'} · {JSON.stringify(s.cross_source.counts)}</p>}{s.daily&&<>
 <p className="text-sm text-muted">实际执行区间：{s.first_execution} 至 {s.last_execution}。历史公告可得时间：{s.historical_publication_verified?'已认证':'未认证，仅作历史重建研究'}。</p>
 <div className="max-h-60 overflow-auto"><table className="w-full text-sm text-left"><caption className="text-left pb-2">逐日成员与行情缺口</caption><thead><tr><th>日期</th><th>成员数</th><th>应有成员</th><th>缺行数</th></tr></thead><tbody>{s.daily.map(r=><tr className="border-t border-line" key={r.date}><td className="py-1">{r.date}</td><td>{r.members}</td><td>{r.expected??'未知'}</td><td>{r.missing_market_rows}</td></tr>)}</tbody></table></div>
 <div className="flex flex-wrap gap-3 items-center"><label>查看日期<select disabled={working} className="ml-2 bg-panel2 border border-line p-2" value={day} onChange={e=>{setDay(e.target.value);setMembers([])}}>{s.daily.map(r=><option key={r.date}>{r.date}</option>)}</select></label><button disabled={working||!day} className="border border-line rounded px-3 py-2" onClick={()=>void inspect()}>查看成员</button></div>
 {!!members.length&&<div className="max-h-56 overflow-auto"><table className="w-full text-sm text-left"><thead><tr><th>证券代码</th><th>行情状态</th></tr></thead><tbody>{members.map(r=><tr key={r.instrument}><td>{r.instrument}</td><td>{r.has_market_row?'有行情':'缺行，原因待核实'}</td></tr>)}</tbody></table></div>}</>}{s.summary&&<><h3 className="font-semibold">执行结果</h3><pre className="max-h-64 overflow-auto text-xs whitespace-pre-wrap">{JSON.stringify(s.summary,null,2)}</pre><p className="text-xs text-muted">导出包包含每日收益、订单、成交、持仓、公司行动及成员名单。模拟成交不保证实盘可成交，也不构成独立因子确证。</p></>}</div>}
 </section>
}
