import { useState, useEffect, useRef } from 'react'
import {annualData} from '../lib/annualData'
import {AnnualAnswer} from './AnnualAnswer'
export type Candle={date:string;open:number;high:number;low:number;close:number;volume:number;amount:number;reference:number|null;ma5:number|null;ma10:number|null;ma20:number|null;dif:number;dea:number;macd:number;signal:string|null;daily_signal?:string;state:string}
const f=(v:number|null|undefined,n=2)=>v==null?'—':v.toLocaleString('zh-CN',{maximumFractionDigits:n,minimumFractionDigits:n})
type Props={rows:Candle[];name:string;code:string;source:string}
export function StockChart(props:Props){
 const [archive,setArchive]=useState<{rows:Candle[];day:string;source:string}|null>(null),[busy,setBusy]=useState(false),[err,setErr]=useState('')
 const stock=!props.source.includes('指数') && /^\d{6}(?:\.(?:SH|SZ|BJ))?$/.test(props.code)
 async function annualWindow(){setErr('');setBusy(true);try{
   const d=await annualData(props.code,props.rows.at(-1)!.date,true)
   if(!d.rows?.length)throw Error(d.note||'未取得披露窗口的真实日线')
   setArchive(d)
 }catch(e){setErr(String(e))}finally{setBusy(false)}}
 return <><div className="mb-3 flex items-center gap-3 text-sm">{stock&&<button className="rounded border border-line px-3 py-2" disabled={busy} onClick={()=>archive?setArchive(null):void annualWindow()}>{busy?'读取历史日线…':archive?'返回当前行情':'回看最近年报披露窗口'}</button>}{archive&&<span>历史窗口 · 年报披露日 {archive.day}</span>}{err&&<span role="alert">{err}</span>}</div>
 <ChartBody key={props.code+(archive?.day||'current')} {...props} rows={archive?.rows||props.rows} source={archive?.source||props.source} event={archive?.day} stock={stock}/></>
}
function ChartBody({rows,name,code,source,event,stock}:Props & {event?:string;stock:boolean}){
 const pivot=event?rows.findIndex(r=>r.date>=event):-1
 const [range,setRange]=useState<[string,string]|null>(()=>pivot>=0?[rows[Math.max(0,pivot-3)].date,rows[Math.min(rows.length-1,pivot+3)].date]:null)
 const drag=useRef<number|null>(null)
 const [answer,setAnswer]=useState(false)

 const [count,setCount]=useState(60),[hover,setHover]=useState<number|null>(null),[showMA,setMA]=useState(true),[showSignals,setSignals]=useState(true),[showTrend,setTrend]=useState(true)
 const chartHost=useRef<HTMLDivElement>(null),[chartWidth,setChartWidth]=useState(1000)
 useEffect(()=>{const host=chartHost.current;if(!host)return;const observer=new ResizeObserver(entries=>setChartWidth(Math.max(340,entries[0].contentRect.width)));observer.observe(host);return()=>observer.disconnect()},[])
 const data=rows.slice(-count),W=chartWidth,H=650,L=18,R=58,T=80,priceBottom=350,volTop=390,volBottom=465,macTop=515,macBottom=605
 if(!data.length)return <p className="p-8 text-sm text-muted">此股票暂无可绘制的真实日线。</p>
 const values=data.flatMap(d=>[d.low,d.high,...(showMA?[d.ma5,d.ma10,d.ma20]:[])].filter((v):v is number=>v!=null))
 const low=Math.min(...values),high=Math.max(...values),pad=Math.max((high-low)*.12,high*.005),min=low-pad,max=high+pad
 const step=(W-L-R)/data.length,x=(i:number)=>L+(i+.5)*step,y=(v:number)=>T+(max-v)/(max-min)*(priceBottom-T)
 // The end dates extend inward. Reserve space for a full date plus half its neighbour.
 const last=data.length-1
 const dateTicks=[4,3,2].filter(n=>n<=data.length)
   .map(n=>Array.from({length:n},(_,i)=>Math.round(i*last/(n-1))))
   .find(ticks=>ticks.every((i,j)=>j===0||x(i)-x(ticks[j-1])>=(ticks.length===2?150:112)))??[last]
 const vMax=Math.max(...data.map(d=>d.volume),1),mMax=Math.max(...data.flatMap(d=>[Math.abs(d.dif),Math.abs(d.dea),Math.abs(d.macd)]),.001)
 const my=(v:number)=>(macTop+macBottom)/2-v/mMax*(macBottom-macTop)/2
 const at=(e:React.PointerEvent<SVGSVGElement>)=>{const b=e.currentTarget.getBoundingClientRect();return Math.max(0,Math.min(data.length-1,Math.floor(((e.clientX-b.left)/b.width*W-L)/step)))}
 const select=(a:number,b:number)=>{setRange([data[Math.min(a,b)].date,data[Math.max(a,b)].date]);setAnswer(false)}
 const subset=range?data.filter(d=>d.date>=range[0]&&d.date<=range[1]):[]
 const current=data[Math.min(hover??data.length-1,data.length-1)]
 const path=(key:'ma5'|'ma10'|'ma20'|'dif'|'dea',scale:(v:number)=>number)=>data.map((d,i)=>d[key]==null?'':`${i===0||data[i-1][key]==null?'M':'L'}${x(i)},${scale(d[key]!)}`).join(' ')
 const latest=rows[rows.length-1],transitionCount=data.filter(d=>d.signal).length,warmupCount=data.filter(d=>d.reference==null).length
 const daily=(d:Candle)=>d.daily_signal||(d.reference==null?'预热不足':d.signal||(d.state==='偏强'?'偏强延续':'偏弱延续'))
 const up='#e6535b',down='#22ad85',zero=(macTop+macBottom)/2
 return <div className="space-y-3">
  <div className="flex flex-wrap items-start justify-between gap-4"><div><h2 className="text-xl font-semibold">{name} <span className="font-mono text-sm text-muted">{code}</span></h2><p className="mt-2 font-mono text-3xl">{f(current.close)} <span className="text-xs font-sans text-muted">图表收盘价 · {current.date}</span></p><p className="mt-2 text-xs text-muted">{source} · 日线观察，非实时成交报价</p></div><dl className="grid grid-cols-3 gap-x-6 gap-y-2 text-sm">{[['开',f(current.open)],['高',f(current.high)],['低',f(current.low)],['成交量',f(current.volume/10000)+'万股'],['成交额',f(current.amount/1e8)+'亿元'],['趋势',current.state]].map(([k,v])=><div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="mt-1 font-mono">{v}</dd></div>)}</dl></div>
  <div role="status" className="rounded border border-line bg-panel/50 px-3 py-3 text-sm"><strong>最新日信号：{daily(latest)}</strong><span className="ml-3 text-muted">{latest.date} · 收盘确认</span><p className="mt-1 text-xs text-muted">当前区间 {data.length} 个交易日 · {transitionCount} 次状态切换。每日状态在图上方色带显示，灰色为信号暂不可用。{warmupCount>0?`本区间有 ${warmupCount} 日信号暂不可用。`:''}</p></div>
  <div className="flex flex-wrap items-center gap-4 border-y border-line py-3 text-sm"><strong className="text-brand">日K</strong><label><input type="checkbox" checked={showMA} onChange={e=>setMA(e.target.checked)} className="mr-1"/>MA均线</label><label><input type="checkbox" checked={showSignals} onChange={e=>setSignals(e.target.checked)} className="mr-1"/>转强 / 转弱信号</label><label><input type="checkbox" checked={showTrend} onChange={e=>setTrend(e.target.checked)} className="mr-1"/>趋势底色</label><label className="ml-auto flex items-center gap-2">显示{Math.min(count,rows.length)}日 <input aria-label="图表显示交易日数" type="range" min={Math.min(20,rows.length)} max={rows.length} value={Math.min(count,rows.length)} onChange={e=>{setCount(Number(e.target.value));setHover(null);setRange(null);setAnswer(false)}}/></label></div>
  <div className="flex flex-wrap gap-5 text-xs"><span style={{color:'#a78bfa'}}>MA5 {f(current.ma5)}</span><span style={{color:'#e9a34d'}}>MA10 {f(current.ma10)}</span><span style={{color:'#4cb9d5'}}>MA20 {f(current.ma20)}</span><span className="text-muted">红涨绿跌 · 移动指针查看当日数据</span></div>
  <div ref={chartHost} className="overflow-x-auto"><svg role="img" aria-label={`${name}日K线、趋势信号、成交量及MACD`} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{touchAction:stock?'pan-y':undefined}} onPointerLeave={()=>setHover(null)}
    onPointerDown={e=>{if(!stock||e.button!==0)return;drag.current=at(e);e.currentTarget.setPointerCapture(e.pointerId);select(at(e),at(e))}}
    onPointerCancel={()=>{drag.current=null}}
    onPointerUp={e=>{if(drag.current!==null)select(drag.current,at(e));drag.current=null}}
    onPointerMove={e=>{setHover(at(e));if(drag.current!==null)select(drag.current,at(e))}}>
   <text x={L} y={23} fill="currentColor" fontSize={12}>每日状态 · 红色偏强 / 绿色偏弱</text>
   {data.map((d,i)=><rect key={'daily-'+d.date} data-daily-signal={daily(d)} x={L+i*step} y={34} width={Math.max(1,step-.5)} height={14} fill={d.reference==null?'#9ca3af':d.state==='偏强'?up:down}><title>{d.date}：{daily(d)}</title></rect>)}
   {data.map((d,i)=><g key={d.date}>
    {showTrend&&d.reference!=null&&<rect x={L+i*step} y={T} width={step+.5} height={priceBottom-T} fill={d.state==='偏强'?up:down} opacity={.055}/>}
    <line x1={x(i)} x2={x(i)} y1={y(d.high)} y2={y(d.low)} stroke={d.close>=d.open?up:down} strokeWidth={1.2}/>
    <rect x={x(i)-step*.29} y={Math.min(y(d.open),y(d.close))} width={Math.max(1,step*.58)} height={Math.max(1,Math.abs(y(d.open)-y(d.close)))} fill={d.close>=d.open?up:down}/>
    <rect x={x(i)-step*.29} y={volBottom-d.volume/vMax*(volBottom-volTop)} width={Math.max(1,step*.58)} height={d.volume/vMax*(volBottom-volTop)} fill={d.close>=d.open?up:down} opacity={.8}/>
    <rect x={x(i)-step*.25} y={Math.min(my(d.macd),zero)} width={Math.max(1,step*.5)} height={Math.max(1,Math.abs(my(d.macd)-zero))} fill={d.macd>=0?up:down}/>
    {showSignals&&d.signal&&<g><line x1={x(i)} x2={x(i)} y1={d.signal==='转强'?y(d.low)+2:y(d.high)-2} y2={d.signal==='转强'?y(d.low)+15:y(d.high)-15} stroke={d.signal==='转强'?up:down}/><rect x={Math.min(W-R-44,Math.max(L,x(i)-22))} y={d.signal==='转强'?y(d.low)+15:y(d.high)-35} width={44} height={20} rx={10} fill={d.signal==='转强'?up:down}/><text x={Math.min(W-R-22,Math.max(L+22,x(i)))} y={d.signal==='转强'?y(d.low)+29:y(d.high)-21} textAnchor="middle" fill="white" fontSize={11}>{d.signal}</text></g>}
   </g>)}
   {[0,.25,.5,.75,1].map(t=><g key={t}><line x1={L} x2={W-R} y1={T+t*(priceBottom-T)} y2={T+t*(priceBottom-T)} stroke="currentColor" opacity={.12}/><text x={W-R+8} y={T+t*(priceBottom-T)+4} fill="currentColor" opacity={.65} fontSize={11}>{f(max-t*(max-min))}</text></g>)}
   {showMA&&(['ma5','ma10','ma20'] as const).map((k,i)=><path key={k} d={path(k,y)} fill="none" stroke={['#a78bfa','#e9a34d','#4cb9d5'][i]} strokeWidth={1.6}/>)}
   <text x={L} y={volTop-12} fill="currentColor" fontSize={12}>成交量 · 万股 {f(current.volume/10000)}</text><line x1={L} x2={W-R} y1={volBottom} y2={volBottom} stroke="currentColor" opacity={.2}/>
   <text x={L} y={macTop-14} fill="currentColor" fontSize={12}>MACD(12,26,9)　DIF {f(current.dif,3)}　DEA {f(current.dea,3)}　柱 {f(current.macd,3)}</text><line x1={L} x2={W-R} y1={zero} y2={zero} stroke="currentColor" opacity={.2}/>
   <path d={path('dif',my)} fill="none" stroke="#e9a34d" strokeWidth={1.4}/><path d={path('dea',my)} fill="none" stroke="#4cb9d5" strokeWidth={1.4}/>
   {dateTicks.map(i=><text key={i} x={x(i)} y={H-15} fill="var(--color-muted)" fontSize={11}
     textAnchor={dateTicks.length===1?'middle':i===0?'start':i===last?'end':'middle'}>{data[i].date}</text>)}
   {stock&&subset.length>0&&<rect pointerEvents="none" x={x(data.indexOf(subset[0]))-step/2} width={subset.length*step} y={T} height={macBottom-T} fill="#7798f6" opacity={.18}/>}
   {hover!=null&&<line x1={x(Math.min(hover,data.length-1))} x2={x(Math.min(hover,data.length-1))} y1={T} y2={macBottom} stroke="currentColor" opacity={.5} strokeDasharray="4 4"/>}
  </svg></div>
  {stock&&<section className="flex flex-wrap items-center gap-3 text-sm"><strong>框选走势</strong><span>拖动 K 线，或选择起止交易日。</span>{(['起日','止日'] as const).map((label,i)=><label key={label}>{label} <select aria-label={label} value={range?.[i]||''} onChange={e=>{const j=data.findIndex(b=>b.date===e.target.value);if(j<0)return;const other=range?data.findIndex(b=>b.date===range[1-i]):j;select(j,other<0?j:other)}}><option value="">请选择</option>{data.map(b=><option key={b.date}>{b.date}</option>)}</select></label>)}<button className="rounded bg-brand/15 px-3 py-2 text-brand" disabled={!subset.length} onClick={()=>setAnswer(true)}>结合年报解释所选走势</button></section>}
  {answer&&subset.length>0&&<AnnualAnswer key={code+subset[0].date+subset.at(-1)!.date} code={code} bars={subset} source={source} archive={Boolean(event)}/>}
  <p className="text-xs leading-relaxed text-muted">每日状态在新日线校验通过后重新计算；图中“转强 / 转弱”由当日收盘后可计算的固定趋势规则产生，表示状态切换，不代表实际顶部或底部。趋势底色与信号均不使用未来行情；主力控盘及资金流向尚无对应数据，未展示。</p>
 </div>
}
