import {useState} from 'react'
import {ChevronDown, Download} from 'lucide-react'

type Pair={
  expression:string
  flag:'same'|'inverse'|'mixed'|'ordinary'|'insufficient'
  mean:number|null;absolute:number|null;overlap:number|null
  rank_days:number;min_common:number;rebalance_days:number;calendar_days:number;tied_days:number;thin_days:number
  evidence?:{study:string;ref:string;role:string;sha:string}[]
}
type Candidate={
  history:Pair[];pool:Pair;simple:Pair;peer:Pair|null
  comparable:number;tested:number;highest_overlap:string|null
}
export type Similarity={status:'blind'|'empty'}|{
  status:'computed'|'insufficient';rows:Record<string,Candidate>;version:string
  start:string|null;end:string|null;threshold:number;step:number;top:number;days:number
  min_stocks:number;min_days:number;min_overlap_days:number;source:string;fingerprint:string
}
const flags={same:'高度同向',inverse:'高度反向',mixed:'方向变化',ordinary:'未达提示线',insufficient:'样本不足'}
const fmt=(v?:number|null)=>v==null?'—':v.toFixed(3)
const pct=(v?:number|null)=>v==null?'—':(100*v).toFixed(1)+'%'
const alertPair=(x?:Pair)=>!!x&&['same','inverse','mixed'].includes(x.flag)

function Comparison({label,row,highest}:{label:string;row:Pair;highest?:boolean}){
  return <div className="min-w-0 space-y-1 border-t border-line py-2 text-xs">
    <div className="flex flex-wrap items-baseline gap-x-2">
      <span className="text-muted">{label}</span><code className="break-all">{row.expression}</code>
      <span className={alertPair(row)?'text-warn':'text-muted'}>{flags[row.flag]}</span>
      {highest&&<span className="text-brand">名单最接近</span>}
    </div>
    <p className="flex flex-wrap gap-x-3 gap-y-1 tabular-nums">
      <span>平均秩相关 {fmt(row.mean)}</span><span>平均绝对秩相关 {fmt(row.absolute)}</span><span>名单重合 {pct(row.overlap)}</span>
    </p>
    <p className="text-muted">有效排序 {row.rank_days} 日 · 共同股票最少 {row.min_common} 只 · 有效名单 {row.rebalance_days}/{row.calendar_days} 期
      {row.thin_days>0&&' · 股票不足 '+row.thin_days+' 期'}{row.tied_days>0&&' · 边界并列 '+row.tied_days+' 期'}</p>
    {!!row.evidence?.length&&<div className="flex flex-wrap gap-2">{row.evidence.map(e=>
      <a key={e.study+'/'+e.ref} className="break-all text-brand underline" title={e.sha}
        href={'?page=history&study='+encodeURIComponent(e.study)+'#validation'}>{e.role} · {e.study.slice(-8)}/{e.ref}</a>
    )}</div>}
  </div>
}

function Detail({row}:{row:Candidate}){
  return <div className="min-w-0 rounded bg-bg px-3 pb-1 pt-2">
    <p className="mb-2 text-xs leading-5">
      {row.history.length?'已比较 '+row.comparable+'/'+row.tested+' 条历史公式，列出排序最接近的前三条及名单最接近的一条。':
        row.tested?'共同样本不足，无法判断历史相似度。':'同口径下没有其他可核验的历史公式。'}
      {alertPair(row.history[0])&&' 建议用最相似的历史信号做对照，固定其余条件，再验独立预测、风险和交易成本。'}
    </p>
    {row.history.map(r=><Comparison key={r.expression} label="历史公式" row={r} highest={row.highest_overlap===r.expression}/>)}
    <Comparison label="原反转基准" row={row.pool}/>
    <Comparison label="同窗简单对照" row={row.simple}/>
    {row.peer&&<Comparison label="本轮菜单中最相似" row={row.peer}/>}
  </div>
}

export function SignalSimilarity({data}:{data:Similarity}){
  const [expanded,setExpanded]=useState('')
  if(data.status==='blind')return <p className="text-xs text-muted">盲对照未计算历史信号相似度。</p>
  if(!('fingerprint' in data))return null
  const entries=Object.entries(data.rows).sort((a,b)=>
    (b[1].history[0]?.absolute??-1)-(a[1].history[0]?.absolute??-1)||a[0].localeCompare(b[0]))
  const flagged=entries.filter(([,r])=>alertPair(r.history[0])).length
  const comparable=entries.filter(([,r])=>r.comparable>0).length
  const exportData=()=>{
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
    const link=document.createElement('a')
    link.href=url;link.download='signal-similarity-'+data.fingerprint.slice(0,12)+'.json'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(url),1000)
  }
  return <section aria-label="选股信号查重" className="min-w-0 space-y-2 border-y border-line py-3 text-sm">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="font-semibold">选股信号查重</h4>
      <button type="button" className="inline-flex items-center gap-1 text-xs text-brand" onClick={exportData}>
        <Download className="size-3.5"/>导出查重记录</button>
    </div>
    <p className="flex flex-wrap gap-x-3"><span>{entries.length} 条待核对</span><span>{comparable} 条可与历史比较</span><b className={flagged?'text-warn':''}>{flagged} 条达到相似提示线</b></p>
    <p className="text-xs leading-5 text-muted">{data.start} 至 {data.end} · {data.days} 个信号日 · 每 {data.step} 日比较前 {data.top} 只目标股票。
      按日均绝对秩相关排序。只提醒复核，不扣减名额。目标名单未考虑实际成交。</p>
    <div className="max-h-[30rem] overflow-y-auto rounded-lg border border-line">
      {entries.map(([expr,row])=>{
        const closest=row.history[0]
        return <div key={expr} className="min-w-0 border-b border-line last:border-0">
          <button type="button" aria-expanded={expanded===expr} onClick={()=>setExpanded(expanded===expr?'':expr)}
            className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left hover:bg-bg">
            <span className="block min-w-0 space-y-1">
              <span className="flex flex-wrap gap-x-2 font-mono text-xs"><span>{expr}</span>{closest&&<span>↔ {closest.expression}</span>}</span>
              <span className="flex flex-wrap gap-x-2 text-xs tabular-nums">
                <span className={alertPair(closest)?'font-semibold text-warn':'text-muted'}>{closest?flags[closest.flag]:'暂无可比历史'}</span>
                {closest&&<><span>平均秩相关 {fmt(closest.mean)}</span><span>名单重合 {pct(closest.overlap)}</span></>}
              </span>
            </span>
            <ChevronDown className={'size-4 shrink-0 text-muted '+(expanded===expr?'rotate-180':'')}/>
          </button>
          {expanded===expr&&<Detail row={row}/>}
        </div>
      })}
    </div>
    <details className="text-xs leading-5 text-muted"><summary className="cursor-pointer text-brand">查看查重口径与指纹</summary>
      <p>在历史成分中逐日取两条信号均有效的股票，按平均秩计算 Spearman 相关。每天至少 {data.min_stocks} 只，至少 {data.min_days} 个有效日。日均绝对秩相关达到 {data.threshold} 提示复核，正负方向单列。</p>
      <p>每期名单重合率为两组前 {data.top} 只股票的交集数量除以 {data.top}，再取各期均值。共同样本少于 {2*data.top} 只或选股边界并列时跳过该期。少于 {data.min_overlap_days} 个有效期显示横线。低相关不代表独立预测有效。</p>
      <p className="break-all font-mono">{data.fingerprint}</p>
    </details>
  </section>
}
