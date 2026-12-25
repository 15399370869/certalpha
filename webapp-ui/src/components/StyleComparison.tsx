import type { StyleMatch } from '../lib/api'

const legs = [['raw','原始'],['industry','行业中心化'],['size','流通市值中性化'],['joint','联合中性化']] as const
type Props={data:StyleMatch; cases:{run_id:string;name:string}[]; baseline?:string}

export function StyleComparison({data,cases,baseline}:Props){
  if(data.status!=='computed')return <p className="text-warn">{data.reason || '风格归因证据不足'}</p>
  return <section className="space-y-2 pt-2 text-xs" aria-label="共同样本风格归因">
    <strong>共同样本风格归因</strong>
    <p>{data.start} 至 {data.end} · {data.dates} 日 · {data.cells} 个证券日 · 按当日申万一级行业与流通市值匹配</p>
    {(['rankic','net'] as const).map(key=>{
      const values=data[key]
      if(!values)return null
      const base=baseline?values[baseline]:undefined
      const effects=key==='net'?data.net_effects:data.rankic_effects
      const fmt=(v:number,delta=false)=>(delta&&v>0?'+':'')+(key==='net'?(v*100).toFixed(3)+(delta?' 个百分点':'%'):v.toFixed(5))
      const rows=cases.filter(c=>values[c.run_id])
      const peak=Math.max(1e-9,...rows.flatMap(c=>legs.map(([k])=>Math.abs(values[c.run_id][k]-(base?.[k]??0)))))
      return <div key={key} className="space-y-1">
        <p>{key==='net'?`模拟累计净收益 · ${data.net_start} 至 ${data.net_end}`:'RankIC'} · {base?'下行显示相对父实验的差值':'选择父实验后显示差值'}</p>
        <div className="overflow-x-auto"><table className="w-full text-right whitespace-nowrap tabular-nums">
          <thead><tr><th className="text-left">实验</th>{legs.map(([k,title])=><th key={k} className="px-2">{title}</th>)}</tr></thead>
          <tbody>{rows.map(c=><tr key={c.run_id} className="border-t border-line">
            <td className="text-left py-2">{c.name}{c.run_id===baseline?' · 基准':''}</td>
            {legs.map(([k])=>{
              const v=values[c.run_id][k],d=v-(base?.[k]??0)
              return <td key={k} className="px-2 py-1">{fmt(v)}
                {base&&c.run_id!==baseline&&<><div className={d<0?'text-warn':'text-brand'}>{fmt(d,true)}</div>
                  <div className="relative h-1 bg-line"><span className={`absolute h-1 ${d<0?'bg-warn':'bg-brand'}`} style={{width:Math.abs(d)/peak*50+'%',left:(d<0?50+d/peak*50:50)+'%'}}/></div></>}
              </td>
            })}
          </tr>)}</tbody>
        </table></div>
        {effects&&<p>按两种剔除顺序平均分解增量 · 行业 {fmt(effects.industry,true)} · 市值 {fmt(effects.size,true)} · 联合剔除后剩余 {fmt(effects.remaining,true)}</p>}
      </div>
    })}
    {data.net_reason&&<p className="text-warn">{data.net_reason}</p>}
    <p className="text-muted">仅用于诊断行业与市值暴露。RankIC 衡量排序能力，无法直接推断交易收益或因果关系。</p>
  </section>
}
