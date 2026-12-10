import { useState } from 'react'
import type { TargetComparison } from '../lib/api'

const pct = (x:number) => (x*100).toFixed(2)+'%'
const pp = (x:number) => (x>0?'+':'')+(x*100).toFixed(2)+' 个百分点'
export function TargetComparisonTable({dates,universe,topN,added}:{dates:TargetComparison[];universe:string;topN:number;added:string}) {
  const [selected,setSelected] = useState('')
  const row = dates.find(d=>d.date===selected) || dates.at(-1)
  return <section className="holding-overlap" aria-label="同口径目标持仓">
    <h3>按当前草案重算目标持仓</h3>
    <p>加入「{added}」前后均在 {universe} 同一日的可选股票中重新排序，各取前 {topN} 只并等权。此处展示信号日的无约束目标，未计入冻结后的成交、费用与账户约束。</p>
    {!row ? <p>本次结果缺少可比截面，请重新计算。</p> : <>
      <label>信号日 <select value={row.date} onChange={e=>setSelected(e.target.value)}>{dates.map(d=><option key={d.date}>{d.date}</option>)}</select></label>
      {!row.available ? <p>{row.reason}，加入前有 {row.before_count} 只，加入后有 {row.after_count} 只。</p> : <>
        <p>目标现金 {pct(row.cash[0])} → {pct(row.cash[1])}，前十大合计 {pct(row.top10[0])} → {pct(row.top10[1])}。</p>
        <div className="ho-scroll"><table className="multi-table"><thead><tr><th>股票</th><th>加入前</th><th>加入后</th><th>变化</th><th>状态</th></tr></thead>
        <tbody>{[...row.stocks].sort((a,b)=>(b.after-b.before)-(a.after-a.before)).map(s=><tr key={s.code}><td>{s.code}</td><td>{pct(s.before)}</td><td>{pct(s.after)}</td><td>{pp(s.after-s.before)}</td><td>{!s.before?'新入选':!s.after?'退出':'保留'}</td></tr>)}</tbody></table></div>
        {row.industries.some(r=>r.name==='UNKNOWN') && <p>当日基准有 {pct(row.industries.find(r=>r.name==='UNKNOWN')!.benchmark)} 的权重缺少行业分类，已单列为“行业未知”。行业偏离需结合这一覆盖缺口解读。</p>}
        <details><summary>行业相对当日股票池等权基准的偏离</summary><div className="ho-scroll"><table className="multi-table"><thead><tr><th>行业</th><th>基准权重</th><th>加入前偏离</th><th>加入后偏离</th><th>变化</th></tr></thead>
        <tbody>{[...row.industries].sort((a,b)=>Math.abs(b.after-b.before)-Math.abs(a.after-a.before)).map(r=><tr key={r.name}><td>{r.name==='UNKNOWN'?'行业未知':r.name}</td><td>{pct(r.benchmark)}</td><td>{pp(r.before)}</td><td>{pp(r.after)}</td><td>{pp(r.after-r.before)}</td></tr>)}</tbody></table></div></details>
      </>}
    </>}
  </section>
}
