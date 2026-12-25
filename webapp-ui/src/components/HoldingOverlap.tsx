import { afterCommit } from '../lib/afterCommit'
import { useEffect, useState } from 'react'
import { changes, overlap, resolveAccount, type Archive, type Pick } from '../lib/holdingOverlap'
import archiveUrl from '../data/holdingOverlap20261209.json?url'
import './holding-overlap.css'

const pct = (v: number) => (100*v).toLocaleString('zh-CN', {maximumFractionDigits: 4}) + '%'
const missing = '缺少可比持仓'
let cached: Archive | undefined
export function HoldingOverlap({ picks,onDiagnostic }: { picks: Pick[]; onDiagnostic?:()=>void }) {
  const [archive,setArchive] = useState(cached)
  const [error,setError] = useState(false)
  const [retry,setRetry] = useState(0)
  const [date,setDate] = useState('')
  const [filter,setFilter] = useState('')
  useEffect(() => afterCommit(() => {
    if (cached) { setArchive(cached); return }
    const controller = new AbortController()
    fetch(archiveUrl, {signal:controller.signal}).then(r => {
      if (!r.ok) throw Error(String(r.status))
      return r.json()
    }).then((d: Archive) => { if (!controller.signal.aborted) {cached=d; setArchive(d)} })
      .catch(() => { if (!controller.signal.aborted) setError(true) })
    return () => controller.abort()
  }), [retry])
  const ids = picks.map(p => archive && resolveAccount(archive.accounts,p))
  const latest = picks.length-1, day = date || archive?.asOf || ''
  const at = (i: number, d: string) => { const m=ids[i]; return m ? archive?.accounts[m.id].snapshots[d] : undefined }
  const deltas = archive ? changes(picks.map((_,i) => at(i,day)), picks.map(p => p.weight)) : null
  const result = deltas?.filter(r => !filter || r.kind===filter)
  const risk = (key:'pre'|'post') => {
    const w = (deltas || []).map(r=>r[key]).sort((a,b)=>b-a)
    return [Math.max(0,1-w.reduce((a,b)=>a+b,0)),w.slice(0,10).reduce((a,b)=>a+b,0)]
  }
  return <section className="holding-overlap" aria-label="持仓重合与共同暴露">
    <h2>持仓重合与共同暴露</h2>
    {!archive ? (error ? <p role="alert">账本读取失败。<button onClick={() => {setError(false);setRetry(n=>n+1)}}>重新读取</button></p> : <p role="status">正在读取历史持仓…</p>) : <>
      <p>加入 <strong>{picks[latest].name}</strong> 后的账户配置预览。按当前资金比例分配至历史单因子账户；合成分数重新选股后的实际持仓需单独计算。</p>
      {onDiagnostic && <p>档案为全市场历史回放；同公式可能来自不同股票池。<button type="button" onClick={onDiagnostic}>按当前草案诊断目标持仓</button></p>}
      <ul>{picks.map((p,i) => <li key={i}>{i===latest?'新加入':'已选'} · {p.name} · {ids[i] ? ids[i].id+'（'+ids[i].source+'）' : missing+'（没有编号与公式一致或公式唯一匹配的账户）'}</li>)}</ul>
      <div className="ho-controls"><label>执行日收盘 <select value={day} onChange={e=>setDate(e.target.value)}>{archive.dates.map(d=><option key={d}>{d}</option>)}</select></label>
      <label>持仓变化 <select value={filter} onChange={e=>setFilter(e.target.value)}><option value="">全部股票</option>{['新增','共同持有且加重','共同持有且减轻','共同持有且持平','原组合独有'].map(k=><option key={k}>{k}</option>)}</select></label></div>
      {deltas && result ? <><p role="status">新增 {deltas.filter(r=>r.kind==='新增').length} 只，共同持有且加重 {deltas.filter(r=>r.kind==='共同持有且加重').length} 只。当前显示 {result.length} 只。</p>
      <p>账本现金占比 {pct(risk("pre")[0])} → {pct(risk("post")[0])}，前十大合计 {pct(risk("pre")[1])} → {pct(risk("post")[1])}。档案未附当期行业基准，无法计算历史账户的行业偏离。</p>
      {!!result.length && <div className="ho-scroll"><table className="multi-table"><thead><tr>{['股票','加入前','加入后','变化（百分点）','类别'].map(s=><th key={s}>{s}</th>)}</tr></thead>
      <tbody>{result.map(r=><tr key={r.code}><td>{r.code}</td><td>{pct(r.pre)}</td><td>{pct(r.post)}</td><td>{r.delta>0?'+':''}{(r.delta*100).toFixed(4)}</td><td>{r.kind}</td></tr>)}</tbody></table></div>}</> :
      <p role="status">{picks.some(p=>!(p.weight>0))?'权重无效，请输入正数。':missing+'，无法计算完整组合变化。'}</p>}
      <h3>各调仓日的两两重合度</h3>
      <p>列为与新加入账户比较的已选因子。按每只股票占各自净资产权重的较小值加总，现金不计入共同持仓。单日读数不能证明长期重复。</p>
      <div className="ho-scroll"><table className="multi-table"><thead><tr><th>执行日</th>{picks.slice(0,-1).map((p,i)=><th key={i}>{p.name}<small>{ids[i]?.id}</small></th>)}</tr></thead>
      <tbody>{archive.dates.map(d=><tr key={d}><td>{d}</td>{picks.slice(0,-1).map((_,i)=>{const v=overlap(at(i,d),at(latest,d));return <td key={i}>{v===null?missing:pct(v)}</td>})}</tr>)}</tbody></table></div>
      {picks.slice(0,-1).map((p,i)=>{
        const values=archive.dates.map(d=>overlap(at(i,d),at(latest,d))).filter((v):v is number=>v!==null)
        const high=values.filter(v=>v>=0.9).length
        return <p key={i}>{p.name} 与 {picks[latest].name}：{values.length} / {archive.dates.length} 期可比{values.length>0 && <>，范围 {pct(Math.min(...values))} 至 {pct(Math.max(...values))}，其中 {high} 期达到 90%{high>1?'，建议结合两条公式和其他窗口复核重复性':''}</>}。</p>
      })}
      <details><summary>核对已匹配账户的冻结公式</summary>{ids.map((m,i)=><p key={i}>{picks[i].name} · {m ? <code>{archive.accounts[m.id].expression}</code> : missing}</p>)}</details>
      <small>历史全市场模拟账户 · 高分取前 30 只 · 每 5 个交易日调仓 · 截至 {archive.asOf}。数据范围固定，不随草案股票池或调仓设置改变。</small>
    </>}
  </section>
}
