import { useState } from 'react'
import { HoldingOverlap } from './HoldingOverlap'
import snapshot from '../data/factorReplay20261209.json'

const rows = snapshot.records
const pct = (x: number) => (x > 0 ? '+' : '') + (x * 100).toFixed(2) + '%'
const sources = [...new Set(rows.map(row => row.source))].sort()
const families = [...new Set(rows.map(row => row.family))].sort((a,b) => a.localeCompare(b,'zh-CN'))
const cases = [
  {title:'20 日收益反转', ids:['qlib_alpha158_roc20','mined_41e60105df1e8a2a'],
    notes:['20 日前收盘价除以今日收盘价。过去涨得越少，得分越高。','从负的 20 日涨幅中减去同期量价相关系数。近期涨幅较低、量价相关较低的股票得分更高。'],
    takeaway:'两式都偏好近期弱势股。收益变换也有差异，账户表现的差距不能单独归因于量价相关项。'},
  {title:'日内动量与反转', ids:['qlib_alpha158_kmid','qlib_alpha158_open0'],
    notes:['日内涨幅越大，得分越高。','开盘价除以收盘价。日内表现越弱，得分越高。'],
    takeaway:'同一天、同一批股票，这两式的排序方向相反。各账户各自持有高分股票，收益不必互为相反数。'},
]
const stats = ['mined','Qlib 合计','Qlib Alpha158','Qlib Alpha360'].map(source => {
  const vals = rows.filter(r => source === 'Qlib 合计' ? r.source.startsWith('Qlib') : r.source === source).map(r=>r.ret).sort((a,b)=>a-b)
  const n=vals.length
  return {source,n,mean:vals.reduce((a,b)=>a+b,0)/n,median:(vals[Math.floor((n-1)/2)]+vals[Math.floor(n/2)])/2,win:vals.filter(x=>x>0).length}
})
export default function FactorReplayComparison(){
  const [example,setExample]=useState(0), [source,setSource]=useState(''), [family,setFamily]=useState(''),
    [query,setQuery]=useState(''), [order,setOrder]=useState('desc'), [page,setPage]=useState(1)
  const [baseId,setBaseId] = useState(''), [addedId,setAddedId] = useState('')
  const compared = [baseId,addedId].map(id=>rows.find(r=>r.id===id))
  const accountOptions = (other: string) => rows.map(r=><option key={r.id} disabled={r.id===other}>{r.id}</option>)
  const term=query.trim().toLowerCase()
  const filtered=rows.filter(r=>(!source||r.source===source)&&(!family||r.family===family)&&
    [r.id,r.expr,r.family,r.meaning].some(s=>s.toLowerCase().includes(term))).sort((a,b)=>(order==='desc'?b.ret-a.ret:a.ret-b.ret)||a.id.localeCompare(b.id))
  const totalPages=Math.max(1,Math.ceil(filtered.length/15)), selected=cases[example]
  return <section className="multi-work mf-replay" aria-label="因子历史回放对照">
    <div className="multi-kicker">单因子历史回放</div><h2>mined 与 Qlib 因子对照</h2>
    <p>{snapshot.start} 收盘至 {snapshot.end} 收盘 · 455 个独立账户 · 高分选前 30 只 · 每 5 个交易日调仓。区间净收益已计模拟交易成本。这里展示单因子账户，不能由此推算组合收益。</p>
    <h3>选择冻结账户比较持仓</h3>
    <p>从本批 455 个账户中选两个，按各 50% 的资金比例预览。这里的选择不会改动组合草案。</p>
    <div className="ho-controls"><label>已有账户 <select value={baseId} onChange={e=>setBaseId(e.target.value)}><option value="">请选择</option>{accountOptions(addedId)}</select></label>
    <label>新加入账户 <select value={addedId} onChange={e=>setAddedId(e.target.value)}><option value="">请选择</option>{accountOptions(baseId)}</select></label></div>
    {compared[0] && compared[1] && <HoldingOverlap picks={[compared[0],compared[1]].map(r=>({id:r.id,name:r.id,expression:r.expr,weight:1}))} />}
    <h3>两组在同一窗口的表现</h3>
    <div className="multi-table-wrap"><table className="multi-table"><thead><tr>{['因子来源','账户数','等权平均净收益','收益中位数','盈利账户'].map(x=><th key={x}>{x}</th>)}</tr></thead>
      <tbody>{stats.map(s=><tr key={s.source}><td>{s.source}</td><td>{s.n}</td><td>{pct(s.mean)}</td><td>{pct(s.median)}</td><td>{s.win} / {s.n}</td></tr>)}</tbody></table></div>
    <h3>公式如何决定选股方向</h3>
    <div className="mf-replay-controls" aria-label="选择公式示例">{cases.map((c,i)=><button type="button" key={c.title} aria-pressed={example===i} onClick={()=>setExample(i)}>{c.title}</button>)}</div>
    <div className="mf-replay-pair">{selected.ids.map((id,i)=>{const row=rows.find(r=>r.id===id)!
      return <article key={id}><span>{row.family}</span><h4>{id}</h4><code>{row.expr}</code><p>{selected.notes[i]}</p><b>区间净收益 {pct(row.ret)}</b></article>})}</div>
    <p>{selected.takeaway}</p>
    <h3>查找全部冻结表达式</h3>
    <div className="multi-filters"><label>回放来源<select value={source} onChange={e=>{setSource(e.target.value);setPage(1)}}><option value="">全部来源</option>{sources.map(s=><option key={s}>{s}</option>)}</select></label>
      <label>经济族群<select value={family} onChange={e=>{setFamily(e.target.value);setPage(1)}}><option value="">全部族群</option>{families.map(s=><option key={s}>{s}</option>)}</select></label>
      <label>编号或表达式<input value={query} placeholder="例如 roc20、corr、反转" onChange={e=>{setQuery(e.target.value);setPage(1)}} /></label>
      <label>区间收益排序<select value={order} onChange={e=>{setOrder(e.target.value);setPage(1)}}><option value="desc">从高到低</option><option value="asc">从低到高</option></select></label>
    </div>
    <div className="multi-bulk"><span role="status">匹配 {filtered.length} / {rows.length} 个因子</span><button onClick={()=>{setSource('');setFamily('');setQuery('');setPage(1);setOrder('desc')}}>重置对照筛选</button></div>
    {filtered.length ? <><div className="multi-table-wrap"><table className="multi-table"><thead><tr><th>因子与冻结表达式</th><th>经济族群</th><th>区间净收益</th></tr></thead><tbody>{filtered.slice((page-1)*15,page*15).map(r=><tr key={r.id}><td><strong>{r.id}</strong><code>{r.expr}</code></td><td>{r.family}{r.meaning&&<small>{r.meaning}</small>}</td><td className="num">{pct(r.ret)}</td></tr>)}</tbody></table></div>
      <div className="mf-replay-controls"><button disabled={page===1} onClick={()=>setPage(page-1)}>上一页</button><span>第 {page} / {totalPages} 页</span><button disabled={page===totalPages} onClick={()=>setPage(page+1)}>下一页</button></div></>:<p>没有匹配的因子。可以更换来源、族群或关键词。</p>}
    <p>来源为本期已验收账户账本和冻结公式。经济族群按表达式解释；不同窗口的同类变体可能选中相同股票。</p>
  </section>
}
