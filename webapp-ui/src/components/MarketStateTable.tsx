import { useState } from 'react'

export type MarketStateRow = {date:string;close:number;state:string;training_end:string;confidence:number|null}
type SortKey = 'date' | 'close'

export function MarketStateTable({rows}:{rows:MarketStateRow[]}) {
  const [sort,setSort] = useState<{key:SortKey;ascending:boolean}>({key:'date',ascending:false})
  const ordered = [...rows].sort((a,b) => (sort.key === 'date' ? a.date.localeCompare(b.date) : a.close-b.close) * (sort.ascending ? 1 : -1))
  function toggle(key:SortKey) { setSort(previous=>({key,ascending:previous.key === key ? !previous.ascending : false})) }
  return <details className="d2-disclosure"><summary>查看图表数据 · {rows.length} 个交易日</summary>
    <div className="d2-table-scroll d2-market-table" role="region" tabIndex={0} aria-label="HMM 每日状态数据，可横向滚动">
      <table><caption className="sr-only">当前图表区间的指数收盘与当日状态；点击日期或收盘列表头可排序</caption><thead><tr>
        <th aria-sort={sort.key==='date'?(sort.ascending?'ascending':'descending'):'none'}><button type="button" onClick={()=>toggle('date')}>日期 {sort.key==='date'?(sort.ascending?'↑':'↓'):'↕'}</button></th>
        <th className="d2-number" aria-sort={sort.key==='close'?(sort.ascending?'ascending':'descending'):'none'}><button type="button" onClick={()=>toggle('close')}>收盘（点） {sort.key==='close'?(sort.ascending?'↑':'↓'):'↕'}</button></th>
        <th>当日状态</th><th className="d2-number">状态置信度</th><th>训练截止</th>
      </tr></thead><tbody>{ordered.map(row=><tr key={row.date}><td>{row.date}</td><td className="d2-number">{row.close.toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2})}</td><td>{row.state}</td><td className="d2-number">{row.confidence==null?'未确定':`${(row.confidence*100).toFixed(1)}%`}</td><td>{row.training_end}</td></tr>)}</tbody></table>
    </div>
  </details>
}
