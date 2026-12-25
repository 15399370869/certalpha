import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { StyleAttribution } from '../lib/api'

const variants = [
  ['raw','原始（共同样本）','#3876b8'], ['industry','行业中心化','#b45f21'],
  ['size','流通市值中性化','#27835e'], ['joint','行业＋市值','#945db3'],
] as const
const percent = (v?:number) => v == null ? '—' : (100*v).toFixed(2)+'%'
const pp = (v:number) => (v>0?'+':'')+(100*v).toFixed(2)+' 个百分点'

export function StyleAttributionPanel({result}:{result?:StyleAttribution|null}) {
  const data = (result?.dates ?? []).map((date,i)=>Object.fromEntries([
    ['date', date], ...variants.map(([key])=>[key,result?.legs?.[key]?.nav?.[i]])]))
  const coverage=result?.coverage
  const effects=result?.effects
  return <section className="space-y-3 rounded border border-line bg-panel2/30 p-4" aria-label="行业与市值业绩归因">
    <h3 className="text-sm font-semibold">行业与市值业绩归因</h3>
    {!result?.legs ? <p className="text-xs text-muted">{result?.reason ?? '这条历史记录尚无可核对的行业和市值对照账本。'}</p> : <>
      <p className="text-xs text-muted">{result.start} 至 {result.end} · 原交易设计与费用 · 同一股票池内有历史行业和流通市值的共同样本
        {coverage && <> · 覆盖 {coverage.matched.toLocaleString()} / {coverage.eligible.toLocaleString()} 个股票日</>}</p>
      {data.length>1 && variants.some(([k])=>result.legs?.[k]?.nav) && <div className="h-64" aria-label="四组扣费净值曲线">
        <ResponsiveContainer width="100%" height="100%"><LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.25}/><XAxis dataKey="date" tick={{fontSize:10}} minTickGap={40}/>
          <YAxis tick={{fontSize:11}} domain={['auto','auto']} width={48}/><Tooltip formatter={v=>Number(v).toFixed(4)}/><Legend/>
          {variants.filter(([k])=>result.legs?.[k]?.nav).map(([key,name,color])=><Line key={key} dataKey={key} name={name} stroke={color} dot={false} isAnimationActive={false}/>)}
        </LineChart></ResponsiveContainer></div>}
      <div className="overflow-x-auto"><table className="w-full text-left text-xs">
        <thead><tr>{['组合','累计毛收益','累计净收益','最大回撤','累计换手（倍）','RankIC（有效调仓日）'].map(title=><th key={title} className="p-1">{title}</th>)}</tr></thead>
        <tbody>{variants.map(([key,name])=>{const leg=result.legs?.[key]
          return <tr key={key} className="border-t border-line"><th className="p-1">{name}</th>{leg?.net==null
            ? <td colSpan={5}>{leg?.reason || '证据不足'}</td>
            : <><td>{percent(leg.gross)}</td><td>{percent(leg.net)}</td><td>{percent(leg.drawdown)}</td><td>{leg.turnover?.toFixed(2)}</td><td>{leg.rankic?.toFixed(4) ?? '—'}（{leg.ic_dates}）</td></>}</tr>})}</tbody>
      </table></div>
      {effects && <p className="text-sm">原始净收益 {percent(result.legs.raw.net)} 的分解：行业 {pp(effects.industry)}，市值 {pp(effects.size)}，双控制后保留 {pp(effects.remaining)}。</p>}
      {result.status==='partial' && <p className="text-xs text-warn">部分组合缺少完整账本。表中列出可核对的结果，行业与市值的加总归因暂时缺少证据。</p>}
      {effects && <div className="h-40" aria-label="累计净收益分解（百分点）">
        <ResponsiveContainer width="100%" height="100%"><BarChart layout="vertical" data={[
          {name:'行业贡献',points:100*effects.industry},{name:'市值贡献',points:100*effects.size},
          {name:'双控制后保留',points:100*effects.remaining}]}>
          <XAxis type="number" unit="pp" tick={{fontSize:10}}/><YAxis type="category" dataKey="name" width={90} tick={{fontSize:11}}/>
          <Tooltip formatter={v=>Number(v).toFixed(2)+' 个百分点'}/><ReferenceLine x={0} stroke="currentColor"/>
          <Bar dataKey="points" name="净收益分解" fill="#3876b8" isAnimationActive={false}/>
        </BarChart></ResponsiveContainer></div>}
      <details className="text-xs text-muted"><summary>计算口径与归因含义</summary>
        <p className="mt-2">每日收盘后按当时生效的 CSMAR P0218 行业大类去均值，市值使用当日流通市值的自然对数做截面回归。双控制同时去掉行业均值和行业内规模暴露，再按原策略选股并模拟成交。净值从 1 起算。</p>
        <p>分别按先行业后市值、先市值后行业计算累计净收益差，再取两种顺序的平均值。正值表示保留该暴露时模拟净收益较高，负值表示较低。差值包含持仓和费用变化，仅解释本次历史模拟。</p>
        {coverage && <p>原始有效信号中，缺行业 {coverage.missing_industry.toLocaleString()} 个股票日，缺市值 {coverage.missing_size.toLocaleString()} 个股票日，两项可能重叠。</p>}
      </details>
    </>}
  </section>
}
