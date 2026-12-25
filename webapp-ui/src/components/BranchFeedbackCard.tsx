import { StyleComparison } from './StyleComparison'
import { useWorkspace } from '../state'
import type { BranchFeedback, RunRecord } from '../lib/api'

import { ruleText } from '../lib/branchRules'

const show = (v:unknown) => typeof v === 'string' ? v : JSON.stringify(v)
const metricValue = (v:number|null) => v == null ? '缺失' : v !== 0 && Math.abs(v)<1e-6 ? v.toExponential(3) : String(Number(v.toFixed(6)))
export function BranchFeedbackCard({receipt:r,factor}:{receipt:BranchFeedback;factor:RunRecord['factor']}) {
  const {goto,setPendingChatPrompt} = useWorkspace()
  const source = factor.data_source
  const universe = factor.universe
  const pair = r.paired
  const ci = pair?.inference
  return <section aria-label="父子实验回执" className="space-y-2 rounded border border-line p-3 text-sm">
    <h3 className="font-semibold">相对父版本，这次修改验证了什么？</h3>
    <div>父实验 {r.parent_id} <code>{r.parent_expression ?? '公式缺失'}</code></div>
    <div>子实验 {r.child_id} <code>{r.child_expression}</code></div>
    {r.edit && <div>{r.edit.operator} 回看窗口由 {r.edit.from} 日改为 {r.edit.to} 日</div>}
    {r.assessment && <div className={'space-y-1 rounded border p-3 ' + (r.assessment.category==='tradeoff' ? 'border-warn/60 bg-warn/10' : 'border-line bg-bg')}>
      <strong>{r.assessment.title}</strong>
      {r.assessment.cautions.length>0 && <p>{r.assessment.cautions.join(' ')}</p>}
      <p className="text-xs text-muted">{r.assessment.guidance}</p>
    </div>}
    {pair?.dates && <div className="space-y-1 rounded border border-line bg-bg p-2">
      <strong>{pair.mode==='replay'?'本轮重算父子公式':'归档配对'} · 共同样本</strong>
      <p>{pair.start && pair.end && `${pair.start} 至 ${pair.end} · `}{pair.dates} 个交易日 · {pair.cells} 个证券日</p>
      {pair.original_dates && <p>配对前有效天数，父版 {pair.original_dates[0]} 天，子版 {pair.original_dates[1]} 天。</p>}
      {pair.original_cells && pair.cells!=null && <p>配对剔除的证券日，父版 {pair.original_cells[0]-pair.cells} 个，子版 {pair.original_cells[1]-pair.cells} 个。</p>}
      {pair.rankic && <p>父版 RankIC {pair.rankic[0].toFixed(6)}，子版 {pair.rankic[1].toFixed(6)}，差值 {pair.rankic_delta?.toFixed(6)}。</p>}
      {pair.style && <StyleComparison data={pair.style} cases={[{run_id:"parent",name:"父实验"},{run_id:"child",name:"子实验"}]} baseline="parent"/>}
      {pair.original_rankic_delta!=null && pair.sample_effect!=null && <p>各自样本的 RankIC 差值 {pair.original_rankic_delta.toFixed(6)}，扣除共同样本差值后剩余 {pair.sample_effect.toFixed(6)}。该差额反映日期或证券覆盖的变化。</p>}
      {pair.segments?.length===3 && <details><summary className="cursor-pointer">按交易日分三段查看 RankIC 差值</summary>
        {pair.segments.map(s=><p key={s.start}>{s.start} 至 {s.end} · {s.days} 日 · {s.rankic_delta.toFixed(6)}</p>)}
      </details>}
      {pair.turnover?.values && <p>共同信号期 {pair.turnover.start} 至 {pair.turnover.end}（{pair.turnover.days} 日），每日在共同可选股票中取前 {pair.turnover.top_n} 只。日均单边换手由 {(pair.turnover.values[0]*100).toFixed(3)}% 变为 {(pair.turnover.values[1]*100).toFixed(3)}%，变化 {((pair.turnover.values[1]-pair.turnover.values[0])*100).toFixed(3)} 个百分点。首日及零换手日计入均值。</p>}
      {pair.turnover?.reason && <p>换手证据不足，{pair.turnover.reason}</p>}
      {pair.icir && <p>父版 ICIR {pair.icir[0]?.toFixed(4)??'不可算'}，子版 {pair.icir[1]?.toFixed(4)??'不可算'}。</p>}
      {ci && <p>{ci.ci_lower!=null && ci.ci_upper!=null
        ? `RankIC 差值的 HAC 95% 置信区间 [${ci.ci_lower.toFixed(6)}, ${ci.ci_upper.toFixed(6)}]`
        : `RankIC 差值置信区间暂不可算，${ci.reason}`}</p>}
      <p className="text-xs text-muted">判定仅反映是否满足登记的差值条件。样本内提高不代表统计显著或样本外有效。</p>
      {r.assessment?.category!=='missing_net' && pair.net_return && pair.net_delta!=null && <p>{pair.net_start} 至 {pair.net_end} 模拟累计净收益，父版 {(pair.net_return[0]*100).toFixed(3)}%，子版 {(pair.net_return[1]*100).toFixed(3)}%，相差 {(pair.net_delta*100).toFixed(3)} 个百分点。</p>}
      {pair.net_reason && <p>模拟净收益暂不可比，{pair.net_reason}</p>}
    </div>}
    <div>运行前预期　{show(r.expected)}</div><div>否证条件　{r.falsifier}</div>
    {r.rows.length>0 && <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr>
      {['登记判据（子减父）','原始父 / 子','比较父值','比较子值','差值','判定','依据'].map(t=><th key={t}>{t}</th>)}</tr></thead>
      <tbody>{r.rows.map((x,i)=><tr key={i}><td>{ruleText(x)}</td><td>{x.original?.map(metricValue).join(' / ')??'未登记'}</td><td>{metricValue(x.parent)}</td><td>{metricValue(x.child)}</td>
        <td>{x.delta==null ? '—' : metricValue(x.delta)}</td><td>{x.status}</td><td>{x.reason || '同口径探索样本'}</td></tr>)}</tbody></table></div>}
    {r.rows.some(x=>x.metric==='turnover') && <p className="text-xs text-muted">换手按比例显示，差值 0.01 表示增加 1 个百分点。</p>}
    {r.note && <p>{r.note}</p>}
    <details><summary>比较区间、协议与成本依据</summary><pre className="overflow-auto whitespace-pre-wrap text-xs">{JSON.stringify({evidence:r.evidence,paired:pair},null,2)}</pre></details>
    {r.prompt_allowed && (source==='static'||source==='csmar') && (universe==='hs300'||universe==='zz1000'||universe==='a500'||universe==='all') &&
      <button className="text-brand underline" onClick={()=>{setPendingChatPrompt({operation:'explain',feedbackRunId:r.child_id,dataSource:source,universe});goto('chat')}}>继续迭代</button>}
  </section>
}
