import { useWorkspace } from '../state'
import type { BranchFeedback, BranchRule, RunRecord } from '../lib/api'

const labels = {rankic:'RankIC', icir:'ICIR', turnover:'日均单边换手'}
const ops = {gt:'>', ge:'≥', lt:'<', le:'≤'}
export const ruleText = (r:BranchRule) => labels[r.metric] + ' 差值 ' + ops[r.op] + ' ' + r.threshold
export function rankicPlan(cap:string) {
  const criteria:BranchRule[]=[{metric:'rankic',op:'gt',threshold:0}]
  if(cap.trim()) {
    const threshold=Number(cap)/100
    if(!Number.isFinite(threshold) || threshold<0) throw new Error('换手增幅上限须为非负数（百分点）')
    criteria.push({metric:'turnover',op:'le',threshold})
  }
  return {criteria,expected_metric:criteria.map(ruleText).join('；'),falsifier:'对应差值未满足登记判据即否证该项预期。'}
}
const show = (v:unknown) => typeof v === 'string' ? v : JSON.stringify(v)
export function BranchFeedbackCard({receipt:r,factor}:{receipt:BranchFeedback;factor:RunRecord['factor']}) {
  const {goto,setPendingChatPrompt} = useWorkspace()
  const source = factor.data_source
  const universe = factor.universe
  return <section aria-label="父子实验回执" className="space-y-2 rounded border border-line p-3 text-sm">
    <h3 className="font-semibold">相对父版本，这次修改验证了什么？</h3>
    <div>父实验 {r.parent_id} <code>{r.parent_expression ?? '公式缺失'}</code></div>
    <div>子实验 {r.child_id} <code>{r.child_expression}</code></div>
    {r.edit && <div>{r.edit.operator} 回看窗口由 {r.edit.from} 日改为 {r.edit.to} 日</div>}
    <div>运行前预期　{show(r.expected)}</div><div>否证条件　{r.falsifier}</div>
    {r.rows.length>0 && <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr>
      {['登记判据（子减父）','父值','子值','差值','判定','依据'].map(t=><th key={t}>{t}</th>)}</tr></thead>
      <tbody>{r.rows.map((x,i)=><tr key={i}><td>{ruleText(x)}</td><td>{x.parent ?? '缺失'}</td><td>{x.child ?? '缺失'}</td>
        <td>{x.delta ?? '—'}</td><td>{x.status}</td><td>{x.reason || '同口径探索样本'}</td></tr>)}</tbody></table></div>}
    {r.rows.some(x=>x.metric==='turnover') && <p className="text-xs text-muted">换手按比例显示，差值 0.01 表示增加 1 个百分点。</p>}
    {r.note && <p>{r.note}</p>}
    <details><summary>比较区间、协议与成本依据</summary><pre className="overflow-auto whitespace-pre-wrap text-xs">{JSON.stringify(r.evidence,null,2)}</pre></details>
    {r.prompt_allowed && (source==='static'||source==='csmar') && (universe==='hs300'||universe==='zz1000'||universe==='a500'||universe==='all') &&
      <button className="text-brand underline" onClick={()=>{setPendingChatPrompt({operation:'explain',feedbackRunId:r.child_id,dataSource:source,universe});goto('chat')}}>继续迭代</button>}
  </section>
}
