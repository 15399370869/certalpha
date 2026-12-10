import type { StrategyObservation, StrategyTaskParameters } from '../lib/api'
import { strategyChoices } from '../lib/strategyTask'
import type { StrategyDraft } from '../lib/strategyTask'

export function StrategyScope({ enabled, setEnabled, draft, setDraft, locked, fixed, standalone }: {
  enabled: boolean; setEnabled: (v: boolean) => void; draft: StrategyDraft; setDraft: (v: StrategyDraft) => void
  locked: boolean; fixed?: StrategyTaskParameters; standalone?: boolean
}) {
  if (fixed) {
    const stocks = Array.isArray(fixed.stocks) ? fixed.stocks.join(' / ') : ''
    const strategies = Array.isArray(fixed.strategies) ? fixed.strategies : []
    const asOf = fixed.as_of ? new Date(fixed.as_of) : null
    const asOfText = asOf && Number.isFinite(asOf.getTime()) ? asOf.toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai' }) : '待核实'
    return <div className="rounded border border-line bg-panel2 px-3 py-2 text-xs leading-6">
      <strong>策略问股 · 已固定范围</strong><span className="ml-2">{stocks || '股票待核实'} · {fixed.signal_date || '信号日期待核实'} · 持有 {fixed.horizon_sessions ?? '待核实'} 个交易日</span>
      <p className="text-muted">{strategies.map(k => strategyChoices.find(([id]) => id === k)?.[1] || k).join('、') || '策略待核实'} · 截至 {asOfText}（北京时间）</p>
    </div>
  }
  const Scope = standalone ? 'section' : 'details'
  return <Scope className="rounded border border-line bg-panel px-3 py-2">
    {!standalone && <><summary className="cursor-pointer text-sm">策略问股范围 <span className="text-xs text-muted">{locked ? '请新建会话设置' : '可选 · 只读条件观察'}</span></summary>
    <label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={enabled} disabled={locked}
      onChange={e => setEnabled(e.target.checked)} />启用策略问股</label></>}
    {enabled && <fieldset disabled={locked} className="mt-3 space-y-3 text-sm">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <label className="col-span-2">{standalone ? '股票名称或代码（最多 4 个）' : 'A 股代码（最多 4 个）'}<input className="rounded border border-line bg-panel p-2 mt-1 w-full" value={draft.stocks} maxLength={40}
          placeholder="600519,000858" onChange={e => setDraft({ ...draft, stocks: e.target.value })} /></label>
        <label>信号交易日<input type="date" className="rounded border border-line bg-panel p-2 mt-1 w-full" value={draft.date} onChange={e => setDraft({ ...draft, date: e.target.value })} /></label>
        <label>分析日期<input type="date" className="rounded border border-line bg-panel p-2 mt-1 w-full" value={draft.analysisDate} onChange={e => setDraft({ ...draft, analysisDate: e.target.value })} /></label>
        <label>分析时间（北京时间）<input type="time" className="rounded border border-line bg-panel p-2 mt-1 w-full" value={draft.time} onChange={e => setDraft({ ...draft, time: e.target.value })} /></label>
      </div>
      <div className="flex flex-wrap items-center gap-4"><label>预期持有期 <input type="number" className="rounded border border-line bg-panel p-2 mx-1 w-20" min={1} max={252}
        value={draft.horizon} onChange={e => setDraft({ ...draft, horizon: Number(e.target.value) })} />个交易日</label>
        {strategyChoices.map(([id, label]) => <label key={id} className="flex items-center gap-1.5"><input type="checkbox" checked={draft.strategies.includes(id)}
          onChange={e => setDraft({ ...draft, strategies: e.target.checked ? [...draft.strategies, id] : draft.strategies.filter(k => k !== id) })} />{label}</label>)}
      </div>
      <p className="text-xs leading-6 text-muted">信号交易日选择行情日期，分析日期选择实际查看时点。{standalone ? "每次查询独立评估。" : "发送后固定范围，更换条件请新建会话。"}行情须具备来源、版本和到达凭证。</p>
    </fieldset>}
  </Scope>
}

const labels: Record<string, string> = { data_insufficient: '数据不足', observation_only: '条件观察', trade_blocked: '停牌受阻',
  reversal_setup: '出现历史下跌条件', not_triggered: '反转条件未触发', requires_cross_section_comparison: '需要横截面比较',
  above_ma20: '高于 20 日均线', at_or_below_ma20: '不高于 20 日均线', undetermined: '无法判断' }
export function StrategyEvidence({ result }: { result: StrategyObservation }) {
  return <section aria-label="策略证据与缺口" className="my-3 rounded border border-line bg-panel p-4 text-sm leading-6">
    <p className="font-medium">策略证据与缺口 · {result.parameters.signal_date}</p>
    {result.missing.map((m, i) => <p key={i} className="text-bad">{m}</p>)}
    {result.observations.length > 0 && <div className="mt-2 overflow-x-auto"><table className="w-full text-left text-xs">
      <thead><tr className="border-b border-line"><th className="py-2 pr-4">标的 / 策略</th><th className="pr-4">状态 / 条件</th><th>证据与缺口</th></tr></thead>
      <tbody>{result.observations.map(row => <tr key={`${row.stock}-${row.strategy}`} className="border-b border-line align-top">
        <td className="py-2 pr-4">{row.stock}<br />{row.name}</td><td className="py-2 pr-4">{labels[row.status] || row.status}<br />{labels[row.direction] || row.direction}
          {row.value !== null && <p>因子值 {row.value.toPrecision(5)}</p>}</td>
        <td className="py-2">{row.conditions_met.map((v,i) => <p key={`met-${i}`}>{v}</p>)}{row.conditions_missed.map((v,i) => <p key={`miss-${i}`} className="text-bad">{v}</p>)}</td>
      </tr>)}</tbody></table></div>}
    <p className="mt-2 text-xs text-muted">各策略描述不同机制，不按多数票合成买卖结论。当前观察尚未完成成本后回测、账户可交易检查或严格确认。</p>
    <details className="mt-2 text-xs text-muted"><summary className="cursor-pointer">来源与版本凭证</summary>
      <dl className="break-all">{Object.entries(result.evidence).map(([k,v]) => <div key={k}><dt className="inline">{k}：</dt><dd className="inline">{v}</dd></div>)}</dl>
      <p className="break-all">任务 {result.task_hash}<br />证据 {result.evidence_hash}</p></details>
  </section>
}
