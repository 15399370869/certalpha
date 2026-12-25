import { afterCommit } from '../lib/afterCommit'
import { useEffect, useState } from 'react'

type Row = Record<string, unknown>
type Evidence = { status?: string; reason?: string; n?: number; p_one_sided?: number; ci_lower?: number; ci_upper?: number }
type Payload = { status: string; reason?: string; error?: string; rows?: Row[]; dates?: string[];
  total?: number; sha256?: string; claim_boundary?: string;
  statistics?: Record<string, Evidence>; execution_evidence?: { state_conflicts?: unknown[] } }
const tables = { daily: '每日收益', trades: '买卖成交', positions: '每日持仓', orders: '委托与未成交', actions: '公司行动' }
type Table = keyof typeof tables
const columns: Record<Table, [string, string][]> = {
  daily: [['date','日期'],['equity_cents','总资产（元）'],['net_return','当日净收益率'],['net_pnl_cents','当日盈亏（元）'],['cash_cents','现金（元）'],['commission_cents','佣金（元）'],['stamp_tax_cents','印花税（元）'],['fill_count','成交笔数']],
  trades: [['date','日期'],['instrument','证券代码'],['side','买卖方向'],['fill_qty','成交股数'],['fill_price_cents','成交价（元）'],['notional_cents','成交额（元）'],['commission_cents','佣金（元）'],['stamp_tax_cents','印花税（元）']],
  positions: [['date','日期'],['instrument','证券代码'],['quantity','持仓股数'],['close_price_cents','估值价（元）'],['market_value_cents','市值（元）'],['unrealized_pnl_cents','未实现盈亏（元）'],['stale_mark','沿用前次估值']],
  orders: [['date','记录日期'],['instrument','证券代码'],['side','方向'],['intent_qty','委托股数'],['fill_qty','累计成交'],['outstanding_qty','待成交'],['cancelled_qty','取消股数'],['reason','原因']],
  actions: [['date','日期'],['instrument','证券代码'],['kind','行动类型'],['qty','涉及股数'],['cash_cents','现金变动（元）']],
}
function cell(key: string, value: unknown) {
  if (value == null) return '—'
  if (typeof value === 'number') {
    if (key.endsWith('_cents')) return (value / 100).toLocaleString('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    if (key === 'net_return') return `${(value * 100).toFixed(3)}%`
    return value.toLocaleString('zh-CN')
  }
  if (typeof value === 'boolean') return value ? '是' : '否'
  const zh: Record<string, string> = { BUY: '买入', SELL: '卖出', CASH_DIVIDEND: '现金分红', SPLIT: '送转股', DELISTING_WRITEOFF: '退市零回收情景', SUSPENDED: '停牌', LIMIT_UP: '涨停', LIMIT_DOWN: '跌停', HORIZON_EXPIRED: '超过订单期限', NONE: '无阻碍' }
  return zh[String(value)] ?? String(value)
}

function evidenceReason(reason: string) {
  const missing: Record<string, string> = {
    candidate_ids: '缺少候选试验清单，本项未计算；需补齐包含未入选和失败尝试的候选集合。',
    dates: '缺少统一评价日期，本项未计算；需补齐同口径日期序列。',
    journal: '缺少可核对的交易账本，本项未计算。',
    net_returns: '缺少配置净收益序列，本项未计算。',
  }
  const key = /^['"]([^'"]+)['"]$/.exec(reason)?.[1]
  return key ? (missing[key] || '评价输入字段不完整，本项未计算；技术详情见完整 JSON。') : reason
}

export function TradeJournalPanel({ runId, refreshKey }: { runId: string; refreshKey?: string }) {
  const [table, setTable] = useState<Table>('daily')
  const [day, setDay] = useState('')
  const [offset, setOffset] = useState(0)
  const [data, setData] = useState<Payload | null>(null)
  const [dataRun, setDataRun] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [retry, setRetry] = useState(0)
  const base = `/api/workspace/runs/${encodeURIComponent(runId)}/journal`
  useEffect(() => afterCommit(() => {
    const controller = new AbortController()
    setLoading(true); setError('')
    fetch(`${base}?table=${table}&date=${encodeURIComponent(day)}&offset=${offset}`, { signal: controller.signal })
      .then(async r => { const body = await r.json(); if (!r.ok) throw new Error(body.error || '读取失败'); return body as Payload })
      .then(body => { if (!controller.signal.aborted) { setData(body); setDataRun(runId) } })
      .catch(e => { if (!controller.signal.aborted) setError(String(e.message)) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }), [base, runId, table, day, offset, retry, refreshKey])
  const control = 'rounded border border-line bg-panel px-3 py-2 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand disabled:opacity-40'
  const labels: Record<string, string> = { pass: '达到本项阈值', fail: '本项不通过', insufficient: '条件不足', computed: '已计算（不等于通过）' }
  return <section className="rounded-lg border border-line bg-panel/60 p-4" aria-labelledby="trade-journal-title">
    <h2 id="trade-journal-title" className="font-semibold text-ink">每日交易与收益账本</h2>
    <p className="mt-1 text-xs text-muted">查看每天买卖了什么、持仓、费用与净收益。这里记录的是日线模拟成交。</p>
    {loading && <p role="status" className="mt-4 text-sm text-muted">正在读取并核对账本…</p>}
    {error && <div role="alert" className="mt-4 text-sm text-warn">{error} <button className={control} onClick={() => setRetry(v => v + 1)}>重试</button></div>}
    {!loading && !error && data?.status !== 'available' && <p className="mt-4 text-sm text-muted">{data?.reason || '本次运行尚未生成账本。'}</p>}
    {dataRun === runId && data?.status === 'available' && <>
      <p className="mt-3 border-l-2 border-warn pl-3 text-xs leading-relaxed text-muted">{data.claim_boundary}
        {!!data.execution_evidence?.state_conflicts?.length && <span className="block text-warn">发现 {data.execution_evidence.state_conflicts.length} 条退市与行情冲突，详见完整 JSON。</span>}
      </p>
      <div className="mt-4 flex flex-wrap gap-2" aria-label="账本表选择">
        {Object.entries(tables).map(([key, label]) => <button key={key} type="button" aria-pressed={table === key}
          className={`${control} ${table === key ? 'text-brand border-brand' : 'text-muted'}`}
          onClick={() => { setTable(key as Table); setOffset(0) }}>{label}</button>)}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <label className="text-sm text-muted">日期 <select className={control} value={day} onChange={e => { setDay(e.target.value); setOffset(0) }}>
          <option value="">全部日期</option>{data.dates?.map(d => <option key={d}>{d}</option>)}
        </select></label>
        <a className={`${control} text-brand`} href={`${base}?format=csv&table=${table}`} download>导出本表全部日期 CSV</a>
        <a className={`${control} text-brand`} href={`${base}?format=json`} download>导出完整账本 JSON</a>
      </div>
      <p className="mt-2 text-xs text-muted">页面金额为元；CSV 字段以 _cents 结尾的金额单位为分。滑点与冲击已包含在成交价中。委托表为每日状态，累计成交股数不能跨日相加。</p>
      <div className="mt-3 overflow-x-auto rounded border border-line" tabIndex={0} aria-busy={loading} aria-label={`${tables[table]}，可横向滚动`}>
        <table className="w-full whitespace-nowrap text-xs tabular-nums">
          <caption className="sr-only">{tables[table]}，共 {data.total} 条</caption>
          <thead className="bg-panel text-muted"><tr>{columns[table].map(([key, label]) => <th key={key} scope="col" className="px-3 py-3 text-left font-medium">{label}</th>)}</tr></thead>
          <tbody>{!loading && !error && data.rows?.map((r, i) => <tr key={i} className="border-t border-line">{columns[table].map(([key]) => <td key={key} className="px-3 py-2 text-ink">{cell(key, r[key])}</td>)}</tr>)}</tbody>
        </table>
        {!loading && !error && !data.rows?.length && <p className="p-4 text-sm text-muted">此日期没有{tables[table]}记录；无成交不表示收益率为零。</p>}
      </div>
      <div className="mt-3 flex items-center gap-3 text-xs text-muted">
        <button className={`${control} ${loading || offset === 0 ? 'opacity-40' : ''}`}
          aria-disabled={loading || offset === 0}
          onClick={() => { if (!loading && offset > 0) setOffset(v => Math.max(0, v - 100)) }}>上一页</button>
        <span>{loading || error ? '记录核对中' : `${data.total ? `${offset + 1}–${Math.min(offset + 100, data.total)}` : '0'} / ${data.total} 条`}</span>
        <button className={`${control} ${loading || offset + 100 >= (data.total || 0) ? 'opacity-40' : ''}`}
          aria-disabled={loading || offset + 100 >= (data.total || 0)}
          onClick={() => { if (!loading && offset + 100 < (data.total || 0)) setOffset(v => v + 100) }}>下一页</button>
      </div>
      {data.statistics && <details className="mt-4 text-sm"><summary className="cursor-pointer py-2 text-ink">统计检验与证据缺口</summary>
        <ul className="space-y-2 text-xs text-muted">{[['ic','方向化 IC / HAC'],['net_return','净日收益 / HAC'],['block_bootstrap','区块 Bootstrap'],['fdr','完整集合 FDR'],['dsr','净策略 DSR'],['pbo','配置选择 PBO'],['reality_check','Reality Check 类检验']].map(([key,label]) => {
          const s = data.statistics?.[key]; return <li key={key}><strong>{label}：</strong>{labels[s?.status || ''] || '未计算'}{s?.reason && ` · ${evidenceReason(s.reason)}`}
            {s?.ci_lower != null && s?.ci_upper != null && ` · 均值区间 [${s.ci_lower.toFixed(6)}, ${s.ci_upper.toFixed(6)}]`}</li>
        })}</ul><p className="mt-2 text-xs text-warn">本结果不构成独立确认。缺少完整试验集合或独立样本时不能正式放行。</p>
      </details>}
      <p className="mt-3 break-all font-mono text-[10px] text-muted">账本 SHA256：{data.sha256}</p>
    </>}
  </section>
}
