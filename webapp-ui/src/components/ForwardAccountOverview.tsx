import { useEffect, useRef, useState } from 'react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

type Metrics = {
  start: string
  end: string
  execution_days: number
  sessions_sha256: string
  net_return: number
  max_drawdown: number
  turnover: number
  cost_cny: number
  fill_count: number
  blocked_buys: number
  blocked_sells: number
  rankic_days: number
  rankic: number | null
  ann_vol: number | null
  sharpe: number | null
}

type Account = {
  id: string
  expression: string
  direction: number
  valid_signals: number
  failed_signals: number
  metrics: Metrics | null
  settlement_sha256: string | null
  settlement_failed: boolean
}

type JournalRow = {
  date: string
  instrument: string
  side: string
  fill_qty: number | null
  status?: string
  reason?: string
  fill_price_cents?: number
}

type Detail = Account & {
  journal: {
    daily: { date: string; equity_cny: number }[]
    orders: JournalRow[]
    trades: JournalRow[]
    order_count: number
    trade_count: number
  } | null
}

type Snapshot = {
  status: 'ready' | 'data_blocked' | 'not_mounted' | 'invalid_artifacts' | 'not_found'
  account_count?: number
  attempt?: { day: string; status: string; reason: string | null } | null
  scope?: {
    contract_sha256: string
    protocol_ref: string
    universe_rule: string
    first_signal_date: string
    data_day: string | null
    data_sha256: string | null
    simulation_scope: string
    execution: { top_n: number; capital_cny: number; rebalance_days: number; participation_rate: number }
  }
  accounts?: Account[]
  detail?: Detail | null
}

const PAGE_SIZE = 20
const empty = '—'
const percent = (value: number) => (value * 100).toFixed(2) + '%'
const decimal = (value: number) => value.toFixed(3)
const yuan = (value: number) => value.toLocaleString('zh-CN', { maximumFractionDigits: 2 }) + ' 元'
const metricFields = [
  { key: 'net_return', label: '累计净收益', format: percent, difference: (v: number) => (v * 100).toFixed(2) + ' 个百分点' },
  { key: 'max_drawdown', label: '最大回撤', format: percent, difference: (v: number) => (v * 100).toFixed(2) + ' 个百分点' },
  { key: 'turnover', label: '累计换手', format: percent, difference: (v: number) => (v * 100).toFixed(2) + ' 个百分点' },
  { key: 'cost_cny', label: '累计成本', format: yuan, difference: yuan },
] as const

const control = 'min-h-10 rounded-md border border-line bg-panel2 px-3 py-2 text-sm text-ink focus-visible:outline-2 focus-visible:outline-brand disabled:opacity-50'
const cell = 'px-3 py-2.5 align-top'
const numberCell = cell + ' whitespace-nowrap text-right tabular-nums'

function accountState(account: Account) {
  if (account.settlement_failed) return '结算受阻'
  if (account.metrics) return account.metrics.fill_count ? '已有模拟成交' : '已结算，暂无成交'
  return account.valid_signals ? '等待首个执行日' : '等待有效信号'
}

async function readAccounts(signal: AbortSignal, account?: string): Promise<Snapshot> {
  const query = account === undefined ? '' : '?' + new URLSearchParams({ account })
  const response = await fetch('/api/workspace/forward-accounts' + query, { signal, cache: 'no-store' })
  if (!response.ok && response.status !== 503 && response.status !== 404) throw new Error('request failed')
  return response.json()
}

function evidenceLabel(snapshot: Snapshot) {
  if (snapshot.status === 'invalid_artifacts') return '前向账本或冻结合约校验失败，请检查活动工件。'
  if (snapshot.status === 'not_mounted') return '当前工作台未挂载前向账户活动工件。'
  if (snapshot.status === 'not_found') return '该因子不在当前活动合约中，请刷新账户总览。'
  return '暂时无法读取前向账户，请重试。'
}

function Scope({ scope }: { scope: NonNullable<Snapshot['scope']> }) {
  return <details className="text-sm text-muted">
    <summary className="cursor-pointer py-1.5">查看冻结口径</summary>
    <dl className="mt-2 grid gap-x-5 gap-y-2 sm:grid-cols-[auto_1fr]">
      <dt>股票池</dt><dd className="text-ink">逐日沪深 A 股交易所名单，剔除退市标的，保留已有持仓记录</dd>
      <dt>执行与成本</dt><dd className="text-ink">{scope.protocol_ref} · 每账户 {yuan(scope.execution.capital_cny)} · 持股数 {scope.execution.top_n} · 每 {scope.execution.rebalance_days} 个交易日调仓 · 参与率 {percent(scope.execution.participation_rate)}</dd>
      <dt>首个信号日</dt><dd>{scope.first_signal_date}</dd>
      <dt>冻结合约 SHA-256</dt><dd className="break-all font-mono">{scope.contract_sha256}</dd>
      <dt>最新输入回执 SHA-256</dt><dd className="break-all font-mono">{scope.data_sha256 ?? empty}</dd>
    </dl>
  </details>
}

function Compare({ accounts }: { accounts: [Account, Account] }) {
  const [left, right] = accounts
  const a = left.metrics
  const b = right.metrics
  const aligned = a && b && a.start === b.start && a.end === b.end && a.sessions_sha256 === b.sessions_sha256
  const period = (m: Metrics | null) => m ? m.start + ' 至 ' + m.end + ' · ' + m.execution_days + ' 日' : '暂无执行日'
  return <section aria-label="账户并排比较" className="space-y-2 border-t border-line pt-4">
    <h3 className="font-semibold text-ink">账户并排比较</h3>
    <p className="text-xs text-muted">{aligned ? '同一冻结合约及执行日期。差值为右侧减左侧。' : '一侧缺少执行指标，或两侧执行日期不一致。当前仅并排展示。'}</p>
    <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="比较表，可横向滚动">
      <table className="w-full min-w-[36rem] text-sm">
        <thead className="border-b border-line bg-panel2 text-left"><tr><th scope="col" className={cell}>比较项</th><th scope="col" className={cell}>{left.id}</th><th scope="col" className={cell}>{right.id}</th><th scope="col" className={cell}>差值</th></tr></thead>
        <tbody className="divide-y divide-line">
          <tr><th scope="row" className={cell + ' text-left'}>冻结公式</th><td className={cell + ' max-w-64 break-all font-mono text-xs'}>{left.expression}</td><td className={cell + ' max-w-64 break-all font-mono text-xs'}>{right.expression}</td><td className={cell}>{empty}</td></tr>
          <tr><th scope="row" className={cell + ' text-left'}>执行区间</th><td className={cell}>{period(a)}</td><td className={cell}>{period(b)}</td><td className={cell}>{empty}</td></tr>
          {metricFields.map(({ key, label, format, difference }) => <tr key={key}><th scope="row" className={cell + ' text-left'}>{label}</th><td className={cell + ' tabular-nums'}>{a ? format(a[key]) : empty}</td><td className={cell + ' tabular-nums'}>{b ? format(b[key]) : empty}</td><td className={cell + ' tabular-nums'}>{aligned ? difference(b[key] - a[key]) : empty}</td></tr>)}
        </tbody>
      </table>
    </div>
  </section>
}

function JournalTable({ rows, title, total, isTrade }: { rows: JournalRow[]; title: string; total: number; isTrade?: boolean }) {
  return <details className="text-sm">
    <summary className="cursor-pointer py-2">{title} · {total} 条{total > rows.length && '，显示最近 ' + rows.length + ' 条'}</summary>
    {!rows.length ? <p className="py-2 text-muted">暂无记录。</p> :
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={title}>
        <table className="w-full min-w-[30rem] text-left text-xs">
          <thead><tr>{['日期', '证券', '方向', '成交数量', isTrade ? '成交价' : '状态及原因'].map(label => <th scope="col" key={label} className={cell}>{label}</th>)}</tr></thead>
          <tbody className="divide-y divide-line">{rows.map((row, i) => <tr key={i}>
            <td className={cell}>{row.date}</td><td className={cell}>{row.instrument}</td>
            <td className={cell}>{row.side === 'BUY' ? '买入' : row.side === 'SELL' ? '卖出' : row.side}</td><td className={cell}>{row.fill_qty ?? empty}</td>
            <td className={cell}>{isTrade ? (row.fill_price_cents == null ? empty : yuan(row.fill_price_cents / 100)) : [row.status, row.reason].filter(Boolean).join(' · ')}</td>
          </tr>)}</tbody>
        </table>
      </div>}
  </details>
}

function AccountDetail({ account, expectedScope }: { account: Account; expectedScope: NonNullable<Snapshot['scope']> }) {
  const [result, setResult] = useState<Snapshot | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    void readAccounts(controller.signal, account.id).then(setResult).catch(() => {
      if (!controller.signal.aborted) setError(true)
    })
    return () => controller.abort()
  }, [account.id])

  if (error) return <p role="alert">账户明细读取失败。收起后可重新展开。</p>
  if (!result) return <p role="status">正在读取账户明细…</p>
  const detail = result.detail
  if (!detail || !result.scope) return <p role="alert">{evidenceLabel(result)}</p>
  if (result.scope.contract_sha256 !== expectedScope.contract_sha256 ||
      result.scope.data_sha256 !== expectedScope.data_sha256 ||
      detail.settlement_sha256 !== account.settlement_sha256) {
    return <p role="status">活动合约或账本版本已更新，请刷新总览后查看明细。</p>
  }
  const m = detail.metrics
  const journal = detail.journal
  return <section aria-label={account.id + ' 账户详情'} className="min-w-0 space-y-3">
    <h4 className="font-semibold text-ink">{account.id} · {accountState(detail)}</h4>
    <p className="break-all font-mono text-xs">{detail.expression}</p>
    <p className="text-xs text-muted">原公式{detail.direction === 1 ? '高分买入' : '低分买入'} · {result.scope.protocol_ref}</p>
    {m && journal ? <>
      <p className="text-xs text-muted">{m.start} 至 {m.end} · {m.execution_days} 个执行日 · 受阻买入 {m.blocked_buys} 笔 · 受阻卖出 {m.blocked_sells} 笔</p>
      <p className="text-xs text-muted">
        调仓日 RankIC {m.rankic === null ? '暂无有效成熟标签' : decimal(m.rankic) + '（' + m.rankic_days + ' 个有效日）'}
        {' · '}年化波动率 {m.ann_vol === null ? '满 20 个执行日显示' : percent(m.ann_vol)}
        {' · '}描述性 Sharpe {m.sharpe === null ? (m.execution_days < 60 ? '满 60 个执行日显示' : '波动为零，无法计算') : decimal(m.sharpe)}
      </p>
      <h5 className="text-sm font-semibold">模拟权益（元）</h5>
      <div className="h-52 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={journal.daily} accessibilityLayer>
            <XAxis dataKey="date" minTickGap={36} tick={{ fontSize: 11 }} />
            <YAxis domain={['auto', 'auto']} width={68} tick={{ fontSize: 11 }} />
            <Tooltip formatter={value => yuan(Number(value))} contentStyle={{ background: 'var(--color-panel)', color: 'var(--color-ink)' }} />
            <Line type="linear" name="模拟权益" dataKey="equity_cny" stroke="var(--color-brand)" strokeWidth={2} dot={journal.daily.length < 3} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <JournalTable rows={journal.orders} title="未完全成交订单" total={journal.order_count} />
      <JournalTable rows={journal.trades} title="模拟成交" total={journal.trade_count} isTrade />
    </> : <p className="text-sm text-muted">尚无已结算的执行日，等待合格输入和后续交易日。</p>}
  </section>
}

export function ForwardAccountOverview() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [failed, setFailed] = useState(false)
  const [generation, setGeneration] = useState(0)
  const [filter, setFilter] = useState('')
  const [stateFilter, setStateFilter] = useState('')
  const [page, setPage] = useState(0)
  const [opened, setOpened] = useState<string | null>(null)
  const [selected, setSelected] = useState<string[]>([])
  const detailRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (opened) detailRef.current?.scrollIntoView({ block: 'nearest' })
  }, [opened])

  useEffect(() => {
    const controller = new AbortController()
    void readAccounts(controller.signal).then(setSnapshot).catch(() => {
      if (!controller.signal.aborted) setFailed(true)
    })
    return () => controller.abort()
  }, [generation])

  function refresh() {
    setSnapshot(null)
    setFailed(false)
    setOpened(null)
    setSelected([])
    setPage(0)
    setGeneration(value => value + 1)
  }

  const scope = snapshot?.scope
  const accounts = snapshot?.accounts ?? []
  const filtered = accounts.filter(account =>
    account.id.toLowerCase().includes(filter.trim().toLowerCase()) &&
    (!stateFilter || accountState(account) === stateFilter))
  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const a = accounts.find(account => account.id === selected[0])
  const b = accounts.find(account => account.id === selected[1])
  const openedAccount = accounts.find(account => account.id === opened)

  return <section aria-labelledby="forward-account-heading" className="space-y-4 rounded-xl border border-line bg-panel p-4 sm:p-5">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div><h2 id="forward-account-heading" className="font-semibold text-ink">冻结因子前向账户总览</h2>
        <p className="mt-1 text-sm text-muted">按同一冻结协议观察各因子的独立模拟账户。可选两个账户并排查看。</p>
      </div>
      <button type="button" className={control} onClick={refresh} disabled={!snapshot && !failed}>刷新账本</button>
    </div>
    {failed && <p role="alert" className="text-sm text-warn">暂时无法读取前向账户，请刷新重试。</p>}
    {!snapshot && !failed && <p role="status" className="text-sm text-muted">正在读取活动账本…</p>}
    {snapshot && !scope && <p role={snapshot.status === 'invalid_artifacts' ? 'alert' : 'status'} className="text-sm text-muted">{evidenceLabel(snapshot)}</p>}
    {snapshot && scope && <>
      <div className="flex flex-wrap gap-x-6 gap-y-2 border-y border-line py-3 text-sm tabular-nums">
        <span>冻结账户 <strong>{snapshot.account_count}</strong></span>
        <span>已结算 <strong>{accounts.filter(account => account.metrics).length}</strong></span>
        <span>数据截至 <strong>{scope.data_day ?? '暂无已准入数据'}</strong></span>
      </div>
      {snapshot.status === 'data_blocked' && <p role="status" className="text-sm text-warn">
        {snapshot.attempt?.day} 的数据尚未通过准入。表中指标截至各账户最近一次结算。
        {snapshot.attempt?.reason && <span className="block text-xs">
          {snapshot.attempt.reason === 'MISSING_OR_CONFLICTING_HISTORY_ADJUSTMENT_SETTLEMENT_EVIDENCE'
            ? '历史行情、复权或结算证据存在缺口或冲突。'
            : <>原因代码 <span className="break-all font-mono">{snapshot.attempt.reason}</span></>}
        </span>}
      </p>}
      <Scope scope={scope} />
      {a && b && <Compare accounts={[a, b]} />}
      <div className="flex flex-wrap items-end gap-3">
        <label className="grid gap-1 text-xs text-muted">因子编号
          <input type="search" className={control} value={filter} onChange={event => { setFilter(event.target.value); setPage(0); setOpened(null) }} />
        </label>
        <label className="grid gap-1 text-xs text-muted">账户状态
          <select className={control} value={stateFilter} onChange={event => { setStateFilter(event.target.value); setPage(0); setOpened(null) }}>
            <option value="">全部状态</option>
            {['等待有效信号', '等待首个执行日', '结算受阻', '已结算，暂无成交', '已有模拟成交'].map(label => <option key={label}>{label}</option>)}
          </select>
        </label>
        <p role="status" className="pb-2 text-xs text-muted">匹配 {filtered.length} 个 · 已选 {selected.length}/2</p>
        {selected.length > 0 && <button type="button" className={control} onClick={() => setSelected([])}>清除对比</button>}
      </div>
      {!filtered.length ? <p className="py-3 text-sm text-muted">当前筛选下没有账户。</p> :
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="前向账户表，可横向滚动">
          <table className="w-full min-w-[49rem] text-left text-sm">
            <thead className="bg-panel2 text-xs text-muted"><tr>
              <th scope="col" className={cell}>对比</th><th scope="col" className={cell}>因子</th><th scope="col" className={cell}>账户状态</th>
              <th scope="col" className={numberCell}>有效 / 失败信号日</th>
              {metricFields.map(field => <th key={field.key} scope="col" className={numberCell}>{field.label}</th>)}
            </tr></thead>
            <tbody className="divide-y divide-line">
              {filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map(account =>
                <tr key={account.id}>
                  <td className={cell}><label className="flex min-h-10 min-w-10 items-center justify-center">
                    <input type="checkbox" className="h-4 w-4 accent-brand" aria-label={'对比 ' + account.id}
                      checked={selected.includes(account.id)} disabled={selected.length === 2 && !selected.includes(account.id)}
                      onChange={event => setSelected(event.target.checked ? [...selected, account.id] : selected.filter(id => id !== account.id))} />
                  </label></td>
                  <th scope="row" className={cell + ' text-left font-medium'}><button type="button" className="text-brand underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-brand"
                    aria-expanded={opened === account.id} aria-controls="forward-account-detail"
                    onClick={() => setOpened(opened === account.id ? null : account.id)}>{account.id}</button></th>
                  <td className={cell}>{accountState(account)}</td>
                  <td className={numberCell}>{account.valid_signals} / {account.failed_signals}</td>
                  {metricFields.map(({ key, format }) => <td key={key} className={numberCell}>{account.metrics ? format(account.metrics[key]) : empty}</td>)}
                </tr>)}
            </tbody>
          </table>
        </div>}
      {pageCount > 1 && <div className="flex items-center justify-end gap-3 text-xs text-muted">
        <button type="button" className={control} disabled={page === 0} onClick={() => { setPage(page - 1); setOpened(null) }}>上一页</button>
        <span>第 {page + 1} / {pageCount} 页</span>
        <button type="button" className={control} disabled={page + 1 === pageCount} onClick={() => { setPage(page + 1); setOpened(null) }}>下一页</button>
      </div>}
      {openedAccount && <div id="forward-account-detail" ref={detailRef} className="min-w-0 rounded-lg border border-line bg-panel2 p-4">
        <div className="mb-3 flex justify-end"><button type="button" className={control} onClick={() => setOpened(null)}>收起详情</button></div>
        <AccountDetail account={openedAccount} expectedScope={scope} />
      </div>}
      <p className="text-xs text-muted">净收益和回撤来自日线模拟账本。换手为累计成交参考金额占初始资金的比例。</p>
    </>}
  </section>
}
