import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

type Account = { id: string; returnPct: number; equity: number; fills: number; cost: number | null }
type Replay = {
  signalDay: string
  executionDay: string
  stockCount: number
  marketStockCount: number
  initialEquity: number
  accounts: Account[]
}

const percent = (n: number) => `${n >= 0 ? '+' : ''}${n.toFixed(2)}%`
const money = (n: number) => n.toLocaleString('zh-CN', { maximumFractionDigits: 2 }) + ' 元'
const axis = { fill: 'var(--color-muted)', fontSize: 11 }
const tooltipStyle = { background: 'var(--color-panel2)', borderColor: 'var(--color-line)' }

export function ForwardReplay() {
  const [replay, setReplay] = useState<Replay | null>(null)
  const [selected, setSelected] = useState('')
  const [error, setError] = useState(false)

  useEffect(() => {
    const request = new AbortController()
    void fetch('/forward-replay-20261103.json', { signal: request.signal })
      .then(response => {
        if (!response.ok) throw new Error('加载失败')
        return response.json() as Promise<Replay>
      })
      .then(data => {
        if (!data.accounts.length) throw new Error('没有账户记录')
        setReplay(data)
        setSelected(data.accounts[0].id)
      })
      .catch(() => { if (!request.signal.aborted) setError(true) })
    return () => request.abort()
  }, [])

  const account = replay?.accounts.find(row => row.id === selected)
  const returns = replay?.accounts.map(row => row.returnPct).sort((a, b) => a - b) ?? []
  const middle = Math.floor(returns.length / 2)
  const median = returns.length % 2 ? returns[middle] : (returns[middle - 1] + returns[middle]) / 2
  const binWidth = 0.5
  const firstBin = Math.floor((returns[0] ?? 0) / binWidth)
  const lastBin = Math.floor((returns.at(-1) ?? 0) / binWidth)
  const bins = Array.from({ length: lastBin - firstBin + 1 }, (_, index) => {
    const bin = firstBin + index
    return {
      range: `${(bin * binWidth).toFixed(1)}–${((bin + 1) * binWidth).toFixed(1)}%`,
      count: returns.filter(value => Math.floor(value / binWidth) === bin).length,
    }
  })
  const equity = replay && account ? [
    { label: `${replay.signalDay} 信号后`, value: replay.initialEquity },
    { label: `${replay.executionDay} 收盘`, value: account.equity },
  ] : []

  return <section className="space-y-4 rounded-xl border border-line bg-panel p-5" aria-labelledby="forward-replay-heading">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 id="forward-replay-heading" className="font-semibold">11 月 3 日基准回放</h2>
      <span className="rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted">历史回放 · 独立账本</span>
    </div>
    {!replay && <p role={error ? 'alert' : 'status'} className="text-sm text-muted">
      {error ? '回放数据暂时无法读取。' : '正在读取回放结果…'}
    </p>}
    {replay && account && <>
      <p className="text-sm leading-relaxed text-muted">
        {replay.signalDay} 收盘计算信号，{replay.executionDay} 开盘模拟成交。股票池 {replay.stockCount}／{replay.marketStockCount.toLocaleString('zh-CN')} 只，已观察 1 个成交日。
      </p>
      <div className="grid grid-cols-2 gap-4">
        <figure className="min-w-0 rounded-lg border border-line bg-panel2 p-4">
          <figcaption className="text-sm font-semibold">账户净收益分布</figcaption>
          <p className="mt-1 text-xs text-muted">{returns.length} 个账户 · 中位数 {percent(median)} · 范围 {percent(returns[0])} 至 {percent(returns.at(-1)!)}</p>
          <div className="mt-3 h-48">
            <ResponsiveContainer>
              <BarChart data={bins} accessibilityLayer>
                <CartesianGrid vertical={false} stroke="var(--color-line)" />
                <XAxis dataKey="range" tick={axis} />
                <YAxis allowDecimals={false} width={38} tick={axis} />
                <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: 'var(--color-ink)' }} />
                <Bar dataKey="count" name="账户数" fill="var(--color-brand)" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs text-muted">横轴为净收益区间，纵轴为账户数。</p>
        </figure>
        <figure className="min-w-0 rounded-lg border border-line bg-panel2 p-4">
          <figcaption className="text-sm font-semibold">单因子账户权益</figcaption>
          <label className="mt-2 block text-xs text-muted">
            选择因子
            <select value={selected} onChange={event => setSelected(event.target.value)}
              className="mt-1 block w-full rounded border border-line bg-panel p-2 text-sm text-ink">
              {replay.accounts.map(row => <option key={row.id} value={row.id}>{row.id}</option>)}
            </select>
          </label>
          <div className="mt-3 h-36">
            <ResponsiveContainer>
              <LineChart data={equity} accessibilityLayer>
                <CartesianGrid vertical={false} stroke="var(--color-line)" />
                <XAxis dataKey="label" tick={axis} />
                <YAxis domain={['auto', 'auto']} width={65} tick={axis} tickFormatter={n => `${(Number(n) / 10000).toFixed(0)} 万`} />
                <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: 'var(--color-ink)' }} formatter={value => money(Number(value))} />
                <Line dataKey="value" name="账户权益" stroke="var(--color-brand)" dot={{ r: 4 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs leading-relaxed text-muted">
            初始 {money(replay.initialEquity)} · 收盘 {money(account.equity)} · 净收益 {percent(account.returnPct)} · {account.fills} 笔成交{account.cost === null ? '' : ` · 费用 ${money(account.cost)}`}
          </p>
        </figure>
      </div>
    </>}
  </section>
}
