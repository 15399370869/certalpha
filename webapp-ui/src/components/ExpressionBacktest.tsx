// 表达式区间回测：直接给公式、股票池、区间和资金，跑完出净值与回撤。
// 每次运行独立，不建账户、不冻结代码。
import { useEffect, useRef, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Loader2, Play } from 'lucide-react'

const AXIS = { fill: 'var(--color-muted)', fontSize: 11 }
const TIP = {
  contentStyle: {
    background: 'var(--color-panel)', border: '1px solid var(--color-line)',
    borderRadius: 6, fontSize: 12,
  },
  labelStyle: { color: 'var(--color-muted)' },
}

type Day = { date: string; equity: number; net_return?: number | null }
type Metrics = {
  net_return?: number | null; annualized?: number | null; max_drawdown?: number | null
  sharpe?: number | null; days?: number; final_equity?: number | null
  turnover?: number | null; commission?: number | null
}
type Result = {
  status: 'COMPLETED'
  config: { factors: { expression: string; weight: number }[]; universe: string; start: string; end: string }
  metrics: Metrics
  daily: Day[]
  claim?: string
}
type Status = { status: 'RUNNING' | 'FAILED' | 'COMPLETED'; stage?: string; error?: string }

const pct = (v: number | null | undefined, d = 2) =>
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : '—'
const num = (v: number | null | undefined, d = 2) =>
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—'

export function ExpressionBacktest() {
  const [expr, setExpr] = useState('rank(-ts_delta(close,5)*ts_delta(volume,5))')
  const [weightText, setWeightText] = useState('1')
  const [universe, setUniverse] = useState('hs300')
  const [start, setStart] = useState('2024-01-02')
  const [end, setEnd] = useState('2026-11-09')
  const [capital, setCapital] = useState('1000000')
  const [top, setTop] = useState('30')
  const [hold, setHold] = useState('5')
  const [jobId, setJobId] = useState('')
  const [stage, setStage] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState<Result | null>(null)
  const [startedAt, setStartedAt] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const timer = useRef<number | null>(null)

  useEffect(() => () => { if (timer.current) window.clearTimeout(timer.current) }, [])
  useEffect(() => {
    if (!jobId) return
    const tick = window.setInterval(() => setElapsed(Math.round((Date.now() - startedAt) / 1000)), 1000)
    return () => window.clearInterval(tick)
  }, [jobId, startedAt])

  const poll = async (id: string) => {
    try {
      const r = await fetch(`/api/workspace/backtest/${id}`)
      const d: Status = await r.json()
      if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`)
      if (d.status === 'RUNNING') {
        setStage(d.stage || '运行中')
        timer.current = window.setTimeout(() => void poll(id), 3000)
        return
      }
      if (d.status === 'FAILED') {
        setError(d.error || '回测失败')
        setJobId('')
        return
      }
      setResult(d as Result)
      setStage('完成')
      setJobId('')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setJobId('')
    }
  }

  const run = async () => {
    const exprs = expr.split('\n').map(x => x.trim()).filter(Boolean)
    const weights = weightText.split('\n').map(x => x.trim()).filter(Boolean)
    if (!exprs.length) { setError('请至少输入一个因子表达式'); return }
    setError(''); setResult(null); setStage('提交中'); setElapsed(0)
    try {
      const r = await fetch('/api/workspace/backtest/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          factors: exprs.map((expression, i) => ({ expression, weight: Number(weights[i] || 1) })),
          universe, start, end,
          capital_cny: Number(capital), top_n: Number(top), rebalance_days: Number(hold),
          participation_rate: 0.01,
        }),
      })
      const d = await r.json()
      if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`)
      setStartedAt(Date.now())
      setJobId(d.id)
      void poll(d.id)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setStage('')
    }
  }

  const dd = (() => {
    if (!result?.daily?.length) return []
    let peak = -Infinity
    const series = []
    for (const d of result.daily) {
      peak = Math.max(peak, d.equity)
      series.push({ date: d.date, drawdown: d.equity / peak - 1 })
    }
    return series
  })()
  const m = result?.metrics

  return (
    <div className="space-y-4">
      <section className="rounded-xl border border-line bg-panel p-5">
        <h2 className="font-semibold">表达式区间回测</h2>
        <p className="mt-1 text-xs text-muted">
          直接输入因子公式即可回测，不创建模拟账户、不冻结代码。结果仅为研究参考，不含样本外或容量认证。
        </p>
        <div className="mt-4 grid gap-3 lg:grid-cols-2">
          <label className="text-xs text-muted">因子表达式：每行一个，按 rank 合成为综合分
            <textarea rows={3} value={expr} onChange={e => setExpr(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 font-mono text-xs text-ink" />
          </label>
          <label className="text-xs text-muted">权重：每行一个，与上一栏顺序对应
            <textarea rows={3} value={weightText} onChange={e => setWeightText(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 font-mono text-xs text-ink" />
          </label>
        </div>
        <div className="mt-3 grid gap-3 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
          <label className="text-xs text-muted">股票池
            <select value={universe} onChange={e => setUniverse(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink">
              <option value="hs300">沪深300</option>
              <option value="a500">中证A500</option>
              <option value="zz1000">中证1000</option>
            </select>
          </label>
          <label className="text-xs text-muted">开始日期
            <input type="date" value={start} onChange={e => setStart(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" />
          </label>
          <label className="text-xs text-muted">结束日期
            <input type="date" value={end} onChange={e => setEnd(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" />
          </label>
          <label className="text-xs text-muted">账户资金（元）
            <input value={capital} onChange={e => setCapital(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" />
          </label>
          <label className="text-xs text-muted">持股数 Top-K
            <input value={top} onChange={e => setTop(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" />
          </label>
          <label className="text-xs text-muted">调仓间隔（交易日）
            <input value={hold} onChange={e => setHold(e.target.value)}
              className="mt-1 w-full rounded border border-line bg-panel2 p-2 text-ink" />
          </label>
        </div>
        <div className="mt-4 flex items-center gap-3">
          <button disabled={!!jobId} onClick={() => void run()}
            className="flex items-center gap-2 rounded bg-brand px-4 py-2 text-sm text-white disabled:opacity-50">
            <Play size={14} />{jobId ? '回测中…' : '运行回测'}
          </button>
          {jobId && <span className="text-xs text-muted"><Loader2 size={12} className="mr-1 inline animate-spin" />{stage} · {elapsed}s</span>}
          {!jobId && stage && <span className="text-xs text-muted">{stage}</span>}
        </div>
        {error && <p role="alert" className="mt-3 whitespace-pre-wrap text-sm text-red-300">{error}</p>}
      </section>

      {result && (
        <>
          <section className="grid gap-4 grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
            {[
              ['累计净收益', pct(m?.net_return)],
              ['年化', pct(m?.annualized)],
              ['最大回撤', pct(m?.max_drawdown)],
              ['夏普', num(m?.sharpe)],
              ['交易日', String(m?.days ?? '—')],
              ['换手', num(m?.turnover, 2)],
            ].map(([k, v]) => (
              <div key={k} className="rounded-xl border border-line bg-panel p-4">
                <p className="text-xs text-muted">{k}</p>
                <p className="mt-1 text-lg font-semibold">{v}</p>
              </div>
            ))}
          </section>

          <section className="rounded-xl border border-line bg-panel p-5">
            <h3 className="text-sm font-semibold">账户净值</h3>
            <div className="mt-3 h-64">
              <ResponsiveContainer>
                <LineChart data={result.daily}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-line)" />
                  <XAxis dataKey="date" minTickGap={60} tick={AXIS} />
                  <YAxis width={80} domain={['auto', 'auto']} tick={AXIS}
                    tickFormatter={(v: number) => (v / 10000).toFixed(0) + '万'} />
                  <Tooltip {...TIP} formatter={(value: any) => [Number(value).toLocaleString('zh-CN', { maximumFractionDigits: 0 }) + ' 元', '权益']} />
                  <Line dataKey="equity" name="账户权益" stroke="#a69aff" dot={false} strokeWidth={1.6} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="rounded-xl border border-line bg-panel p-5">
            <h3 className="text-sm font-semibold">回撤</h3>
            <div className="mt-3 h-40">
              <ResponsiveContainer>
                <AreaChart data={dd}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-line)" />
                  <XAxis dataKey="date" minTickGap={60} tick={AXIS} />
                  <YAxis width={60} tick={AXIS} tickFormatter={(v: number) => (v * 100).toFixed(0) + '%'} />
                  <Tooltip {...TIP} formatter={(value: any) => [(Number(value) * 100).toFixed(2) + '%', '回撤']} />
                  <Area dataKey="drawdown" stroke="#f87171" fill="#f87171" fillOpacity={0.25} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-3 text-xs text-muted">{result.claim}</p>
          </section>
        </>
      )}
    </div>
  )
}
