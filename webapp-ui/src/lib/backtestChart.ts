import type { ChartSeries, ReportSnapshot, SimulationNet } from './api'

// Chart strokes and legend swatches must use the same specification.
export const NAV_LINES = [
  { key: '策略净值', stroke: 'var(--color-brand)', strokeWidth: 1.6, strokeDasharray: undefined },
  { key: '基准等权', stroke: 'var(--color-muted)', strokeWidth: 1.1, strokeDasharray: '4 3' },
] as const

export function prepareNavData(series?: ChartSeries | null) {
  const nav = series?.nav ?? []
  const bench = series?.bench ?? []
  for (const [name, points] of [['策略', nav], ['基准', bench]] as const) {
    const seen = new Set<string>()
    for (const p of points) {
      if (!p || !/^\d{4}-\d{2}-\d{2}$/.test(p.d) || !Number.isFinite(Date.parse(p.d))
          || new Date(p.d).toISOString().slice(0, 10) !== p.d || seen.has(p.d)) {
        return { data: [], error: `${name}曲线包含无效或重复日期，请检查运行数据后重算。` }
      }
      seen.add(p.d)
      if ((p.v == null && name === '策略') || (p.v != null && (typeof p.v !== 'number' || !Number.isFinite(p.v)))) {
        return { data: [], error: `${name}曲线包含缺失或非有限数值，请检查运行数据后重算。` }
      }
    }
  }
  const navByDate = new Map(nav.map(p => [p.d, p.v]))
  const benchByDate = new Map(bench.map(p => [p.d, p.v]))
  const dates = [...new Set([...navByDate.keys(), ...benchByDate.keys()])].sort()
  const missing = dates.filter(d => !navByDate.has(d) || benchByDate.get(d) == null)
  return {
    data: dates.map(d => ({ d, 策略净值: navByDate.get(d) ?? null, 基准等权: benchByDate.get(d) ?? null })),
    warning: missing.length ? `策略与基准数据不完整：${missing.length} 个日期缺少配对值（首个 ${missing[0]}）。缺失处保留断线，不能据此比较完整区间表现。` : undefined,
  }
}

/** Plot only the completed simulation ledger, never quintile averages or an unfinished run. */
export function paperSeries(snap?:ReportSnapshot|null): {
  series:ChartSeries; net?:SimulationNet; indexName?:string; indexReturn?:number; warning?:string
} | null {
  if (snap?.paper_data_check?.status !== 'paper_inspired') return null
  const book = snap.portfolio_execution
  const journal = book?.trade_journal
  const net = book?.portfolio?.net
  const series:ChartSeries = { ic20: snap.series?.ic20 ?? [] }
  const signalOnly = { series, warning: '组合账本不完整，仅展示可用的因子统计。' }
  if (book?.status !== 'COMPUTED' || !journal?.complete || !net || !journal.daily?.length
      || journal.daily.length !== book.n_days || net.n_days !== book.n_days
      || !Number.isSafeInteger(journal.initial_cash_cents) || journal.initial_cash_cents <= 0) return signalOnly

  const nav = [{d:journal.initial_date, v:1}]
  const drawdown = [{d:journal.initial_date, v:0}]
  let previous = journal.initial_cash_cents
  let peak = previous
  for (const row of journal.daily) {
    if (!row || row.date <= nav[nav.length-1].d || row.begin_equity_cents !== previous
        || !Number.isSafeInteger(row.equity_cents) || row.equity_cents < 0) return signalOnly
    previous = row.equity_cents
    peak = Math.max(peak, previous)
    nav.push({d:row.date, v:previous / journal.initial_cash_cents})
    drawdown.push({d:row.date, v:previous / peak - 1})
  }
  if (!Number.isFinite(net.total_return) || Math.abs(nav[nav.length-1].v - 1 - net.total_return) > 1e-8
      || prepareNavData({nav}).error) return signalOnly
  series.nav = nav
  series.drawdown = drawdown

  const index = snap.evaluation_inputs?.benchmark
  const noIndex = {series, net, warning:'缺少与组合逐日对齐的价格指数，只展示模拟组合。'}
  if (!index || !index.name || index.return_basis !== 'price_return' || index.base_date !== journal.initial_date
      || index.returns?.length !== journal.daily.length) return noIndex
  const bench = [{d:index.base_date, v:1}]
  let value = 1
  for (const [i,row] of index.returns.entries()) {
    if (!row || row.date !== journal.daily[i].date || !Number.isFinite(row.return) || row.return < -1) return noIndex
    value *= 1 + row.return
    if (!Number.isFinite(value)) return noIndex
    bench.push({d:row.date,v:value})
  }
  series.bench = bench
  return { series, net, indexName:index.name+'价格指数', indexReturn:value - 1, warning:undefined }
}
