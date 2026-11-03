import type { ChartSeries } from './api'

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
