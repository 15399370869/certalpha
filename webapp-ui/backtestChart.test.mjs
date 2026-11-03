import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' })
try {
  const { prepareNavData, NAV_LINES } = await server.ssrLoadModule('/src/lib/backtestChart.ts')
  const { BacktestChart, NavLegend } = await server.ssrLoadModule('/src/components/BacktestChart.tsx')
  const point = (d, v) => ({ d, v })
  const series = {
    nav: [point('2022-01-01', 1), point('2022-01-03', 1.2)],
    bench: [point('2022-01-02', .9), point('2022-01-03', 1.1)],
  }
  const prepared = prepareNavData(series)
  assert.deepEqual(JSON.parse(JSON.stringify(prepared.data)), [
    { d: '2022-01-01', 策略净值: 1, 基准等权: null },
    { d: '2022-01-02', 策略净值: null, 基准等权: .9 },
    { d: '2022-01-03', 策略净值: 1.2, 基准等权: 1.1 },
  ])
  assert.ok(prepared.warning.includes('2 个日期'))
  assert.ok(prepareNavData({ nav: [...series.nav, series.nav[0]] }).error.includes('重复'))
  assert.ok(prepareNavData({ nav: [point('2022-02-31', 1)] }).error)
  assert.ok(prepareNavData({ nav: [point('2022-01-01', Infinity)] }).error)
  assert.ok(prepareNavData({ nav: [point('2022-01-01', null)] }).error)
  assert.ok(prepareNavData({ nav: series.nav, bench: series.nav }).warning === undefined)
  const legend = renderToStaticMarkup(createElement(NavLegend))
  assert.ok(legend.includes('stroke-dasharray="4 3"'))
  assert.ok(!legend.includes('<circle'))
  for (const line of NAV_LINES) assert.ok(legend.includes(line.stroke) && legend.includes(line.key))
  const render = props => renderToStaticMarkup(createElement(BacktestChart, props))
  const failed = render({ series, error: 'ValueError: labels misaligned' })
  assert.ok(failed.includes('role="alert"') && failed.includes('labels misaligned'))
  assert.ok(!failed.includes('recharts')) // stale live/final data must not survive failure
  assert.ok(render({ series: {}, summary: { error: '已选股票收益缺失' } }).includes('已选股票收益缺失'))
  assert.ok(render({ series }).includes('策略与基准数据不完整'))
  console.log('PASS date join, gaps, invalid data, matching legend strokes, visible errors and stale-data suppression')
} finally {
  await server.close()
}
