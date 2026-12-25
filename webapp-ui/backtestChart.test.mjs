import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom' })
try {
  const { prepareNavData, NAV_LINES } = await server.ssrLoadModule('/src/lib/backtestChart.ts')
  const { BacktestChart, NavLegend } = await server.ssrLoadModule('/src/components/BacktestChart.tsx')
  const point = (d, v) => ({ d, v })
  const { paperSeries } = await server.ssrLoadModule('/src/lib/backtestChart.ts')
  const start = '2020-03-02', d1 = '2020-03-03', d2 = '2020-03-04'
  const snap = {
    paper_data_check:{status:'paper_inspired'}, series:{ic20:[point(start,0.043)],nav:[point(start,99)]},
    portfolio_execution:{status:'COMPUTED',n_days:2,
      portfolio:{net:{total_return:-0.1,max_drawdown:-0.25,cagr:-0.5,n_days:2}},
      trade_journal:{complete:true,initial_cash_cents:1000,initial_date:start,
        daily:[{date:d1,begin_equity_cents:1000,equity_cents:1200},{date:d2,begin_equity_cents:1200,equity_cents:900}]}},
    evaluation_inputs:{benchmark:{name:'中证1000',base_date:start,return_basis:'price_return',
      returns:[{date:d1,return:0.1},{date:d2,return:-0.2}]}}
  }
  const report = paperSeries(snap)
  assert.equal(report.indexName,'中证1000价格指数')
  assert.deepEqual(report.series.nav.map(p=>p.v),[1,1.2,0.9])
  assert.equal(report.series.drawdown.at(-1).v,-.25)
  assert.ok(Math.abs(report.indexReturn+.12)<1e-10)
  assert.equal(paperSeries({...snap,paper_data_check:undefined}),null)
  const show = data => renderToStaticMarkup(createElement(BacktestChart, {paper:true, ...data}))
  assert.match(show(report),/中证1000价格指数/)
  assert.doesNotMatch(show(report),/等权|简化成本|每期单边换手率/)
  for(const change of [
    s=>s.evaluation_inputs.benchmark.returns.pop(),
    s=>s.evaluation_inputs.benchmark.returns[1].date=d1,
    s=>s.evaluation_inputs.benchmark.returns[1].return=null,
    s=>s.evaluation_inputs.benchmark.return_basis='total_return',
  ]){
    const v=structuredClone(snap); change(v)
    const partial=paperSeries(v)
    assert.ok(partial.warning && !partial.series.bench && partial.series.nav.length===3)
    assert.doesNotMatch(show(partial),/等权|价格指数/)
  }
  for(const change of [
    b=>b.trade_journal.complete=false, b=>b.trade_journal.daily.pop(),
    b=>b.trade_journal.daily[1].begin_equity_cents=900,b=>b.portfolio.net.total_return=0,
    b=>b.trade_journal.daily[1].date=d1, b=>b.status='INSUFFICIENT_EXECUTION_EVIDENCE',
  ]){
    const v=structuredClone(snap); change(v.portfolio_execution)
    const partial=paperSeries(v)
    assert.ok(partial.warning && !partial.series.nav && !partial.net)
    assert.match(show(partial),/RankIC/)
    assert.doesNotMatch(show(partial),/扣费后模拟净值|价格指数/)
  }
  console.log('PASS paper chart cash, drawdown, dates, benchmark gaps and signal-only fallback')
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
