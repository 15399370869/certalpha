import { afterCommit } from '../lib/afterCommit'
import { useEffect, useId, useState } from 'react'

type Metric = { value: number | null; unit: string; status: string; reason?: string; definition?: string;
  expected_count?: number; completed_count?: number; failure_rate?: number;
  scenarios?: { scenario: string; net_return?: number; cost_bps?: number }[] }
type Test = { status: string; reason?: string; n?: number; p_one_sided?: number; ci_lower?: number; ci_upper?: number }
type Evaluation = { status: string; reason?: string; groups?: Record<string, Record<string, Metric>>;
  policy?: { version: string; periods_per_year: number; risk_free_annual: number; target_annual: number; confidence: number };
  sample?: { start: string; end: string; return_observations: number };
  benchmark?: { name: string; source: string; warning?: string } | null;
  statistics?: Record<string, Test>; journal_sha256?: string; claim_boundary?: string }
const categories = { returns: '收益', risk: '风险', risk_adjusted: '风险调整', trading: '交易与成本', robustness: '稳健性' }
type Category = keyof typeof categories
const names: Record<string, string> = {
  cumulative_return: '累计净收益率', annualized_return: '年化净收益（CAGR）', benchmark_return: '基准累计收益',
  excess_return: '累计超额收益', relative_return: '复利相对收益', max_drawdown: '最大回撤',
  annualized_volatility: '年化波动率', downside_volatility: '年化下行波动率', historical_var: '历史 VaR', historical_cvar: '历史 CVaR / ES',
  sharpe: '夏普比率', sortino: '索提诺比率', calmar: '卡玛比率', tracking_error: '年化跟踪误差', information_ratio: '信息比率',
  daily_win_rate: '资金日胜率', daily_payoff_ratio: '盈利日／亏损日比', daily_profit_factor: '资金日利润因子',
  closed_round_trip_count: '已结束持仓回合', open_round_trip_count: '未结束持仓回合',
  trade_win_rate: '已结束回合胜率', trade_payoff_ratio: '回合盈亏比', trade_profit_factor: '回合利润因子',
  turnover: '按调仓前净资产计换手', annualized_turnover: '年化换手', turnover_on_initial_capital: '按初始资金计换手',
  slippage: '滑点占初始资金', impact: '冲击占初始资金', unfilled_weight: '未成交权重',
  blocked_buy_count: '买入受阻订单', blocked_sell_count: '卖出受阻订单', partial_order_count: '部分成交订单', delayed_order_count: '延迟成交订单',
  cost_sensitivity: '压力成本下净收益变化', out_of_sample: '独立样本外证据', walk_forward: 'Walk-Forward 最差折净收益',
  parameter_stability: '参数矩阵最差净收益', sharpe_decay: '样本内外夏普衰减',
}
const pct = (v: number) => `${(v * 100).toFixed(2)}%`
function format(m: Metric) {
  if (m.value == null || !Number.isFinite(m.value)) return '条件不足'
  if (m.unit === 'percentage_points') return `${(m.value * 100).toFixed(2)} 个百分点`
  if (m.unit === 'percent') return pct(m.value)
  if (m.unit === 'times') return `${m.value.toFixed(2)} 倍`
  if (m.unit === 'times_per_year') return `${m.value.toFixed(2)} 倍/年`
  return m.unit === 'count' ? m.value.toLocaleString('zh-CN') : m.value.toFixed(3)
}

export function PortfolioEvaluationPanel({ runId, refreshKey }: { runId: string; refreshKey?: string }) {
  const id = useId()
  const [category, setCategory] = useState<Category>('returns')
  const [data, setData] = useState<Evaluation | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [retry, setRetry] = useState(0)
  const base = `/api/workspace/runs/${encodeURIComponent(runId)}/evaluation`
  useEffect(() => afterCommit(() => {
    const abort = new AbortController()
    setLoading(true); setError(''); setData(null)
    fetch(base, { signal: abort.signal }).then(async r => {
      const d = await r.json(); if (!r.ok) throw new Error(d.reason || d.error || '指标读取失败')
      return d as Evaluation
    }).then(d => { if (!abort.signal.aborted) setData(d) })
      .catch(e => { if (!abort.signal.aborted) setError(e.message) })
      .finally(() => { if (!abort.signal.aborted) setLoading(false) })
    return () => abort.abort()
  }), [base, refreshKey, retry])
  const control = 'rounded border border-line px-3 py-2 text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand'
  return <section className="min-w-0 rounded-lg border border-line bg-panel/60 p-4" aria-labelledby={id}>
    <div className="flex flex-wrap items-center justify-between gap-3"><h2 id={id} className="font-semibold text-ink">组合评价指标</h2>
      {data?.status === 'computed' && <a className={`${control} text-brand`} href={`${base}?format=json`} download>导出指标与口径</a>}</div>
    <p className="mt-1 text-xs leading-5 text-muted">从完整成交账本核对收益、风险与成本；缺失的基准和验证证据会逐项说明。</p>
    {loading && <p role="status" className="mt-4 text-sm text-muted">正在核对净值与指标…</p>}
    {error && <div role="alert" className="mt-4 text-sm text-warn">{error} <button className={control} type="button" onClick={() => setRetry(n => n + 1)}>重试</button></div>}
    {!loading && !error && data?.status !== 'computed' && <p className="mt-4 text-sm text-muted">{data?.reason || '本次任务尚未提供完整组合账本。'}</p>}
    {data?.status === 'computed' && !loading && !error && <>
      <p className="mt-3 text-xs text-muted">{data.sample?.start} — {data.sample?.end} · {data.sample?.return_observations} 个资金日 · 比率按 {data.policy?.periods_per_year} 会话/年，CAGR 按自然年</p>
      <p className="mt-1 text-xs text-muted">无风险年利率 {pct(data.policy?.risk_free_annual ?? 0)} · 下行目标 {pct(data.policy?.target_annual ?? 0)} · 历史尾部置信度 {pct(data.policy?.confidence ?? .95)}（一会话）</p>
      <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="评价指标分类">{Object.entries(categories).map(([key, label]) =>
        <button key={key} type="button" aria-pressed={category === key} className={`${control} ${category === key ? 'border-brand text-brand bg-brand/10' : 'text-muted'}`}
          onClick={() => setCategory(key as Category)}>{label}</button>)}</div>
      <dl className="mt-3 grid grid-cols-2 gap-x-6">{Object.entries(data.groups?.[category] || {}).map(([key, m]) =>
        <div key={key} className="min-w-0 border-b border-line/60 py-3"><div className="flex items-start justify-between gap-3">
          <dt className="text-xs leading-5 text-muted">{names[key] || key}</dt><dd className={`shrink-0 text-right font-mono text-sm ${m.value == null ? 'text-muted' : 'text-ink'}`}>{format(m)}</dd></div>
          {(m.definition || m.reason) && <p className={`mt-1 break-words text-[11px] leading-5 ${m.status === 'limited' ? 'text-warn' : 'text-muted'}`}>{m.reason || m.definition}</p>}
          {m.reason && m.definition && <details className="mt-1 text-[11px] text-muted"><summary className="cursor-pointer py-1">计算口径</summary><p className="leading-5">{m.definition}</p></details>}
          {m.expected_count != null && <p className="mt-1 text-xs text-muted">完成 {m.completed_count}/{m.expected_count} · 失败或条件不足比例 {pct(m.failure_rate ?? 0)}</p>}
          {m.scenarios && <ul className="mt-2 space-y-1 text-xs text-muted">{m.scenarios.map(s => <li key={s.scenario}>
            {({ base: '基准成本', high: '偏高成本', stress: '压力成本' } as Record<string, string>)[s.scenario] || s.scenario}：{s.net_return == null ? '条件不足' : pct(s.net_return)}{s.cost_bps != null && ` · 成本 ${s.cost_bps.toFixed(1)} bps`}</li>)}</ul>}
        </div>)}</dl>
      {category === 'returns' && <p className="mt-3 text-xs text-muted">{data.benchmark ? `基准：${data.benchmark.name} · ${data.benchmark.source}。${data.benchmark.warning || ''}` : '尚未绑定同日期的指数基准。全池等权曲线不会自动当作沪深300。'}</p>}
      {category === 'robustness' && <div className="mt-4 space-y-2 text-xs text-muted"><p className="font-medium text-ink">净日超无风险收益的统计估计</p>
        {Object.entries(data.statistics || {}).map(([key, s]) => <p key={key} className="leading-5">{key === 'net_mean_hac' ? 'HAC 依赖修正均值检验' : '区块 Bootstrap 均值区间'}：{s.status === 'computed' ? '已计算' : '条件不足'}
          {s.n != null && ` · n=${s.n}`}{s.p_one_sided != null && ` · 单侧 p=${s.p_one_sided.toPrecision(3)}`}
          {s.ci_lower != null && s.ci_upper != null && ` · 日均收益区间 [${pct(s.ci_lower)}, ${pct(s.ci_upper)}]`}{s.reason && ` · ${s.reason}`}</p>)}
        <p>这些读数未经搜索选择校正；统计显著性不能替代独立数据和封存验证。</p></div>}
      <p className="mt-4 border-t border-line pt-3 text-[11px] leading-5 text-muted">{data.claim_boundary}</p>
      <details className="mt-2 text-[11px] text-muted"><summary className="cursor-pointer py-1">指标版本与账本绑定</summary><p className="break-all font-mono leading-5">{data.policy?.version} · SHA256 {data.journal_sha256}</p>
        <p className="mt-1 leading-5">比率分母为零时留空；尾部样本稀少时提示不稳定；不使用固定比率评级。</p></details>
    </>}
  </section>
}
