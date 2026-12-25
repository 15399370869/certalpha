// 聚宽式回测图表 — 净值 vs 基准 / 回撤 / 滚动IC / 换手
// 运行中传 live.partial 渐进渲染, 完成后传完整 series
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import type { ChartSeries, ChartSummary } from '../lib/api'
import { NAV_LINES, prepareNavData } from '../lib/backtestChart'

const AXIS = { fill: 'var(--color-muted)', fontSize: 12 }
const TIP = {
  contentStyle: {
    background: 'var(--color-panel)', border: '1px solid var(--color-line)', borderRadius: 6,
    fontSize: 12,
  },
  labelStyle: { color: 'var(--color-muted)' },
}

export function BacktestChart({ series, summary, error, running, stage, pct, paper, indexName }: {
  paper?: boolean
  indexName?: string
  series?: ChartSeries | null
  summary?: ChartSummary | null
  error?: string | null
  running?: boolean
  stage?: string
  pct?: number
}) {
  const nav = series?.nav ?? []
  const dd = series?.drawdown ?? []
  const ic20 = series?.ic20 ?? []
  const to = series?.turnover ?? []

  const prepared = prepareNavData(series)
  const navData = prepared.data
  const chartError = error || summary?.error || prepared.error
  if (chartError) {
    return <p role="alert" className="px-5 py-6 text-sm text-bad break-words">
      历史诊断图生成失败：{chartError}。请检查该次运行的数据和日志后重新计算。
    </p>
  }

  if (!nav.length && !running && !(paper && ic20.length)) {
    return (
      <p className="px-5 py-6 text-center text-xs text-muted">
        {paper ? '本次回测没有可绘制的完整曲线。' : '暂无历史描述性曲线；没有成交账本时不提供正式收益结论。'}
      </p>
    )
  }

  return (
    <div className="space-y-4 px-5 py-4">
      {!paper && <p role="note" className="text-xs leading-5 text-warn">
        {summary?.claim_boundary || '历史描述性诊断，非成交账本；不能据此宣称可交易收益或与外部平台直接可比。'}
      </p>}
      {!paper && (summary?.benchmark_error || prepared.warning) && (
        <p role="alert" className="text-sm leading-5 text-warn break-words">
          {summary?.benchmark_error || prepared.warning}
        </p>
      )}
      {running && (
        <p className="flex items-center gap-2 text-xs text-brand" role="status">
          <span className="h-2 w-2 animate-pulse rounded-full bg-brand" aria-hidden />
          实时反馈中: {stage ?? '计算中'}{pct != null ? ` · ${pct}%` : ''}
          {nav.length > 0 && ` · 已绘 ${nav.length} 期`}
        </p>
      )}

      {(!paper || nav.length > 0) && <div>
        <div className="mb-1 text-xs font-medium text-muted">
          {paper ? '扣费后模拟净值（起点为 1）' : <>描述性净值（Top-{summary?.top_n ?? 10} · 简化成本）与同期有效股票等权诊断</>}
        </div>
        <div className="h-52">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={navData} margin={{ top: 5, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid stroke="var(--color-line)" vertical={false} />
              <XAxis dataKey="d" tick={AXIS} axisLine={false} tickLine={false}
                minTickGap={72} tickFormatter={(v: string) => v.slice(2, 7)} />
              <YAxis tick={AXIS} axisLine={false} tickLine={false} width={44}
                domain={['auto', 'auto']} />
              <Tooltip {...TIP} />
              <ReferenceLine y={1} stroke="var(--color-line)" strokeDasharray="3 3" />
              {NAV_LINES.map((line,i) => paper && i === 1 && !indexName ? null : (
                <Line key={line.key} type="linear" dataKey={line.key} name={paper && i === 1 ? indexName : line.key} stroke={line.stroke}
                  strokeWidth={line.strokeWidth} strokeDasharray={line.strokeDasharray}
                  dot={false} connectNulls={false} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <NavLegend paper={paper} indexName={indexName} />
      </div>}

      {(!paper || dd.length > 0) && <div className={paper ? '' : 'grid gap-4 grid-cols-2'}>
        {/* 回撤 */}
        <div>
          <div className="mb-1 text-xs font-medium text-muted">{paper ? '模拟净值自前高回撤（%）' : '描述性回撤（非成交账本）'}</div>
          <div className="h-28">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={paper ? dd.map(p => ({d:p.d,v:+(100*p.v).toFixed(3)})) : dd} margin={{ top: 5, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="var(--color-line)" vertical={false} />
                <XAxis dataKey="d" tick={AXIS} axisLine={false} tickLine={false} minTickGap={60} />
                <YAxis tick={AXIS} axisLine={false} tickLine={false} width={44}
                  domain={['auto', 0]} />
                <Tooltip {...TIP} />
                <Area type={paper ? 'linear' : 'monotone'} dataKey="v" name={paper ? '回撤（%）' : '回撤'} stroke="var(--color-bad)"
                  fill="var(--color-bad)" fillOpacity={0.18} strokeWidth={1.2}
                  dot={false} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
        {/* 换手 */}
        {!paper && <div>
          <div className="mb-1 text-xs font-medium text-muted">每期单边换手率</div>
          <div className="h-28">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={to} margin={{ top: 5, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="var(--color-line)" vertical={false} />
                <XAxis dataKey="d" tick={AXIS} axisLine={false} tickLine={false} minTickGap={60} />
                <YAxis tick={AXIS} axisLine={false} tickLine={false} width={44} />
                <Tooltip {...TIP} />
                <Bar dataKey="v" name="换手" fill="var(--color-brand-dim)" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>}
      </div>}

      {/* 20 日滚动 RankIC */}
      {ic20.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-medium text-muted">RankIC（20 日滚动均值）</div>
          <div className="h-28">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={ic20} margin={{ top: 5, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="var(--color-line)" vertical={false} />
                <XAxis dataKey="d" tick={AXIS} axisLine={false} tickLine={false} minTickGap={60} />
                <YAxis tick={AXIS} axisLine={false} tickLine={false} width={44}
                  domain={['auto', 'auto']} />
                <Tooltip {...TIP} />
                <ReferenceLine y={0} stroke="var(--color-line)" strokeDasharray="3 3" />
                <Line type="monotone" dataKey="v" name="RankIC(20d)" stroke="var(--color-ok)"
                  strokeWidth={1.4} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* 图表摘要 + 诚实警示 */}
      {!paper && summary && (
        <p className="text-xs leading-relaxed text-muted">
          {typeof summary.n_periods === 'number' && `共 ${summary.n_periods} 期`}
          {summary.ann_ret != null && ` ｜ 描述性年化 ${fmtPct(summary.ann_ret)}`}
          {summary.sharpe != null && ` ｜ 描述性 Sharpe ${summary.sharpe}`}
          {summary.max_dd != null && ` ｜ 描述性最大回撤 ${fmtPct(summary.max_dd)}`}
          {summary.win_rate != null && ` ｜ 期间胜率 ${fmtPct(summary.win_rate)}`}
          {summary.note && <span className="block text-warn/80">{summary.note}</span>}
        </p>
      )}
    </div>
  )
}

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`
}

export function NavLegend({paper,indexName}:{paper?:boolean;indexName?:string} = {}) {
  return <ul aria-label="净值曲线图例" className="mt-2 flex flex-wrap justify-center gap-x-5 gap-y-1 text-xs text-muted">
    {NAV_LINES.map((line,i) => paper && i === 1 && !indexName ? null : <li key={line.key} className="flex items-center gap-1.5">
      <svg width="32" height="12" viewBox="0 0 32 12" aria-hidden="true">
        <line x1="0" y1="6" x2="32" y2="6" stroke={line.stroke}
          strokeWidth={line.strokeWidth} strokeDasharray={line.strokeDasharray} />
      </svg>
      <span>{paper && i === 1 ? indexName : line.key}</span>
    </li>)}
  </ul>
}
