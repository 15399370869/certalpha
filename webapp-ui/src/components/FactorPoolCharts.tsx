// 因子池可视化 — 漏斗 / 逻辑分布 / IC 分布 / IC-ICIR 散点
// 纯展示: 只读取当前筛选结果, 不触发回测, 不改变选择状态。
import {
  Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import type { HistoryRow } from '../lib/api'

const AXIS = { fill: 'var(--color-muted)', fontSize: 11 }
const TIP = {
  contentStyle: {
    background: 'var(--color-panel)', border: '1px solid var(--color-line)',
    borderRadius: 6, fontSize: 12,
  },
  labelStyle: { color: 'var(--color-muted)' },
}
const FAMILY_ZH: Record<string, string> = {
  price_volume: '量价', reversal: '反转', momentum: '动量', lowvol: '低波动',
  fundamental: '基本面', intraday: '日内高频', cross_market: '跨市场',
  combination: '因子组合', composite: '复合', mined: '挖掘候选',
  sweep: '参数扫描', event: '事件', sentiment: '情绪',
}
const familyZh = (k: string) => FAMILY_ZH[k] || k || '未标注'
const cached = (key: 'rankic' | 'icir' | 'coverage', row: HistoryRow) => {
  const v = row.metrics?.[key]
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}
const admissible = (row: HistoryRow) => ['prescreen_passed', 'confirm_passed']
  .includes(row.research_verdict || row.research_verdict_effective || '')

export function FactorPoolCharts({ pool, filtered, selected }: {
  pool: HistoryRow[]
  filtered: HistoryRow[]
  selected: number
}) {
  const withMetrics = pool.filter(r => cached('rankic', r) != null || cached('icir', r) != null)
  const poolAdmissible = pool.filter(admissible)
  const storedPass = pool.filter(r =>
    r.research_verdict === 'prescreen_passed' || r.research_verdict === 'confirm_passed').length

  const funnel = [
    { name: '历史候选', value: pool.length, note: '有表达式的记录' },
    { name: '有指标', value: withMetrics.length, note: '含 IC/ICIR' },
    { name: '可入池', value: poolAdmissible.length, note: '读取派生判定' },
    { name: '已选', value: selected, note: '进入草案' },
  ]

  const familyMap = new Map<string, { name: string; 可入池: number; 其他: number }>()
  for (const row of filtered) {
    const key = familyZh(row.factor?.family || '')
    const item = familyMap.get(key) || { name: key, 可入池: 0, 其他: 0 }
    if (admissible(row)) item.可入池 += 1
    else item.其他 += 1
    familyMap.set(key, item)
  }
  const familyData = Array.from(familyMap.values())
    .sort((a, b) => (b.可入池 + b.其他) - (a.可入池 + a.其他))
    .slice(0, 10)

  const icValues = filtered.map(r => cached('rankic', r)).filter((v): v is number => v != null)
  const bins = 14
  const lo = -0.05
  const hi = 0.05
  const width = (hi - lo) / bins
  const hist = Array.from({ length: bins }, (_, i) => ({
    name: (lo + width * i).toFixed(3),
    数量: 0,
  }))
  for (const v of icValues) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / width)))
    hist[idx].数量 += 1
  }
  const positive = icValues.filter(v => v > 0).length
  const posShare = icValues.length ? positive / icValues.length : 0
  const sortedIc = [...icValues].sort((a, b) => a - b)
  const medianIc = sortedIc.length
    ? sortedIc[Math.floor((sortedIc.length - 1) / 2)]
    : null

  const scatter = filtered.flatMap(row => {
    const ic = cached('rankic', row)
    const icir = cached('icir', row)
    if (ic == null || icir == null) return []
    return [{
      x: ic, y: icir,
      z: Math.max(0.15, cached('coverage', row) ?? 0.5),
      name: row.factor?.name || row.runId,
      ok: admissible(row) ? 1 : 0,
    }]
  })

  return <section className="mf-charts" aria-label="因子池图表">
    <div className="mf-kpis">
      <div><span>候选记录</span><strong>{pool.length}</strong><small>全部有表达式</small></div>
      <div><span>当前筛选</span><strong>{filtered.length}</strong><small>表格显示条数</small></div>
      <div><span>可入池</span><strong>{poolAdmissible.length}</strong><small>读取派生判定</small></div>
      <div><span>IC 中位数</span><strong>{medianIc == null ? '—' : medianIc.toFixed(4)}</strong><small>当前筛选结果</small></div>
      <div><span>正 IC 占比</span><strong>{(posShare * 100).toFixed(0)}%</strong><small>{positive}/{icValues.length} 条有 IC</small></div>
    </div>

    <div className="mf-chart-grid">
      <figure className="mf-chart">
        <figcaption>
          <strong>① 从候选到入池（漏斗）</strong>
          <p>多数记录停在“有指标”而没进“可入池”：预筛通过才是入池前提，缺口就是下一步要送检的量。
            可入池为读取派生判定（未落库时按同一状态机派生）；其中落库存储判定 {storedPass} 条。</p>
        </figcaption>
        <ResponsiveContainer width="100%" height={168}>
          <BarChart data={funnel} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid stroke="var(--color-line)" horizontal={false} />
            <XAxis type="number" tick={AXIS} axisLine={false} tickLine={false} allowDecimals={false} />
            <YAxis type="category" dataKey="name" width={64} tick={AXIS} axisLine={false} tickLine={false} />
            <Tooltip {...TIP} />
            <Bar dataKey="value" radius={[0, 4, 4, 0]} name="数量">
              {funnel.map((d, i) => <Cell key={d.name} fill={i === 3 ? 'var(--color-brand)' : i === 2 ? '#2f7d63' : 'var(--color-line)'} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </figure>

      <figure className="mf-chart">
        <figcaption>
          <strong>② 投资逻辑分布</strong>
          <p>深色是已通过预筛的数量。若某一逻辑只有浅色，说明该维度尚未产出可入池因子。</p>
        </figcaption>
        <ResponsiveContainer width="100%" height={168}>
          <BarChart data={familyData} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid stroke="var(--color-line)" horizontal={false} />
            <XAxis type="number" tick={AXIS} axisLine={false} tickLine={false} allowDecimals={false} />
            <YAxis type="category" dataKey="name" width={64} tick={AXIS} axisLine={false} tickLine={false} />
            <Tooltip {...TIP} />
            <Bar dataKey="可入池" stackId="a" fill="var(--color-brand)" radius={[0, 0, 0, 0]} />
            <Bar dataKey="其他" stackId="a" fill="var(--color-line)" radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </figure>

      <figure className="mf-chart">
        <figcaption>
          <strong>③ IC 分布（0 为分界）</strong>
          <p>柱子落在 0 右侧才是正向预测。右偏且集中，才谈得上稳定；左偏说明方向可能反了。</p>
        </figcaption>
        <ResponsiveContainer width="100%" height={168}>
          <BarChart data={hist} margin={{ top: 4, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" vertical={false} />
            <XAxis dataKey="name" tick={AXIS} axisLine={false} tickLine={false} interval={2} />
            <YAxis tick={AXIS} axisLine={false} tickLine={false} allowDecimals={false} width={28} />
            <Tooltip {...TIP} />
            <ReferenceLine x={hist[Math.floor(bins / 2)]?.name} stroke="var(--color-warn)" strokeDasharray="3 3" />
            <Bar dataKey="数量" fill="#2f7d63" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </figure>

      <figure className="mf-chart">
        <figcaption>
          <strong>④ IC × ICIR（点越大覆盖率越高）</strong>
          <p>右上象限才是“又准又稳”。只高 IC、ICIR 很低，通常是少数几期撑起来的。</p>
        </figcaption>
        <ResponsiveContainer width="100%" height={168}>
          <ScatterChart margin={{ top: 6, right: 14, bottom: 4, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" />
            <XAxis type="number" dataKey="x" name="IC" tick={AXIS} axisLine={false} tickLine={false} tickFormatter={(v: number) => v.toFixed(3)} />
            <YAxis type="number" dataKey="y" name="ICIR" tick={AXIS} axisLine={false} tickLine={false} width={32} />
            <ZAxis type="number" dataKey="z" range={[24, 180]} />
            <ReferenceLine x={0} stroke="var(--color-muted)" strokeDasharray="3 3" />
            <ReferenceLine y={0} stroke="var(--color-muted)" strokeDasharray="3 3" />
            <Tooltip {...TIP} cursor={{ strokeDasharray: '3 3' }} />
            <Scatter data={scatter} fill="var(--color-brand)" fillOpacity={0.62} />
          </ScatterChart>
        </ResponsiveContainer>
      </figure>
    </div>
    <p className="mf-chart-note">
      图为当前筛选结果的描述性统计，逐条指标来自历史记录落盘的 IC/ICIR/覆盖率，未重算、未回测；
      点不显示收益结论，相关性与风格暴露仍未接入。
    </p>
  </section>
}
