// 因子相关性热力图 — 复用组合诊断的逐日平均秩相关矩阵。
// 纯展示组件：不计算、不写盘；数值与口径由调用方的诊断结果提供。
import type { MultifactorDiagnostics } from '../lib/api'

const num = (v: number | null | undefined, d = 2) => (
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—'
)

const cellColor = (v: number | null) => {
  if (v == null || !Number.isFinite(v)) return 'transparent'
  const a = Math.min(0.62, Math.abs(v) * 0.62)
  return v >= 0 ? `rgba(47,125,99,${a.toFixed(2)})` : `rgba(196,86,60,${a.toFixed(2)})`
}

const shortName = (name: string, compact: boolean) => {
  const limit = compact ? 10 : 6
  return name.length > limit ? `${name.slice(0, limit)}…` : name
}

export function FactorCorrelationHeatmap({
  corr, compact = false,
}: {
  corr: MultifactorDiagnostics['corr']
  compact?: boolean
}) {
  return <figure className={`mf-chart mf-corr${compact ? ' mf-corr-compact' : ''}`}>
    <figcaption>
      <strong>{compact ? '相关系数矩阵' : '因子相关性（逐日平均秩相关）'}</strong>
      <p>深绿表示同向排序，深红表示反向排序。相关系数反映本窗口的排序关系，判断是否重复还需核对公式、持仓及其他窗口。</p>
    </figcaption>
    <div className="mf-heat" role="table" aria-label="因子相关性矩阵">
      <div className="mf-heat-row mf-heat-head">
        <span />
        {corr.names.map(n => (
          <span key={n} title={n}>{shortName(n, compact)}</span>
        ))}
      </div>
      {corr.matrix.map((row, i) => (
        <div className="mf-heat-row" key={corr.names[i]}>
          <span title={corr.names[i]}>{shortName(corr.names[i], compact)}</span>
          {row.map((v, j) => (
            <span key={`${i}-${j}`} style={{ background: cellColor(v) }}
              title={`${corr.names[i]} × ${corr.names[j]}: ${num(v, 2)}`}>
              {v == null ? '—' : v.toFixed(2)}
            </span>
          ))}
        </div>
      ))}
    </div>
    <p className="mf-chart-note">
      平均绝对相关（非对角）：{corr.avg_abs_offdiag == null ? '—' : corr.avg_abs_offdiag.toFixed(2)}
      {corr.max_pair && ` · 最高一对：${corr.max_pair.a} × ${corr.max_pair.b} = ${corr.max_pair.corr.toFixed(2)}`}
    </p>
  </figure>
}

export default FactorCorrelationHeatmap
