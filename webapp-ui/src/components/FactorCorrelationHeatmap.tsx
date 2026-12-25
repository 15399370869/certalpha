// 因子相关性热力图 — 复用组合诊断的逐日平均秩相关矩阵。
// 纯展示组件：不计算、不写盘；数值与口径由调用方的诊断结果提供。
import { useState } from 'react'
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
  const [absolute, setAbsolute] = useState(false)
  return <figure className={`mf-chart mf-corr${compact ? ' mf-corr-compact' : ''}`}>
    <figcaption>
      <strong>{compact ? '相关系数矩阵' : '因子相关性（逐日平均秩相关）'}</strong>
      <button className="mf-inline" type="button" aria-pressed={absolute}
        onClick={()=>setAbsolute(v=>!v)}>{absolute ? '查看有符号均值' : '查看平均绝对相关'}</button>
      <p>{absolute ? '每个调仓日先取相关系数绝对值，再求平均。颜色越深，排序关联越强。' :
        '有符号均值中，绿色代表同向，红色代表反向。方向变化可能使均值接近零。'}</p>
    </figcaption>
    <div className="mf-heat" role="table" aria-label="因子相关性矩阵">
      <div className="mf-heat-row mf-heat-head">
        <span />
        {corr.names.map((n,i) => (
          <span key={i} title={n}>{shortName(n, compact)}</span>
        ))}
      </div>
      {(absolute ? corr.abs_matrix : corr.matrix).map((row, i) => (
        <div className="mf-heat-row" key={i}>
          <span title={corr.names[i]}>{shortName(corr.names[i], compact)}</span>
          {row.map((v, j) => (
            <span key={`${i}-${j}`} style={{ background: cellColor(v) }}
              title={`${corr.names[i]} × ${corr.names[j]} · 均值 ${num(corr.matrix[i][j])} · 绝对均值 ${num(corr.abs_matrix[i][j])} · ${corr.counts[i][j]} 期`}>
              {v == null ? '—' : v.toFixed(2)}
            </span>
          ))}
        </div>
      ))}
    </div>
    <p className="mf-chart-note">
      平均绝对相关（非对角）：{corr.avg_abs_offdiag == null ? '—' : corr.avg_abs_offdiag.toFixed(2)}
      {corr.max_pair && ` · 绝对均值最高的一对 ${corr.max_pair.a} × ${corr.max_pair.b} = ${corr.max_pair.mean_abs.toFixed(2)}（有符号均值 ${corr.max_pair.corr.toFixed(2)}，${corr.max_pair.n} 期）`}
    </p>
  </figure>
}

export default FactorCorrelationHeatmap
