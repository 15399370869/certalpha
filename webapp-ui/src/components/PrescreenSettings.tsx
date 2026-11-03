import { useEffect, useState } from 'react'
import { api, type PrescreenOptions } from '../lib/api'

const names: Record<string, string> = {
  min_abs_rankic: '最低 |RankIC|', min_icir: '最低 ICIR',
  min_coverage: '最低有效覆盖率', max_turnover: '最高日均换手',
}

export function PrescreenSettings({ value, onChange, onValid }: {
  value: PrescreenOptions; onChange: (value: PrescreenOptions) => void; onValid: (ok: boolean) => void
}) {
  const [catalog, setCatalog] = useState<Awaited<ReturnType<typeof api.prescreenOptions>> | null>(null)
  const [error, setError] = useState('')
  useEffect(() => { api.prescreenOptions().then(setCatalog).catch(() => setError('初筛设置读取失败，请刷新后重试')) }, [])
  const thresholds = value.preset === 'custom' ? value.thresholds : catalog?.presets[value.preset]
  const valid = Boolean(catalog && thresholds && Object.keys(names).every((key) => {
    const n = thresholds[key], range = catalog.ranges[key]
    return Number.isFinite(n) && n >= range[0] && n <= range[1]
  }) && (value.preset === 'default' || value.rationale?.trim()))
  useEffect(() => { onValid(valid) }, [valid, onValid])
  return <fieldset className="mt-3 border-t border-line pt-3">
    <legend className="text-sm font-medium">探索初筛参数</legend>
    <div className="flex flex-wrap items-end gap-3">
      <label className="text-xs text-muted">筛选方式
        <select aria-label="初筛方式" className="ml-2 rounded border border-line bg-panel2 px-2 py-1.5"
          disabled={!catalog} value={value.preset} onChange={(e) => {
            const preset = e.target.value as PrescreenOptions['preset']
            onChange({ preset, rationale: value.rationale ?? '', ...(preset === 'custom' ? { thresholds: { ...thresholds } } : {}) })
          }}>
          <option value="default">默认初筛</option><option value="explore">探索初筛（放宽信号门槛）</option><option value="custom">自定义初筛</option>
        </select>
      </label>
      {catalog && thresholds && Object.entries(names).map(([key, label]) => <label key={key} className="text-xs text-muted">
        {label}<input aria-label={label} type="number" step="0.01" min={catalog.ranges[key][0]} max={catalog.ranges[key][1]}
          className="ml-2 w-20 rounded border border-line bg-bg px-2 py-1.5 disabled:opacity-60"
          disabled={value.preset !== 'custom'} value={Number.isFinite(thresholds[key]) ? thresholds[key] : ''}
          onChange={(e) => onChange({ ...value, thresholds: { ...thresholds, [key]: e.target.value === '' ? NaN : Number(e.target.value) } })} />
      </label>)}
    </div>
    {value.preset !== 'default' && <label className="mt-2 block text-xs text-muted">调整理由（运行前登记）
      <input aria-label="初筛调整理由" maxLength={1000} value={value.rationale ?? ''}
        onChange={(e) => onChange({ ...value, rationale: e.target.value })}
        className="mt-1 w-full rounded border border-line bg-bg px-3 py-2 text-sm" placeholder="例如：探索较弱但稳定的信号，后续仍按冻结标准验收" />
    </label>}
    <p className="mt-2 text-xs text-muted">仅影响候选探索；通过初筛不代表正式接受。有效截面至少 20 日，数据掩码、时间隔离与正式验收标准保持不变。每次参数选择随任务冻结，改变参数会产生新的探索口径。</p>
    {error && <p role="alert" className="mt-1 text-xs text-warn">{error}</p>}
    {catalog && !valid && <p role="alert" className="mt-1 text-xs text-warn">请填写调整理由，并确保所有参数在允许范围内。</p>}
  </fieldset>
}
