import { useGenerationModels } from '../lib/generationModels'

export function GenerationModelSelect({ value, onChange, label = '生成模型', disabled, defaultLabel }: {
  value: string
  onChange: (value: string) => void
  label?: string
  disabled?: boolean
  defaultLabel?: string
}) {
  const options = useGenerationModels()
  const names = [...new Set([options.current, value, ...options.models].filter(Boolean))]
  return <label className="inline-flex max-w-full min-w-0 items-center gap-2 text-xs text-muted">
    <span className="shrink-0">{label}</span>
    <select aria-label={label} value={value} disabled={disabled}
      className="min-w-0 max-w-60 rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink disabled:opacity-60"
      onChange={e => onChange(e.target.value)}>
      <option value="">{defaultLabel || ('跟随默认' + (options.current ? ' · ' + options.current : ''))}</option>
      {names.map(name => <option key={name} value={name}>{name}</option>)}
    </select>
  </label>
}
