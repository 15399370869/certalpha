export function LoadingBlock({ label = '正在读取数据', compact = false }: { label?: string; compact?: boolean }) {
  return <div className={`loading-block ${compact ? 'is-compact' : ''}`} role="status" aria-busy="true" aria-label={label}>
    <span className="sr-only">{label}</span>
    <div aria-hidden="true" className="loading-lines"><span /><span /><span /></div>
  </div>
}
