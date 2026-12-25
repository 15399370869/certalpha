import { useState } from 'react'
/** Deterministic tool output: preserve numbers and hashes as plain text. */
export function TruncationReport({ text, model }: { text: string; model?: string }) {
  const [expanded, setExpanded] = useState(false)
  const lines = text.split('\n').filter(Boolean)
  const clean = (line: string) => line.replace(/^#{1,6}\s+/, '').replace(/\*\*|`/g, '')
  const cells = (line: string) => line.replace(/^\||\|$/g, '').split('|').map(c => clean(c.trim()))
  const tableStart = lines.findIndex(l => l.startsWith('|'))
  const tableEnd = lines.findIndex((l, i) => i > tableStart && !l.startsWith('|'))
  const after = tableEnd < 0 ? lines.length : tableEnd
  return <section aria-label="截断探针真实计算报告" className={expanded ? 'fixed inset-0 z-50 overflow-auto bg-bg p-6 text-sm text-ink' : 'rounded-lg border border-bad/40 bg-panel p-5 text-sm text-ink'}>
    <div className="mb-2 flex items-center justify-between gap-2 text-xs text-brand">
      <p>CertAlpha · 系统实算报告 · detect_lookahead{model ? ` · 会话模型 ${model}` : ''}</p>
      <button type="button" onClick={() => setExpanded(!expanded)} className="shrink-0 rounded border border-line px-2 py-1">{expanded ? '返回对话' : '展开演示报告'}</button>
    </div>
    <h2 className="mb-2 text-xl font-semibold">{clean(lines[0] || '')}</h2>
    <p className="mb-4 text-xs text-muted">{clean(lines[1] || '')}</p>
    {tableStart >= 0 && <div className="overflow-x-auto"><table className="mb-4 w-full border-collapse text-left text-sm">
      <thead><tr>{cells(lines[tableStart]).map(c => <th key={c} className="border-b border-line px-3 py-2 text-muted">{c}</th>)}</tr></thead>
      <tbody>{lines.slice(tableStart + 2, after).map((row, i) => <tr key={row} className={i === 1 ? 'bg-bad/10' : ''}>
        {cells(row).map((c, j) => <td key={j} className={`border-b border-line px-3 py-3 ${j === 4 ? (i === 1 ? 'font-semibold text-bad' : 'text-ok') : j === 1 ? 'font-mono text-xs' : ''}`}>{c}</td>)}
      </tr>)}</tbody>
    </table></div>}
    <div className="space-y-2">{lines.slice(after).map((line, i) => <p key={i}
      className={line.startsWith('**') ? 'font-semibold' : line.startsWith('复现') || line.startsWith('数据指纹') ? 'text-xs text-muted break-all' : 'text-sm text-ink/85'}>{clean(line)}</p>)}</div>
  </section>
}
