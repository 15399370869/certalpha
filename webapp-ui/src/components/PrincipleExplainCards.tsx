// 原理讲解 — 数学/经济/金融三方面统一为单一「原理」块(实验室与 AI 面板共用)
// 数学段支持 LaTeX 公式渲染(\(...\)/$$...$$), 修复公式显示乱码
import { Sparkles } from 'lucide-react'
import type { PrincipleExplain } from '../lib/api'
import { TexText } from './TexText'

const ASPECTS: { key: keyof PrincipleExplain; label: string }[] = [
  { key: 'math', label: '数学' },
  { key: 'econ', label: '经济' },
  { key: 'finance', label: '金融' },
]

export function PrincipleExplainCards({ explain, compact = false }: {
  explain?: PrincipleExplain | null
  compact?: boolean
}) {
  if (!explain) return null
  const parts = ASPECTS
    .map(({ key, label }) => (explain[key] ? { label, text: String(explain[key]) } : null))
    .filter((x): x is { label: string; text: string } => x != null)
  if (parts.length === 0) return null

  return (
    <div className="rounded border border-line bg-panel2/40 p-3">
      <div className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-ink">
        <Sparkles size={12} className="text-brand" aria-hidden /> 原理
        {explain.source === 'llm' && (
          <span className="text-[10px] font-normal text-muted">· LLM 生成</span>
        )}
      </div>
      {compact ? (
        <p className="line-clamp-3 text-[11px] leading-relaxed text-muted">
          {parts.map((p) => (
            <span key={p.label}>
              <span className="text-ink">{p.label}: </span>
              <TexText text={p.text} />{' '}
            </span>
          ))}
        </p>
      ) : (
        <div className="space-y-2">
          {parts.map((p) => (
            <div key={p.label}>
              <div className="text-[11px] font-medium text-ink">{p.label}原理</div>
              <p className="text-xs leading-relaxed text-muted">
                <TexText text={p.text} />
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
