// 候选因子卡片 — 公式/经济解释/引用状态/当前状态(诚实标注, 不自动补填引用)
import { FileText, Play } from 'lucide-react'
import type { FactorCandidate } from '../lib/api'
import { EvidenceGradeBadge } from './EvidenceGradeBadge'
import { Btn } from './ui'

export function FactorCard({ f, onRun, onView }: {
  f: FactorCandidate
  onRun?: (f: FactorCandidate, kind: 'prescreen' | 'confirm') => void
  onView?: (f: FactorCandidate) => void
}) {
  const insufficient = f.citationStatus.startsWith('证据不足')
  return (
    <article className="rounded-lg border border-line bg-panel p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold">{f.name}</h3>
          <div className="mt-0.5 text-xs text-muted">
            家族 <span className="font-mono">{f.family}</span>
            ｜ 机制 <span className="text-ink/80">{f.mechanism || '—'}</span>
          </div>
        </div>
        <span className={`shrink-0 rounded border px-2 py-0.5 text-xs ${
          insufficient ? 'border-warn/40 text-warn' : 'border-line text-muted'
        }`}>
          {f.state || '待验证'}
        </span>
      </div>

      <pre className="mt-3 overflow-x-auto whitespace-pre-wrap break-all rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-brand/90">
        {f.expression}
      </pre>

      <div className="mt-2">
        <EvidenceGradeBadge grade={f.evidence_grade} />
      </div>

      <p className="mt-3 text-xs leading-relaxed text-muted">{f.economic_rationale}</p>

      <div className={`mt-3 flex items-start gap-1.5 text-xs ${insufficient ? 'text-warn' : 'text-muted'}`}>
        <FileText size={13} className="mt-0.5 shrink-0" aria-hidden />
        <span>{f.citationStatus}</span>
      </div>

      {(onRun || onView) && (
        <div className="mt-4 flex flex-wrap gap-2 border-t border-line/60 pt-3.5">
          {onView && (
            <Btn onClick={() => onView(f)}>
              查看验证结果
            </Btn>
          )}
          {onRun && (
            <>
              <Btn variant="primary" onClick={() => onRun(f, 'prescreen')}>
                <Play size={13} /> 运行预筛/回测
              </Btn>
              <Btn onClick={() => onRun(f, 'confirm')}>运行严格确认</Btn>
            </>
          )}
        </div>
      )}
    </article>
  )
}
