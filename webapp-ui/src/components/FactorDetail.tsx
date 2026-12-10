// 因子详情抽屉：点击因子后查看表达式、指标与研究信息（仿 BRAIN Properties）。
import { useEffect, useState } from 'react'
import { Check, Copy, Minus, Plus, X } from 'lucide-react'
import type { HistoryRow } from '../lib/api'

const FAMILY_ZH: Record<string, string> = {
  price_volume: '量价', reversal: '反转', momentum: '动量', lowvol: '低波动',
  fundamental: '基本面', intraday: '日内高频', cross_market: '跨市场',
  combination: '因子组合', composite: '复合', mined: '挖掘候选',
  sweep: '参数扫描', event: '事件', sentiment: '情绪',
}
const VERDICT_ZH: Record<string, string> = {
  confirm_passed: '严格确认通过', confirm_rejected: '确认拒绝',
  prescreen_passed: '仅预筛通过', prescreen_rejected: '预筛拒绝',
  needs_revision: '需修订', draft: '探索性候选', not_evaluated: '未评价',
}

const fmt = (v: number | null | undefined, d = 4) => (
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—'
)
const pct = (v: number | null | undefined) => (
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—'
)

export function FactorDetail({ row, selected, full, onToggle, onClose }: {
  row: HistoryRow
  selected: boolean
  full?: boolean
  onToggle: () => void
  onClose: () => void
}) {
  const [copied, setCopied] = useState(false)
  const m = row.metrics || {}
  const verdict = row.research_verdict || row.research_verdict_effective || ''
  const family = FAMILY_ZH[row.factor.family || ''] || row.factor.family || '未标注'

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(row.factor.expression)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }

  return <div className="fx-detail-overlay" role="dialog" aria-modal="true"
    aria-label={`因子详情 ${row.factor.name}`} onClick={onClose}>
    <aside className="fx-detail" onClick={e => e.stopPropagation()}>
      <header className="fx-detail-head">
        <div>
          <h2>{row.factor.name || '未命名因子'}</h2>
          <div className="fx-detail-tags">
            <em>{family}</em>
            <em className={verdict === 'confirm_passed' ? 'ok' : ''}>
              {VERDICT_ZH[verdict] || verdict || '状态待核实'}
            </em>
            {row.verdict_source === 'derived_on_read' && <em title="历史记录未落库判定，按运行状态派生">派生判定</em>}
          </div>
        </div>
        <button type="button" className="fx-detail-close" onClick={onClose} aria-label="关闭">
          <X size={18} />
        </button>
      </header>

      <section className="fx-detail-block">
        <div className="fx-detail-block-head">
          <strong>表达式</strong>
          <button type="button" onClick={() => void copy()}>
            {copied ? <Check size={13} /> : <Copy size={13} />}{copied ? '已复制' : '复制'}
          </button>
        </div>
        <pre className="fx-detail-code">{row.factor.expression}</pre>
      </section>

      <section className="fx-detail-block">
        <strong>关键指标</strong>
        <div className="fx-detail-metrics">
          <div><span>IC</span><b>{fmt(m.rankic)}</b></div>
          <div><span>ICIR</span><b>{fmt(m.icir, 3)}</b></div>
          <div><span>覆盖</span><b>{pct(m.coverage)}</b></div>
          <div><span>换手</span><b>{pct(m.turnover)}</b></div>
          <div><span>DSR</span><b>{fmt(m.dsr, 3)}</b></div>
          <div><span>PBO</span><b>{fmt(m.pbo, 3)}</b></div>
        </div>
        <p className="fx-detail-note">
          IC/ICIR 来自该次预筛或确认的原始记录，不是本页重新计算；组合层增量需到“相关性与增量”计算。
        </p>
      </section>

      <section className="fx-detail-block">
        <strong>研究信息</strong>
        <dl className="fx-detail-info">
          <div><dt>运行 ID</dt><dd><code>{row.runId}</code></dd></div>
          <div><dt>股票池</dt><dd>{row.data_universe || '待核实'}</dd></div>
          <div><dt>开始时间</dt><dd>{row.startedAt || '—'}</dd></div>
          <div><dt>证据等级</dt><dd>{row.factor.evidence_grade
            ? `${row.factor.evidence_grade.evidence_code} · ${row.factor.evidence_grade.implementation_type}`
            : '—'}</dd></div>
          {row.factor.hypothesis && <div><dt>假设</dt><dd>{row.factor.hypothesis}</dd></div>}
          {row.factor.mechanism && <div><dt>机制</dt><dd>{row.factor.mechanism}</dd></div>}
          {row.reason && <div><dt>判定说明</dt><dd>{row.reason}</dd></div>}
        </dl>
      </section>

      <footer className="fx-detail-actions">
        <button type="button" disabled={full} className={selected ? '' : 'primary'} onClick={onToggle}>
          {selected ? <><Minus size={14} /> 移出组合</> : full ? '草案已满 10 个' : <><Plus size={14} /> 加入组合</>}
        </button>
        <button type="button" onClick={onClose}>关闭</button>
      </footer>
    </aside>
  </div>
}
