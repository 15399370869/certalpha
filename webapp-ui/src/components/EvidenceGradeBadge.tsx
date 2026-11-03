import { AlertTriangle, ShieldCheck } from 'lucide-react'
import type { FactorEvidenceGrade } from '../lib/api'

const LEVEL_NAMES: Record<FactorEvidenceGrade['evidence_code'], string> = {
  E0: '无依据',
  E1: 'AI 解释',
  E2: '主题相关文献',
  E3: '机制得到原文支持',
  E4: '方法与论文基本一致',
  E5: '完整复现并独立验证',
}

const UNGRADED_FACTOR_EVIDENCE: FactorEvidenceGrade = {
  schema: 'certalpha-factor-evidence-grade-v1',
  implementation_type: 'AI 自主假设',
  evidence_code: 'E0',
  evidence_level: 'E0 无依据',
  task_drift: false,
  nli_labels: [],
  grade_cap_reasons: [],
  missing_for_upgrade: ['尚未取得服务端证据判定'],
  basis: {},
}

function normalizedGrade(grade?: FactorEvidenceGrade | null): FactorEvidenceGrade {
  if (!grade || !(grade.evidence_code in LEVEL_NAMES)) return UNGRADED_FACTOR_EVIDENCE
  const normalized = {
    ...UNGRADED_FACTOR_EVIDENCE,
    ...grade,
    nli_labels: Array.isArray(grade.nli_labels) ? grade.nli_labels : [],
    grade_cap_reasons: Array.isArray(grade.grade_cap_reasons) ? grade.grade_cap_reasons : [],
    missing_for_upgrade: Array.isArray(grade.missing_for_upgrade) ? grade.missing_for_upgrade : [],
    basis: grade.basis && typeof grade.basis === 'object' ? grade.basis : {},
  }
  if (normalized.task_drift && Number(normalized.evidence_code.slice(1)) > 3) {
    return {
      ...normalized,
      evidence_code: 'E3',
      evidence_level: 'E3 机制得到原文支持',
      grade_cap_reasons: [...normalized.grade_cap_reasons, '界面安全降级：任务漂移不得高于 E3'],
    }
  }
  return normalized
}

export function EvidenceGradeBadge({ grade, compact = false }: {
  grade?: FactorEvidenceGrade | null
  compact?: boolean
}) {
  const g = normalizedGrade(grade)
  const drift = g.task_drift
  const codeNum = Number(g.evidence_code.slice(1)) || 0
  const tone = drift || codeNum <= 1
    ? 'border-warn/50 bg-warn/5 text-warn'
    : codeNum >= 4
      ? 'border-ok/50 bg-ok/5 text-ok'
      : 'border-brand-dim/50 bg-brand/5 text-brand'
  const Icon = drift ? AlertTriangle : ShieldCheck
  const levelName = LEVEL_NAMES[g.evidence_code]
  const title = [
    `实现类型：${g.implementation_type}`,
    `证据等级：${g.evidence_code} · ${levelName}`,
    ...g.grade_cap_reasons,
    g.missing_for_upgrade.length ? `升级尚缺：${g.missing_for_upgrade.join('；')}` : '',
  ].filter(Boolean).join('\n')
  return (
    <span title={title} aria-label={`实现类型 ${g.implementation_type}，证据等级 ${g.evidence_code} ${levelName}`}
      className={`inline-flex max-w-full flex-wrap items-center gap-x-1.5 gap-y-0.5 rounded border px-2 py-0.5 text-[11px] ${tone}`}>
      <Icon size={11} />
      <span>{g.implementation_type}</span>
      <span aria-hidden className="opacity-60">·</span>
      <b><span className="font-mono">{g.evidence_code}</span> · {levelName}</b>
      {!compact && drift && <span>· 任务漂移上限 E3</span>}
    </span>
  )
}
