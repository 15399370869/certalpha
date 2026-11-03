// 共享 UI 组件 — 审计级研究控制台视觉(克制/专业/无霓虹)
import type { ReactNode } from 'react'
import type { RunStatus } from '../lib/api'

/* ---------- 状态徽章 ---------- */
const STATUS_LABEL: Record<RunStatus, string> = {
  queued: '排队中',
  running: '运行中',
  success: '执行完成',
  rejected: '已拒绝',
  needs_revision: '证据不足',
  duplicate: '重复运行',
  blacklisted: '已跳过（黑名单）',
  not_evaluated: '未评价',
  cancelled: '已取消',
  interrupted: '已中断',
  timeout: '运行超时',
  failed: '执行失败',
}
const STATUS_COLOR: Record<RunStatus, string> = {
  queued: 'text-muted border-line',
  running: 'text-brand border-brand-dim',
  success: 'text-ok border-ok/40',
  rejected: 'text-bad border-bad/40',
  needs_revision: 'text-warn border-warn/40',
  duplicate: 'text-muted border-line',
  blacklisted: 'text-muted border-line',
  not_evaluated: 'text-warn border-warn/40',
  cancelled: 'text-muted border-line',
  interrupted: 'text-warn border-warn/40',
  timeout: 'text-bad border-bad/60',
  failed: 'text-bad border-bad/60',
}
const STATUS_NOTE: Record<RunStatus, string> = {
  queued: '任务已创建，等待执行',
  running: '正在执行研究任务…',
  success: '执行已完成；研究结论以单独的研究判定和证据记录为准',
  rejected: '已拒绝：未通过某项研究规则',
  needs_revision: '证据不足：需要补充样本或研究，不得强行判定通过',
  duplicate: '该表达式已运行过，已复用历史结果（不计入新试验）',
  blacklisted: '该表达式位于黑名单，本次没有执行评价',
  not_evaluated: '数据、静态检查或工程条件不足，本次未形成研究判定',
  cancelled: '用户取消，未形成研究判定',
  interrupted: '服务重启导致任务中断，未恢复旧执行权',
  timeout: '任务超时并终止，未形成研究判定',
  failed: '执行失败：需要查看 stderr',
}

export function StatusBadge({ status, long = false, kind = '' }: { status: RunStatus; long?: boolean; kind?: string }) {
  // ai_generate 的 success 只是"候选已生成(未经回测)", 不是通过检验——
  // 若仍标"通过基础验证"会误导读成"无数据却通过"。这里按 kind 区分开。
  const isAiCandidate = kind === 'ai_generate' && status === 'success'
  const label = isAiCandidate ? '已生成（待检验）' : STATUS_LABEL[status]
  const note = isAiCandidate ? '候选表达式生成成功，尚未进行回测检验 — 请运行预筛/严格确认' : STATUS_NOTE[status]
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs font-medium ${STATUS_COLOR[status] ?? STATUS_COLOR.queued}`}
      role="status"
    >
      <Dot status={status} />
      {long ? `${label} — ${note}` : label}
    </span>
  )
}

function Dot({ status }: { status: RunStatus }) {
  const cls =
    status === 'success' ? 'bg-ok'
    : status === 'rejected' || status === 'failed' ? 'bg-bad'
    : status === 'needs_revision' ? 'bg-warn'
    : status === 'running' ? 'bg-brand animate-pulse'
    : 'bg-muted'
  return <span aria-hidden className={`inline-block h-1.5 w-1.5 rounded-full ${cls}`} />
}

/* ---------- 面板/卡片 ---------- */
export function Panel({ children, className = '' }: { children: ReactNode; className?: string }) {
  return (
    <section className={`ui-panel rounded-xl border border-line bg-panel ${className}`}>{children}</section>
  )
}

export function PanelHead({ title, sub, right }: { title: string; sub?: string; right?: ReactNode }) {
  return (
    <header className="ui-panel-head flex items-start justify-between gap-4 border-b border-line px-5 py-3.5">
      <div>
        <h2 className="text-base font-semibold">{title}</h2>
        {sub && <p className="mt-0.5 text-xs text-muted">{sub}</p>}
      </div>
      {right}
    </header>
  )
}

export function MetricCard({ label, value, sub, mono = false }: {
  label: string; value: ReactNode; sub?: string; mono?: boolean
}) {
  return (
    <div className="rounded-lg bg-panel2/55 px-4 py-3.5">
      <div className="text-xs text-muted">{label}</div>
      <div className={`mt-1.5 text-xl font-semibold text-ink ${mono ? 'font-mono tracking-tight' : ''}`}>
        {value}
      </div>
      {sub && <div className="mt-1 text-xs leading-relaxed text-muted" title={sub}>{sub}</div>}
    </div>
  )
}

/* ---------- 按钮 ---------- */
export function Btn({ children, onClick, variant = 'ghost', disabled, title, className = '' }: {
  children: ReactNode
  onClick?: () => void
  variant?: 'primary' | 'ghost' | 'danger-ghost'
  disabled?: boolean
  title?: string
  className?: string
}) {
  const base =
    'inline-flex items-center justify-center gap-1.5 rounded-md px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50'
  const skin =
    variant === 'primary'
      ? 'bg-action text-white hover:bg-action-hover active:translate-y-px'
      : variant === 'danger-ghost'
        ? 'border border-bad/40 text-bad hover:bg-bad/10'
        : 'border border-line bg-panel2 text-ink hover:border-brand-dim hover:text-brand'
  return (
    <button type="button" onClick={onClick} disabled={disabled} title={title}
      className={`${base} ${skin} ${className}`}>
      {children}
    </button>
  )
}

/* ---------- 日志面板 ---------- */
export function LogPane({ stdout, stderr }: { stdout: string; stderr: string }) {
  return (
    <div className="space-y-3">
      <div>
        <div className="mb-1 text-xs font-medium text-muted">stdout（标准输出）</div>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded border border-line bg-bg p-3 font-mono text-xs leading-relaxed text-ink/85">
          {stdout || '（暂无输出）'}
        </pre>
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-muted">stderr（错误输出）</div>
        <pre className={`max-h-40 overflow-auto whitespace-pre-wrap rounded border p-3 font-mono text-xs leading-relaxed ${stderr ? 'border-bad/30 bg-bad/5 text-bad/90' : 'border-line bg-bg text-muted'}`}>
          {stderr || '（无错误输出）'}
        </pre>
      </div>
    </div>
  )
}

/* ---------- 空状态 / 加载 ---------- */
export function Empty({ text }: { text: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      <div className="h-8 w-8 rounded-full border border-dashed border-line" aria-hidden />
      <p className="text-sm text-muted">{text}</p>
    </div>
  )
}

export function Spinner({ text }: { text?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm text-muted" role="status" aria-live="polite">
      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-brand-dim border-t-brand" aria-hidden />
      {text ?? '加载中…'}
    </span>
  )
}

/* ---------- 首屏轨道图形: AI × EVIDENCE ---------- */
export function OrbitMark() {
  const tags = ['NO AUTO-FILL', 'PIT BOUND', 'FAIL CLOSED']
  return (
    <div className="relative flex h-44 w-44 shrink-0 items-center justify-center" aria-hidden>
      <div className="absolute inset-0 rounded-full border border-line" />
      <div className="absolute inset-4 rounded-full border border-dashed border-line" />
      <div className="absolute -top-1.5 left-1/2 -translate-x-1/2 rounded-full border border-brand-dim bg-panel px-2 py-0.5 font-mono text-[10px] text-brand">
        {tags[0]}
      </div>
      <div className="absolute -bottom-1.5 left-1/2 -translate-x-1/2 rounded-full border border-brand-dim bg-panel px-2 py-0.5 font-mono text-[10px] text-brand">
        {tags[1]}
      </div>
      <div className="absolute left-0 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-brand-dim bg-panel px-2 py-0.5 font-mono text-[10px] text-brand">
        {tags[2]}
      </div>
      <div className="absolute right-0 top-1/2 h-2 w-2 -translate-y-1/2 translate-x-1/2 rounded-full bg-brand shadow-none" />
      <div className="text-center">
        <div className="font-mono text-sm font-bold tracking-widest text-ink">AI ×</div>
        <div className="font-mono text-sm font-bold tracking-widest text-brand">EVIDENCE</div>
      </div>
    </div>
  )
}

/* ---------- 指标行(结果中心: 数值 + 中文解释) ---------- */
export function MetricRow({ name, value, explain, tone }: {
  name: string; value: string; explain: string; tone?: 'ok' | 'warn' | 'bad' | null
}) {
  const color = tone === 'ok' ? 'text-ok' : tone === 'warn' ? 'text-warn' : tone === 'bad' ? 'text-bad' : 'text-ink'
  return (
    <div className="grid grid-cols-[110px_1fr] gap-x-4 border-b border-line/60 px-5 py-2.5 last:border-0">
      <div className="flex items-center gap-2">
        <span className="font-mono text-xs font-semibold text-ink">{name}</span>
      </div>
      <div className="flex items-baseline justify-between gap-4">
        <span className={`font-mono text-sm ${color}`}>{value}</span>
        <span className="text-right text-xs text-muted">{explain}</span>
      </div>
    </div>
  )
}

