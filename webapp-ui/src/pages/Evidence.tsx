// 研究证据页只消费后端活动证据注册表；不在网页手写成果卡片、模型数字或状态。
import { Ban, CheckCircle2, CircleDashed, FileText, History, ShieldAlert } from 'lucide-react'
import '../styles/evidence-design.css'
import '../styles/research-lists.css'
import { matchesListSearch } from '../lib/listSearch'
import { useEffect, useState } from 'react'
import {
  api,
  type ActiveEvidenceEntry,
  type ActiveEvidenceRegistry,
  type EvidenceStatus,
  type EvaluationProtocolRegistry,
} from '../lib/api'

const STAGE_LABEL: Record<string, string> = {
  prescreen: '预筛', confirm: '确认', outer: '外样本', portfolio: '组合',
}

const STATUS_META: Record<EvidenceStatus, { label: string; className: string; icon: typeof CheckCircle2 }> = {
  ACTIVE: { label: '活动证据', className: 'border-brand/50 bg-brand/10 text-brand', icon: CheckCircle2 },
  HISTORICAL: { label: '历史证据／不可用于当前结论', className: 'border-line bg-panel2 text-muted', icon: History },
  REVOKED: { label: '历史证据／不可用于当前结论', className: 'border-red-500/60 bg-red-950/25 text-red-300', icon: Ban },
  SUPERSEDED: { label: '已被替代／不可用于当前结论', className: 'border-warn/50 bg-warn/10 text-warn', icon: History },
}

function compactValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? '启用' : '关闭'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

function compactHash(value: string | null): string {
  return value ? value.slice(0, 16) + '…' : '历史链未保留完整哈希'
}

function completionLabel(registry: ActiveEvidenceRegistry): string {
  const { active_completed: done, active_total: total, rate } = registry.completion
  return rate === null ? '无活动证据计入' : done + '/' + total + ' · ' + (rate * 100).toFixed(0) + '%'
}

function EvidenceCard({ entry }: { entry: ActiveEvidenceEntry }) {
  const meta = STATUS_META[entry.status]
  const StatusIcon = meta.icon
  const isActive = entry.status === 'ACTIVE'
  const display = entry.display ?? {}
  const record = display.proven ?? display.historical_record ?? []
  const details: Array<[string, string, string | null]> = [
    ['证据 ID', entry.evidence_id, null],
    ['数据源', entry.data_source, null],
    ['协议引用', entry.protocol_ref, null],
    ['代码 SHA-256', compactHash(entry.code_sha256), entry.code_sha256],
    ['数据 SHA-256', compactHash(entry.data_sha256), entry.data_sha256],
    ['工件 SHA-256', compactHash(entry.artifact_sha256), entry.artifact_sha256],
  ]
  return (
    <section
      className={'evidence-card rounded-xl border p-4 ' + (entry.status === 'REVOKED' ? 'border-red-500/45 bg-red-950/10' : 'border-line bg-panel/60')}
      aria-labelledby={'evidence-' + entry.evidence_id}
    >
      <div className="flex flex-wrap items-start gap-2">
        <FileText size={16} className={isActive ? 'mt-0.5 text-brand' : 'mt-0.5 text-muted'} />
        <div className="min-w-0 flex-1">
          <h2 id={'evidence-' + entry.evidence_id} className="text-sm font-semibold text-ink">
            {entry.title ?? entry.evidence_id}
          </h2>
          {display.summary && <p className="mt-1 text-xs leading-5 text-muted">{display.summary}</p>}
        </div>
        <span className={'inline-flex items-center gap-1.5 rounded border px-2 py-1 text-[11px] font-medium ' + meta.className}>
          <StatusIcon size={12} aria-hidden="true" />{meta.label}
        </span>
      </div>
      {!isActive && entry.revoked_reason && (
        <div role="alert" className="mt-3 rounded-lg border border-red-500/40 bg-red-950/20 px-3 py-2 text-xs leading-5 text-red-200">
          撤销原因：{entry.revoked_reason}
        </div>
      )}
      <div className="evidence-claims mt-4 grid gap-4 text-xs grid-cols-2">
        <div>
          <div className={isActive ? 'mb-1.5 flex items-center gap-1.5 text-brand' : 'mb-1.5 flex items-center gap-1.5 text-muted'}>
            {isActive ? <CheckCircle2 size={13} /> : <History size={13} />}
            {isActive ? '当前证据支持' : '历史记录内容（不承接当前结论）'}
          </div>
          {record.length > 0 ? (
            <ul className="space-y-1.5 leading-5 text-ink/90">{record.map((item) => <li key={item}>· {item}</li>)}</ul>
          ) : <p className="text-muted">没有可用于当前结论的有效结果。</p>}
        </div>
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-warn"><CircleDashed size={13} />结论边界与限制</div>
          <p className="leading-5 text-ink/90">{entry.claim_boundary}</p>
          {(display.limitations ?? []).length > 0 && (
            <ul className="mt-1.5 space-y-1.5 leading-5 text-ink/90">
              {(display.limitations ?? []).map((item) => <li key={item}>· {item}</li>)}
            </ul>
          )}
        </div>
      </div>
      <details className="evidence-audit"><summary>核验信息与文件指纹</summary>
      <dl className="evidence-fingerprints mt-4 grid gap-x-4 gap-y-2 border-t border-line pt-3 text-[11px] grid-cols-3">
        {details.map(([label, value, title]) => (
          <div key={label} className="min-w-0">
            <dt className="text-muted">{label}</dt>
            <dd className="mt-0.5 break-all font-mono text-ink/85" title={title ?? undefined}>{value}</dd>
          </div>
        ))}
      </dl>
      <div className="evidence-file-meta mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-muted">
        <span>工件：<span className="font-mono">{entry.artifact_path}</span></span>
        <span>最近核验：{display.checked_at ?? '未登记'}</span>
        <span>计入完成率：{entry.counts_toward_completion ? '是' : '否'}</span>
        <span>排行榜／首页／答辩：{[entry.include_in_model_leaderboard, entry.include_in_homepage, entry.include_in_defense].map((v) => v ? '是' : '否').join('／')}</span>
      </div>
      </details>
    </section>
  )
}

export function EvidencePage() {
  const [evidence, setEvidence] = useState<ActiveEvidenceRegistry | null>(null)
  const [evidenceError, setEvidenceError] = useState('')
  const [protocols, setProtocols] = useState<EvaluationProtocolRegistry | null>(null)
  const [protocolError, setProtocolError] = useState('')
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState<EvidenceStatus | 'ALL'>('ALL')
  const resetFilters = () => { setQuery(''); setStatus('ALL') }
  const visibleEntries = (evidence?.entries ?? []).filter(entry =>
    (status === 'ALL' || entry.status === status) && matchesListSearch(
      [entry.title, entry.evidence_id, entry.data_source, entry.protocol_ref, entry.claim_boundary], query))

  useEffect(() => {
    let mounted = true
    api.evidenceRegistry().then((value) => { if (mounted) setEvidence(value) }).catch((error: Error) => { if (mounted) setEvidenceError(error.message) })
    api.evaluationProtocols().then((value) => { if (mounted) setProtocols(value) }).catch((error: Error) => { if (mounted) setProtocolError(error.message) })
    return () => { mounted = false }
  }, [])

  return (
    <div className="evidence-workspace mx-auto max-w-6xl space-y-5">
      <header className="page-intro"><h1>研究证据</h1><p>先核对证据状态与结论边界，再查看来源和核验记录。</p></header>
      <section className="rounded-xl border border-line bg-panel/70 p-4">
        <div className="flex flex-wrap items-center gap-2">
          <ShieldAlert size={16} className="text-brand" />
          <h2 className="text-base font-semibold text-ink">活动证据注册表</h2>
          {evidence && <><span className="rounded border border-brand/40 px-2 py-0.5 text-[11px] text-brand">v{evidence.registry_version}</span><span className="ml-auto font-mono text-[10px] text-muted">registry {evidence.registry_hash.slice(0, 16)}…</span></>}
        </div>
        <p className="mt-2 max-w-3xl text-xs leading-5 text-muted">
          页面、完成率、模型排行榜、首页成果、答辩数字和确证合同共用这一份注册表。只有 ACTIVE 证据可以支持当前结论；历史、撤销或已替代记录仅保留审计可见性。
        </p>
        {evidenceError && <div role="alert" className="mt-3 rounded-lg border border-red-500/50 bg-red-950/20 p-3 text-xs leading-5 text-red-200">活动证据注册表读取失败：{evidenceError}。为避免误导，当前不显示任何成果卡片或完成率。</div>}
        {!evidence && !evidenceError && <div className="mt-3 text-xs text-muted">正在核验证据注册表与工件字节…</div>}
        {evidence && <>
          {evidence.notices.map((notice) => <div key={notice.code} role="alert" className="mt-3 flex items-start gap-2 rounded-lg border border-red-500/50 bg-red-950/20 p-3 text-sm leading-6 text-red-100"><Ban size={16} className="mt-1 shrink-0 text-red-300" /><span>{notice.message}</span></div>)}
          <div className="evidence-metrics mt-4 grid gap-2 grid-cols-4">
            <div className="rounded-lg border border-line bg-panel2 p-3"><div className="text-[11px] text-muted">可支持当前结论</div><div className="mt-1 text-lg font-semibold tabular-nums text-ink">{evidence.eligible_evidence_ids.length}</div></div>
            <div className="rounded-lg border border-red-500/30 bg-red-950/10 p-3"><div className="text-[11px] text-red-300">已撤销</div><div className="mt-1 text-lg font-semibold tabular-nums text-red-200">{evidence.status_counts.REVOKED ?? 0}</div></div>
            <div className="rounded-lg border border-line bg-panel2 p-3"><div className="text-[11px] text-muted">活动完成率</div><div className="mt-1 text-sm font-semibold tabular-nums text-ink">{completionLabel(evidence)}</div></div>
            <div className="rounded-lg border border-line bg-panel2 p-3"><div className="text-[11px] text-muted">排行榜／首页／答辩</div><div className="mt-1 text-sm font-semibold tabular-nums text-ink">{evidence.model_leaderboard_evidence_ids.length}／{evidence.homepage_evidence_ids.length}／{evidence.defense_evidence_ids.length}</div></div>
          </div>
          <p className="mt-2 text-[11px] leading-5 text-muted">已从完成率分母排除 {evidence.completion.excluded_non_active} 项非活动证据；这些记录也不会进入排行榜、首页成果或答辩数字。</p>
        </>}
      </section>

      {evidence && <section className="space-y-4" aria-label="证据记录">
        <div className="evidence-toolbar">
          <label>搜索证据<input type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder="标题、证据 ID、数据源或协议" /></label>
          <label>证据状态<select aria-label="证据状态" value={status} onChange={event => setStatus(event.target.value as EvidenceStatus | 'ALL')}>
            <option value="ALL">全部状态</option><option value="ACTIVE">活动证据</option><option value="HISTORICAL">历史证据</option><option value="REVOKED">已撤销</option><option value="SUPERSEDED">已替代</option>
          </select></label>
          <button type="button" disabled={!query && status === 'ALL'} onClick={resetFilters}>重置筛选</button>
          <p role="status">显示 {visibleEntries.length} / {evidence.entries.length} 条证据；顶部统计为完整注册表口径</p>
        </div>
        {visibleEntries.map((entry) => <EvidenceCard key={entry.evidence_id} entry={entry} />)}
        {visibleEntries.length === 0 && <div className="list-no-match"><strong>{evidence.entries.length ? '没有匹配的证据' : '注册表暂无证据记录'}</strong><p>状态和搜索仅影响当前列表，不改变注册表判定。</p>{evidence.entries.length > 0 && <button type="button" onClick={resetFilters}>显示全部证据</button>}</div>}
      </section>}

      <section className="evidence-protocols rounded-xl border border-brand/30 bg-panel/60 p-4">
        <div className="flex flex-wrap items-center gap-2"><ShieldAlert size={15} className="text-brand" /><h2 className="text-sm font-semibold text-ink">统一评价协议注册中心</h2>{protocols && <span className="ml-auto font-mono text-[10px] text-muted">registry {protocols.registry_hash.slice(0, 16)}…</span>}</div>
        <p className="mt-2 text-xs leading-5 text-muted">预筛、确认、外样本和组合层允许不同强度，但差异必须属于明确版本；未登记协议或名实不符时执行层拒绝。</p>
        {protocolError && <div role="alert" className="mt-3 rounded-lg border border-warn/50 bg-warn/5 p-2 text-xs text-warn">评价协议注册表读取失败：{protocolError}</div>}
        {!protocols && !protocolError && <div className="mt-3 text-xs text-muted">正在读取评价协议…</div>}
        {protocols && <div className="evidence-protocol-grid mt-3 grid gap-2 grid-cols-2">{protocols.protocols.map((protocol) => (
          <div key={protocol.protocol_ref} className="min-w-0 rounded-lg border border-line bg-panel2 p-3 text-xs">
            <div className="flex items-start gap-2"><span className="w-12 shrink-0 rounded bg-brand/10 px-1.5 py-0.5 text-center text-[10px] text-brand">{STAGE_LABEL[protocol.stage] ?? protocol.stage}</span><div className="min-w-0 flex-1"><div className="break-all font-semibold text-ink">{protocol.protocol_ref}</div><div className="mt-0.5 text-[11px] leading-4 text-muted">{protocol.description}</div></div><span className="shrink-0 font-mono text-[9px] text-muted">{protocol.protocol_hash.slice(0, 12)}</span></div>
            <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]"><span className="text-muted">标签／周期</span><span className="text-ink">{compactValue(protocol.label.name)}／{compactValue(protocol.holding_period.trading_days)}日</span><span className="text-muted">成交时点</span><span className="text-ink">{protocol.entry_time} → {protocol.exit_time}</span><span className="text-muted">Top-K／调仓</span><span className="text-ink">{compactValue(protocol.top_k.value)}／{compactValue(protocol.rebalance_frequency.trading_days)}日</span><span className="text-muted">成本／可交易</span><span className="text-ink">{protocol.cost_model.enabled ? '启用' : '关闭'}／已登记</span></div>
            {protocol.claim_boundary && <div className="mt-2 border-t border-line pt-2 text-[10px] leading-4 text-muted">结论边界：{protocol.claim_boundary}</div>}
          </div>
        ))}</div>}
      </section>
      <p className="rounded-lg border border-line bg-panel2 p-3 text-[11px] leading-5 text-muted">本页是审计导览，不是收益承诺。注册表状态优先于文件是否仍存在：文件保留只代表可追溯，不代表仍可用于当前结论。</p>
    </div>
  )
}
