import { afterCommit } from '../lib/afterCommit'
import { FailureTraceCard } from '../components/FailureTraceCard'
import { WorkspacePath } from '../components/IterationTree'
import { ResearchTrail } from '../components/ResearchTrail'
import { BranchFeedbackCard } from '../components/BranchFeedbackCard'
import { matchesListSearch } from '../lib/listSearch'
import '../styles/research-lists.css'
// 历史结果 — 聚宽策略列表风格: 名称/时间/类型/状态 + 点击行内展开完整结果
// (指标条 + 回测图 + 指纹 + 报告快照, 替代独立结果中心页)
// 筛选: 类型(全部/预筛/严格确认/AI生成) + 状态 + 仅看收藏 + 按指标排序(最优在前)
import { AlertTriangle, Check, CheckCircle2, ChevronDown, ChevronRight, Code2, FileSearch, GitBranch, RefreshCw, ShieldCheck, Star, Sparkles, XCircle } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import type { HistoryRow, ReportSnapshot, TrialSummary, LedgerReviewRow } from '../lib/api'
import { api } from '../lib/api'
import { BacktestChart } from '../components/BacktestChart'
import { paperSeries } from '../lib/backtestChart'
import { HistoryForwardValidationPanel } from '../components/HistoryForwardValidationPanel'
import { ValidationCenter } from '../components/ValidationCenter'
import { PortfolioEvaluationPanel } from '../components/PortfolioEvaluationPanel'
import { StyleAttributionPanel } from '../components/StyleAttributionPanel'
import { Empty, MetricCard, Panel, PanelHead, StatusBadge } from '../components/ui'
import { LoadingBlock } from '../components/LoadingBlock'
import { useWorkspace } from '../state'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'

type KindFilter = 'all' | 'prescreen' | 'confirm' | 'ai_generate'
type StatusFilter = 'all' | 'success' | 'rejected' | 'needs_revision' | 'duplicate' | 'failed'
type SortKey = 'time' | 'rankic' | 'icir' | 'dsr' | 'sharpe' | 'max_dd' | 'coverage' | 'pbo' | 'signal_halflife_days'

const SORT_LABELS: Record<SortKey, string> = {
  time: '时间(最新)', rankic: 'RankIC 最高', icir: 'ICIR 最高', dsr: 'DSR 最高',
  sharpe: '成交账本 Sharpe 最高', max_dd: '成交账本回撤最浅', coverage: '覆盖度最高', pbo: 'PBO 最低(防过拟合)',
  signal_halflife_days: '信号半衰期最长',
}

export function HistoryPage() {
  const [validation, setValidation] = useState(() => location.hash === '#validation')
  useEffect(() => {
    const sync = () => setValidation(location.hash === '#validation')
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
  }, [])
  return <div className="history-workspace space-y-4">
    <header className="page-intro"><h1>历史结果</h1>
      <nav className="mt-3 flex gap-5 text-sm" aria-label="历史结果视图">
        <a href="#records" aria-current={!validation ? 'page' : undefined} className={!validation ? 'text-brand font-semibold' : 'text-muted'}>运行记录</a>
        <a href="#validation" aria-current={validation ? 'page' : undefined} className={validation ? 'text-brand font-semibold' : 'text-muted'}>因子验证中心</a>
      </nav>
    </header>
    {validation ? <ValidationCenter /> : <RunHistory />}
  </div>
}

const reviewLabels = {
  single_candidate: '单个候选', multiple_candidates: '多个候选',
  already_observed: '已有观测', no_candidate: '缺少候选',
}

function LedgerReview({rows,total}: {rows:LedgerReviewRow[];total:number}) {
  if (!rows.length) return null
  return <details className="mt-3">
    <summary className="cursor-pointer text-text">查看待核查观测（{rows.length} / {total}）</summary>
    <p className="my-2">候选须匹配因子、公式和协议。原编号可能有误，候选仅供核对，系统不会自动重新关联。每条最多展示 8 个候选。</p>
    <div className="max-h-80 overflow-auto rounded border border-line">
      <table className="w-full text-left text-xs">
        <thead className="sticky top-0 bg-panel2"><tr>
          {['事件行', '原编号', '因子标识', '核查结果', '候选试验及来源'].map(label=><th className="p-2 whitespace-nowrap" key={label}>{label}</th>)}
        </tr></thead>
        <tbody>{rows.map(row=><tr key={row.line} className="border-t border-line/60 align-top">
          <td className="p-2 tabular-nums">{row.line}</td>
          <td className="p-2 tabular-nums">{row.trial_id}</td>
          <td className="p-2 break-all">{row.factor_id || '未记录'}</td>
          <td className="p-2 whitespace-nowrap">{reviewLabels[row.reason]}{row.candidate_count>1 && `（${row.candidate_count}）`}</td>
          <td className="p-2">{row.candidates.length ? row.candidates.map(c=><div key={c.line} className="whitespace-nowrap">
            {c.trial_id} · 第 {c.line} 行{c.occupied && ' · 已有关联观测'}{c.missing.includes('campaign_id') && ' · 批次信息不全'}
          </div>) : '未找到相符的在先试验'}</td>
        </tr>)}</tbody>
      </table>
    </div>
  </details>
}

function RunHistory() {
  const [ledger, setLedger] = useState<TrialSummary | null>(null)
  const reconciliation = ledger?.reconciliation
  const [rows, setRows] = useState<HistoryRow[] | null>(null)
  const [loadError, setLoadError] = useState(false)
  const linkedRun = new URLSearchParams(location.search).get('runId')
  const [openId, setOpenId] = useState<string | null>(linkedRun)
  const [kindF, setKindF] = useState<KindFilter>('all')
  const [statusF, setStatusF] = useState<StatusFilter>('all')
  const [sortK, setSortK] = useState<SortKey>('time')
  const [onlyFav, setOnlyFav] = useState(false)
  const [query,setQuery] = useState(linkedRun || '')
  const hasFilters = !!query.trim() || kindF!=='all' || statusF!=='all' || onlyFav || sortK!=='time'
  const resetFilters = () => {setQuery('');setKindF('all');setStatusF('all');setOnlyFav(false);setSortK('time')}
  const [favRuns, setFavRuns] = useState<string[]>([])

  const load = () => {
    setLedger(null)
    api.trialSummary().then(setLedger).catch(() => setLedger({nTrials:null,error:'读取失败，请刷新重试'}))
    api.history().then((d) => { setRows(d.rows); setLoadError(false) }).catch(() => setLoadError(true))
  }
  useEffect(() => afterCommit(() => {
    load()
    api.favorites().then((d) => setFavRuns(d.favorites.runs ?? [])).catch(() => {})
  }), [])

  const toggleFav = async (runId: string) => {
    const d = await api.favoriteToggle('run', runId)
    if (d.ok) setFavRuns(d.favorites.runs ?? [])
  }

  const view = useMemo(() => {
    let out = (rows ?? []).filter(r=>matchesListSearch([r.runId,r.factor?.name,r.factor?.id,r.factor?.expression],query))
    if (kindF !== 'all') out = out.filter((r) => r.kind === kindF)
    if (statusF !== 'all') out = out.filter((r) => r.status === statusF)
    if (onlyFav) out = out.filter((r) => favRuns.includes(r.runId))
    if (sortK !== 'time') {
      const val = (r: HistoryRow): number | null => {
        // Legacy rows may retain descriptive Sharpe/drawdown fields. They
        // cannot participate in a formal-return ranking without provenance.
        if ((sortK === 'sharpe' || sortK === 'max_dd')
          && r.metrics?.return_metrics_source !== 'portfolio_execution') return null
        const v = r.metrics?.[sortK]
        return typeof v === 'number' && Number.isFinite(v) ? v : null
      }
      // max_dd 为负值, "最浅"= 最大(接近0); pbo 越低越好 → 升序
      const asc = sortK === 'pbo'
      out = [...out].sort((a, b) => {
        const va = val(a), vb = val(b)
        if (va == null && vb == null) return 0
        if (va == null) return 1        // 无指标行沉底
        if (vb == null) return -1
        return asc ? va - vb : vb - va
      })
    }
    return out
  }, [rows, kindF, statusF, sortK, onlyFav, favRuns, query])

  const counts = useMemo(() => {
    const all = rows ?? []
    return {
      total: all.length,
      confirm: all.filter((r) => r.kind === 'confirm').length,
      fav: all.filter((r) => favRuns.includes(r.runId)).length,
      success: all.filter((r) => r.status === 'success').length,
      pending: all.filter((r) => r.status === 'needs_revision' || r.status === 'queued' || r.status === 'running').length,
    }
  }, [rows, favRuns])

  return (
    <div className="space-y-4">
      {loadError && <div className="load-error" role="alert">暂时无法读取历史结果。已有记录不会因此被删除。<button type="button" onClick={load}>重新读取</button></div>}
      <Panel>
        <PanelHead
          title="运行记录"
          sub={rows === null ? (loadError ? '历史统计暂不可用' : '正在读取历史台账') : `共 ${counts.total} 条 · 严格确认 ${counts.confirm} 条 · 点击行展开完整回测结果`}
          right={
            <button type="button" onClick={load}
              className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand">
              <RefreshCw size={12} /> 刷新
            </button>
          }
        />
        {rows === null ? (!loadError && <LoadingBlock label="正在读取历史统计" />) : <div className="history-statistics grid gap-3 border-b border-line/60 px-4 py-3">
          <MetricCard label="全部运行" value={rows === null ? (loadError ? '—' : '…') : counts.total} sub="已进入历史台账" mono />
          <MetricCard label="严格确认" value={rows === null ? (loadError ? '—' : '…') : counts.confirm} sub="按确认协议留痕；不等于高证据等级" mono />
          <MetricCard label="任务成功完成" value={rows === null ? (loadError ? '—' : '…') : counts.success} sub="含 AI 生成；不等于回测或正式确认通过" mono />
          <MetricCard label="待补证据" value={rows === null ? (loadError ? '—' : '…') : counts.pending} sub="待修订或仍在运行" mono />
          <MetricCard label="收藏" value={rows === null ? (loadError ? '—' : '…') : counts.fav} sub="用于快速复盘" mono />
        </div>}
        <div className="border-b border-line/60 px-4 py-3 text-xs text-muted">
          {reconciliation ? <details>
            <summary className="cursor-pointer text-text">全局试验台账 · 有效计数 {ledger?.nTrials} · {reconciliation.duplicate_ids} 个历史重复编号 · {reconciliation.unbound_observations} 条观测待核查</summary>
            <p className="mt-2">计数文件 {reconciliation.stored_count} · 试验事件 {reconciliation.attempt_count} · 下一个编号 {reconciliation.next_trial_id} · {reconciliation.checkpoint_current ? '计数已同步' : '计数文件待同步'}</p>
            <p className="mt-1">全局计数用于试验预算。分域 DSR 单独计算，无法关联的 ICIR 观测已排除。刷新仅核对记录。</p>
            {reconciliation.review && <LedgerReview rows={reconciliation.review.rows} total={reconciliation.unbound_observations} />}
          </details> : <span>全局试验台账 · {ledger ? ledger.error || '当前服务未返回对账信息' : '正在核对…'}</span>}
        </div>
        <div className="list-search-bar"><label>搜索历史记录<input type="search" value={query} onChange={e=>setQuery(e.target.value)} placeholder="名称、表达式或运行编号" /></label><button type="button" disabled={!hasFilters} onClick={resetFilters}>重置筛选</button></div>
        {/* 筛选栏 */}
        <div className="history-filters flex flex-wrap items-center gap-2 border-t border-line/60 px-4 py-2.5 text-xs">
          <div className="filter-group" role="group" aria-label="运行类型"><span className="text-muted">类型</span>
          {([['all', '全部'], ['prescreen', '预筛/回测'], ['confirm', '严格确认'], ['ai_generate', 'AI 生成']] as const).map(([k, l]) => (
            <button key={k} type="button" aria-pressed={kindF === k} onClick={() => setKindF(k as KindFilter)}
              className={`rounded-full border px-2.5 py-0.5 transition-colors ${
                kindF === k ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
              {l}
            </button>
          ))}
          </div><div className="filter-group" role="group" aria-label="运行状态"><span className="text-muted">状态</span>
          {([['all', '全部'], ['success', '执行完成'], ['rejected', '拒绝'], ['needs_revision', '待修订'], ['duplicate', '重复'], ['failed', '失败']] as const).map(([k, l]) => (
            <button key={k} type="button" aria-pressed={statusF === k} onClick={() => setStatusF(k as StatusFilter)}
              className={`rounded-full border px-2.5 py-0.5 transition-colors ${
                statusF === k ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
              {l}
            </button>
          ))}
          </div><button type="button" aria-pressed={onlyFav} disabled={rows === null} onClick={() => setOnlyFav((v) => !v)}
            className={`ml-2 inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 transition-colors ${
              onlyFav ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line text-muted hover:text-ink'}`}>
            <Star size={11} className={favRuns.length ? 'fill-current' : ''} /> 仅看收藏{rows !== null && `（${counts.fav}）`}
          </button>
          <label className="ml-auto inline-flex items-center gap-1.5 text-muted">
            排序
            <select value={sortK} onChange={(e) => setSortK(e.target.value as SortKey)}
              className="rounded border border-line bg-bg px-2 py-1 text-xs" aria-label="按指标排序">
              {(Object.keys(SORT_LABELS) as SortKey[]).map((k) => (
                <option key={k} value={k}>{SORT_LABELS[k]}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="list-result-summary"><p role="status">{rows===null ? '记录尚未读取' : `匹配 ${view.length} / ${rows.length} 条记录`}</p><span>执行完成不等于研究确认通过</span></div>
        {rows === null && !loadError && <LoadingBlock label="正在读取运行记录" />}
        {rows !== null && view.length === 0 && (
          <Empty text={rows.length === 0 ? '暂无历史结果 — 完成第一次回测后在这里沉淀' : '当前筛选条件下无记录'} />
        )}
        {rows !== null && view.length > 0 && (
          <div className="history-table-region overflow-x-auto [container-type:inline-size]" role="region" tabIndex={0} aria-label="历史研究记录表，可横向滚动">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-line text-left text-xs text-muted">
                  <th className="w-8 px-4 py-2.5"><span className="sr-only">展开详情</span></th>
                  <th className="px-3 py-2.5 font-medium">名称</th>
                  <th className="px-3 py-2.5 font-medium">类型</th>
                  <th className="px-3 py-2.5 font-medium">开始时间</th>
                  <th className="px-3 py-2.5 font-medium">研究协议</th>
                  <th className="px-3 py-2.5 font-medium">RankIC</th>
                  <th className="px-3 py-2.5 font-medium">ICIR</th>
                  <th className="px-3 py-2.5 font-medium">DSR</th>
                  <th className="px-3 py-2.5 font-medium">状态</th>
                  <th className="px-3 py-2.5 font-medium">收藏</th>
                  <th className="px-5 py-2.5 text-right font-medium">报告</th>
                </tr>
              </thead>
              <tbody>
                {view.map((r) => (
                  <HistoryRowItem key={r.runId} r={r}
                    fav={favRuns.includes(r.runId)}
                    onFav={() => toggleFav(r.runId)}
                    open={openId === r.runId}
                    onToggle={() => setOpenId(openId === r.runId ? null : r.runId)}
                    onOpenReport={() => setOpenId(r.runId)}>
                    {openId === r.runId && (
                      <tr>
                        <td colSpan={11} className="border-b border-brand-dim/40 bg-panel/80 px-4 py-4">
                          <div className="sticky left-0 w-[calc(100cqw-2rem)]">
                            <HistoryRowDetail key={r.runId} runId={r.runId} jump={id=>{resetFilters();setOpenId(id)}} />
                          </div>
                        </td>
                      </tr>
                    )}
                  </HistoryRowItem>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  )
}

function HistoryRowItem({ r, open, fav, onFav, onToggle, onOpenReport, children }: {
  r: HistoryRow; open: boolean; fav: boolean; onFav: () => void
  onToggle: () => void; onOpenReport: () => void
  children?: React.ReactNode
}) {
  return (
    <>
      <tr className={`cursor-pointer border-b border-line/50 transition-colors hover:bg-panel2/50 ${open ? 'bg-panel2' : ''}`}
        onClick={onToggle}>
        <td className="px-4 py-2.5 text-muted">
          <button className="history-expand" type="button" aria-expanded={open} aria-label={`${open ? '收起' : '展开'} ${r.factor.name || r.factor.id || r.runId} 的详情`} onClick={e=>{e.stopPropagation();onToggle()}}>{open ? <ChevronDown size={14} aria-hidden /> : <ChevronRight size={14} aria-hidden />}</button>
        </td>
        <td className="px-3 py-2.5">
          <div className="max-w-[220px] truncate font-medium" title={r.factor.expression}>
            {r.factor.name || r.factor.id || '(未命名)'}
          </div>
          <div className="max-w-[220px] truncate font-mono text-[10px] text-muted">{r.factor.expression}</div>
          <div className="mt-1"><EvidenceGradeBadge grade={r.factor.evidence_grade} compact /></div>
        </td>
        <td className="px-3 py-2.5 text-xs">
          {r.paper_data_check?.status === 'paper_inspired' ? '探索回测'
            : r.kind === 'confirm' ? '严格确认' : r.kind === 'ai_generate' ? 'AI 生成' : '预筛/回测'}
          {r.demo && <span className="ml-1.5 rounded border border-line px-1 text-[10px] text-muted">演示</span>}
        </td>
        <td className="px-3 py-2.5 font-mono text-xs text-muted">{r.startedAt ?? '—'}</td>
        <td className="px-3 py-2.5 font-mono text-xs text-brand">
          {r.protocol_name ? `${r.protocol_name} · ${r.protocol_version ?? ''}` : '—'}
          {r.prescreen_selection && <div className="mt-1 text-[10px] text-muted"
            title={`|RankIC| ≥ ${r.prescreen_selection.thresholds.min_abs_rankic}; ICIR ≥ ${r.prescreen_selection.thresholds.min_icir}; 覆盖率 ≥ ${r.prescreen_selection.thresholds.min_coverage}; 换手 ≤ ${r.prescreen_selection.thresholds.max_turnover}。${r.prescreen_selection.rationale}`}>
            {r.prescreen_selection.preset === 'default' ? '默认初筛' : r.prescreen_selection.preset === 'explore' ? '探索初筛' : '自定义初筛'} · {r.prescreen_selection.policy_hash.slice(0, 8)}
          </div>}
        </td>
        <td className="px-3 py-2.5 font-mono text-xs">{r.metrics?.rankic != null ? r.metrics.rankic.toFixed(4) : '—'}</td>
        <td className="px-3 py-2.5 font-mono text-xs">{r.metrics?.icir != null ? r.metrics.icir.toFixed(3) : '—'}</td>
        <td className="px-3 py-2.5 font-mono text-xs">{r.metrics?.dsr != null ? r.metrics.dsr.toFixed(2) : '—'}</td>
        <td className="px-3 py-2.5">{r.paper_data_check?.status === 'paper_inspired' && r.evaluated && r.status === 'rejected'
          ? <span className="text-xs text-warn">已完成 · 未达标</span>
          : <StatusBadge status={r.status} kind={r.kind} />}</td>
        <td className="px-3 py-2.5">
          <button type="button" onClick={(e) => { e.stopPropagation(); onFav() }}
            className={`rounded border px-1.5 py-0.5 transition-colors ${
              fav ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line text-muted hover:border-warn/40 hover:text-warn'}`}
            aria-label={fav ? '取消收藏' : '收藏'} title={fav ? '取消收藏' : '收藏此运行'}>
            <Star size={12} className={fav ? 'fill-current' : ''} />
          </button>
        </td>
        <td className="px-5 py-2.5 text-right">
          <button type="button" onClick={(e) => { e.stopPropagation(); onOpenReport() }}
            className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand">
            <FileSearch size={12} /> {r.status === 'failed' || r.status === 'timeout' ? '查看错误' : r.status === 'running' || r.status === 'queued' ? '查看进度' : '查看报告'}
          </button>
        </td>
      </tr>
      {children}
    </>
  )
}

type KnowledgeRun = {
  index: string
  time: string
  kind: string
  status: string
  rankic: string
  icir: string
  coverage: string
  turnover: string
}

type KnowledgeCardData = {
  title: string
  meta: Record<string, string>
  runs: KnowledgeRun[]
  successes: string[]
  failures: string[]
  generated: string
}

function stripInlineMarkup(value: string): string {
  return value.replace(/`/g, '').replace(/\*\*/g, '').trim()
}

function parseKnowledgeCard(content: string): KnowledgeCardData {
  const lines = content.split(/\r?\n/)
  const title = stripInlineMarkup((lines.find((line) => line.startsWith('# ')) || '# 因子知识卡片').slice(2))
  const meta: Record<string, string> = {}
  for (const line of lines) {
    const match = line.match(/^- \*\*(.+?)\*\*:\s*(.*)$/)
    if (match) meta[match[1]] = stripInlineMarkup(match[2])
  }

  const historyStart = lines.findIndex((line) => line.trim() === '## 运行历史')
  const reasonStart = lines.findIndex((line) => line.trim() === '## 成败原因')
  const historyLines = lines.slice(historyStart >= 0 ? historyStart : 0, reasonStart >= 0 ? reasonStart : lines.length)
  const runs: KnowledgeRun[] = []
  for (const line of historyLines) {
    if (!line.startsWith('|') || line.includes('---') || line.includes('| # |')) continue
    const cells = line.split('|').slice(1, -1).map((cell) => stripInlineMarkup(cell))
    if (cells.length >= 8) runs.push({
      index: cells[0], time: cells[1], kind: cells[2], status: cells[3], rankic: cells[4],
      icir: cells[5], coverage: cells[6], turnover: cells[7],
    })
  }

  const successStart = lines.findIndex((line) => line.includes('### ✅ 成功经验'))
  const failureStart = lines.findIndex((line) => line.includes('### ❌ 失败教训'))
  const end = lines.findIndex((line, index) => index > (failureStart >= 0 ? failureStart : 0) && line.trim() === '---')
  const readBullets = (from: number, to: number) => from < 0 ? [] : lines.slice(from + 1, to >= 0 ? to : lines.length)
    .filter((line) => line.trim().startsWith('- '))
    .map((line) => stripInlineMarkup(line.trim().slice(2)))
    .filter(Boolean)
  const successes = readBullets(successStart, failureStart)
  const failures = readBullets(failureStart, end)
  const footer = lines.find((line) => line.startsWith('*知识卡片自动生成于')) || ''
  return { title, meta, runs, successes, failures, generated: stripInlineMarkup(footer.replace(/^\*|\*$/g, '')) }
}

function knowledgeStatus(status: string): { label: string; tone: 'ok' | 'warn' | 'bad' | 'muted' } {
  if (status === 'success') return { label: '通过基础验证', tone: 'ok' }
  if (status === 'rejected') return { label: '预筛拒绝', tone: 'bad' }
  if (status === 'needs_revision') return { label: '待补证据', tone: 'warn' }
  if (status === 'failed') return { label: '执行失败', tone: 'bad' }
  if (status === 'running') return { label: '运行中', tone: 'warn' }
  if (status === 'queued') return { label: '排队中', tone: 'muted' }
  return { label: status || '未知状态', tone: 'muted' }
}

function KnowledgeStatusChip({ status }: { status: string }) {
  const s = knowledgeStatus(status)
  const tone = s.tone === 'ok' ? 'border-ok/40 bg-ok/8 text-ok'
    : s.tone === 'warn' ? 'border-warn/40 bg-warn/8 text-warn'
      : s.tone === 'bad' ? 'border-bad/40 bg-bad/8 text-bad'
        : 'border-line bg-panel2 text-muted'
  return <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${tone}`}>
    <span className={`h-1.5 w-1.5 rounded-full ${s.tone === 'ok' ? 'bg-ok' : s.tone === 'warn' ? 'bg-warn' : s.tone === 'bad' ? 'bg-bad' : 'bg-muted'}`} />
    {s.label}
  </span>
}

function KnowledgeInfo({ icon: Icon, label, value }: { icon: typeof Code2; label: string; value: string }) {
  return <div className="min-w-0 rounded-lg border border-line/70 bg-panel2/35 px-3 py-2">
    <div className="flex items-center gap-1.5 text-[10px] text-muted"><Icon size={12} />{label}</div>
    <div className="mt-1 truncate text-xs text-ink" title={value}>{value || '—'}</div>
  </div>
}

function KnowledgeCardView({ name, content }: { name?: string; content: string }) {
  const data = parseKnowledgeCard(content)
  const total = data.runs.length || Number(data.meta['累计运行']?.match(/^\d+/)?.[0] || 0)
  const successItems = data.successes.filter((item) => !item.includes('暂无成功记录'))
  const failureItems = data.failures.filter((item) => !item.includes('暂无失败记录'))
  const successes = successItems.length
  const failures = failureItems.length
  const latest = data.runs[0]
  const expression = data.meta['表达式'] || '—'

  return <div className="space-y-4 rounded-xl border border-line bg-bg/25 p-4">
    <div className="flex flex-wrap items-start justify-between gap-3 rounded-lg border border-brand-dim/40 bg-brand/5 px-4 py-3">
      <div className="flex min-w-0 items-start gap-2.5">
        <div className="mt-0.5 rounded-lg border border-brand-dim/50 bg-brand/10 p-2 text-brand"><Sparkles size={16} /></div>
        <div className="min-w-0">
          <div className="text-[10px] font-medium uppercase tracking-[0.16em] text-brand">Deterministic knowledge card</div>
          <h3 className="mt-1 text-sm font-semibold text-ink">{name || data.title.replace(/^知识卡片:\s*/, '')}</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-muted">按 AST 指纹聚合全部历史运行，自动保留通过记录、指标与失败原因。</p>
        </div>
      </div>
      {latest && <KnowledgeStatusChip status={latest.status} />}
    </div>

    <div className="rounded-lg border border-line bg-panel/75 p-4">
      <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-ink"><Code2 size={14} className="text-brand" />研究对象</div>
      <div className="break-all rounded-md border border-line bg-bg px-3 py-2.5 font-mono text-xs leading-relaxed text-ink">{expression}</div>
      <div className="mt-3 grid gap-2 grid-cols-4">
        <KnowledgeInfo icon={GitBranch} label="因子家族" value={data.meta['家族'] || '—'} />
        <KnowledgeInfo icon={ShieldCheck} label="AST 指纹" value={data.meta['AST 指纹'] || '—'} />
        <KnowledgeInfo icon={AlertTriangle} label="构建假设" value={data.meta['构建假设'] || '—'} />
        <KnowledgeInfo icon={CheckCircle2} label="构建机制" value={data.meta['构建机制'] || '—'} />
      </div>
    </div>

    <div className="grid gap-3 grid-cols-4">
      <MetricCard label="累计运行" value={total || '—'} sub="按 AST 指纹聚合" mono />
      <MetricCard label="通过记录" value={successes} sub="成功经验" mono />
      <MetricCard label="拒绝/失败" value={failures} sub="失败教训" mono />
      <MetricCard label="最新状态" value={latest ? knowledgeStatus(latest.status).label : '—'} sub={latest?.time || '暂无运行'} />
    </div>

    <section className="overflow-hidden rounded-lg border border-line bg-panel/70">
      <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-ink"><GitBranch size={14} className="text-brand" />运行历史</div>
        <span className="text-[10px] text-muted">按完成时间倒序 · 共 {data.runs.length} 次</span>
      </div>
      {data.runs.length === 0 ? <div className="px-4 py-6 text-center text-xs text-muted">暂无结构化运行记录</div> : <>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead><tr className="border-b border-line text-left text-[10px] text-muted">
              <th className="px-4 py-2.5">#</th><th className="px-3 py-2.5">时间</th><th className="px-3 py-2.5">类型</th><th className="px-3 py-2.5">状态</th>
              <th className="px-3 py-2.5">RankIC</th><th className="px-3 py-2.5">ICIR</th><th className="px-3 py-2.5">覆盖</th><th className="px-3 py-2.5">换手</th>
            </tr></thead>
            <tbody>{data.runs.map((run) => <tr key={`${run.index}-${run.time}`} className="border-b border-line/50 last:border-0">
              <td className="px-4 py-2.5 font-mono text-muted">{run.index}</td><td className="px-3 py-2.5 font-mono text-[11px] text-muted">{run.time}</td>
              <td className="px-3 py-2.5 text-muted">{run.kind}</td><td className="px-3 py-2.5"><KnowledgeStatusChip status={run.status} /></td>
              <td className="px-3 py-2.5 font-mono">{run.rankic}</td><td className="px-3 py-2.5 font-mono">{run.icir}</td>
              <td className="px-3 py-2.5 font-mono">{run.coverage}</td><td className="px-3 py-2.5 font-mono">{run.turnover}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </>}
    </section>

    <div className="grid gap-3 grid-cols-2">
      <section className="rounded-lg border border-ok/30 bg-ok/5 p-4">
        <div className="flex items-center gap-2 text-xs font-semibold text-ok"><CheckCircle2 size={14} />成功经验</div>
        {successItems.length ? <ul className="mt-3 space-y-2 text-xs leading-relaxed text-ink/85">{successItems.map((item, i) => <li key={`${item}-${i}`} className="flex gap-2"><span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-ok" /><span>{item}</span></li>)}</ul> : <p className="mt-3 text-xs text-muted">暂无成功记录</p>}
      </section>
      <section className="rounded-lg border border-bad/30 bg-bad/5 p-4">
        <div className="flex items-center gap-2 text-xs font-semibold text-bad"><XCircle size={14} />失败教训</div>
        {failureItems.length ? <ul className="mt-3 space-y-2 text-xs leading-relaxed text-ink/85">{failureItems.map((item, i) => <li key={`${item}-${i}`} className="flex gap-2"><span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-bad" /><span className="break-words">{item}</span></li>)}</ul> : <p className="mt-3 text-xs text-muted">暂无失败记录</p>}
      </section>
    </div>

    <details className="rounded-lg border border-line bg-panel2/30 px-3 py-2">
      <summary className="cursor-pointer list-none text-[11px] font-medium text-muted hover:text-ink">查看确定性原文与生成信息</summary>
      <pre className="mt-3 max-h-64 overflow-auto whitespace-pre-wrap border-t border-line pt-3 font-mono text-[10px] leading-relaxed text-muted">{content}</pre>
      <div className="mt-2 text-[10px] text-muted">{data.generated || '知识卡片由历史运行聚合生成，非 LLM 摘要。'}</div>
    </details>
  </div>
}

function HistoryRowDetail({ runId,jump }: { runId:string;jump:(id:string)=>void }) {
  const { openTask } = useWorkspace()
  const [snap, setSnap] = useState<ReportSnapshot | null>(null)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(true)
  const [detailTab, setDetailTab] = useState<'brief' | 'card'>('brief')
  const [card, setCard] = useState<{ content?: string; name?: string } | null>(null)
  const cardReqKey = useRef<string | null>(null)  // 知识卡片请求防重入(StrictMode 双调用保护)

  // runId 切换的重置放在渲染期(adjusting-state-during-render), effect 只发异步请求
  const [prevRunId, setPrevRunId] = useState(runId)
  if (prevRunId !== runId) {
    setPrevRunId(runId)
    setLoading(true)
    setDetailTab('brief')
    setCard(null)
    // 注: 不在渲染期清 cardReqKey(ref 不可在渲染期访问); 防重入 key 含 runId, 新 runId 天然放行
  }
  // 知识卡片加载态: 渲染派生, 不再用 state(消 set-state-in-effect)
  const cardBusy = detailTab === 'card' && !card
  const paper = useMemo(() => paperSeries(snap), [snap])

  useEffect(() => {
    api.report(runId).then(setSnap).catch((e) => setErr(String(e.message ?? e)))
      .finally(() => setLoading(false))
  }, [runId])

  useEffect(() => {
    if (detailTab === 'card' && !card) {
      if (cardReqKey.current === runId) return  // 同一 runId 只发一次(切 tab 往返不重发)
      cardReqKey.current = runId
      api.runKnowledgeCard(runId).then((d) => {
        if (d.content) setCard(d)
        else setCard({ content: `（知识卡片不可用：${d.error || '无内容'}）` })
      }).catch((e) => setCard({ content: `加载失败: ${String(e.message ?? e)}` }))
    }
  }, [detailTab, card, runId])

  if (loading) return <p className="py-4 text-center text-sm text-muted">读取报告快照…</p>
  if (err) return <p className="py-4 text-center text-xs text-bad">{err}</p>
  if (!snap) return null

  const metrics = snap.metrics ?? {}
  const sample = snap.data?.signal_window
  const quality = snap.data?.signal_quality
  const impact = snap.portfolio_execution?.execution?.impact_history
  const costs = snap.portfolio_execution?.cost_detail
  const hasExecutionReturns = metrics.return_metrics_source === 'portfolio_execution' && metrics.portfolio_execution_status === 'COMPUTED'
  const series = paper ? paper.series : snap.series
  const limitations = [...new Set([...(snap.paper_data_check?.limitations ?? []),
    ...(paper ? [snap.portfolio_execution?.claim_boundary, paper.warning,
      paper.indexName ? '组合计入公司行动现金流，同期价格指数不含分红再投资，二者口径存在差异。' : undefined] : [])
  ].filter((s):s is string => !!s))]
  const below = paper && snap.evaluated && snap.status === "rejected"

  return (
    <div className="space-y-4 rounded-lg border border-brand-dim/40 bg-panel/70 p-4">
      <div className="flex flex-wrap justify-end gap-4">
        {snap.kind === 'prescreen' && snap.status === 'success' && snap.paper_data_check?.status !== 'paper_inspired' &&
          <a className="text-sm text-brand" href={`?page=history&runId=${encodeURIComponent(runId)}#validation`}>核对确认材料与样本区间 →</a>}
        <button
          type="button"
          onClick={() => openTask(runId)}
          className="inline-flex items-center gap-1 rounded border border-brand/50 bg-brand/10 px-2.5 py-1 text-xs text-brand transition-colors hover:bg-brand/20"
        >
          任务详情（七段式解释 · 结论边界）→
        </button>
      </div>
      {snap.kind==="revise" && snap.iteration_path && <WorkspacePath path={snap.iteration_path} current={snap.runId} jump={jump}/>}
      {snap.kind==="prescreen" && <ResearchTrail snap={snap} jump={jump}/>}
      {snap.failure_trace && <FailureTraceCard trace={snap.failure_trace} />}
      {snap.branch_feedback && <BranchFeedbackCard receipt={snap.branch_feedback} factor={snap.factor} />}
      {/* 页签: 测试简报 | 知识卡片 */}
      <div className="flex gap-1.5 text-xs">
        <button type="button" onClick={() => setDetailTab('brief')}
          className={`rounded px-3 py-1.5 font-medium transition-colors ${
            detailTab === 'brief' ? 'bg-brand/15 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'}`}>
          测试简报
        </button>
        <button type="button" onClick={() => setDetailTab('card')}
          className={`inline-flex items-center gap-1 rounded px-3 py-1.5 font-medium transition-colors ${
            detailTab === 'card' ? 'bg-brand/15 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'}`}>
          📇 知识卡片
        </button>
        {cardBusy && <span className="ml-1 self-center text-muted">加载中…</span>}
      </div>

      {detailTab === 'card' ? (
        card?.content
          ? <KnowledgeCardView name={card.name} content={card.content} />
          : <div className="rounded border border-line bg-bg/40 px-4 py-8 text-center text-sm text-muted">（知识卡片未生成）</div>
      ) : (
      <div className="space-y-4">
      {/* 结论 + 快照元信息 */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {below ? <strong className="text-warn">探索回测已完成 · 未达预筛阈值</strong>
          : <StatusBadge status={snap.status} long kind={snap.kind} />}
        <span className="font-mono text-muted">{snap.runId}</span>
        <span className="text-muted">耗时 {snap.elapsed_s ?? '—'}s · 退出码 {snap.exitCode ?? '—'}</span>
        <span className="rounded border border-line px-1.5 py-0.5 text-[10px] text-muted">
          {snap.executionMode}
        </span>
      </div>
      {snap.reason && (
        <p className={`rounded border px-3 py-2 text-sm ${
          snap.status === 'success' ? 'border-ok/30 bg-ok/5 text-ok'
          : snap.status === 'needs_revision' ? 'border-warn/30 bg-warn/5 text-warn'
          : snap.status === 'rejected' ? 'border-bad/30 bg-bad/5 text-bad'
          : 'border-line text-muted'
        }`}>
          {below ? snap.reason.replace(/^预筛拒绝[:：]\s*/, '') : snap.reason}
        </p>
      )}

      {paper?.net && <section aria-label="扣费后模拟组合" className="rounded border border-line p-4">
        <h3 className="mb-3 text-sm font-semibold">扣费后模拟组合 · {paper.net.n_days} 个交易日</h3>
        <div className="grid grid-cols-2 gap-4 text-center sm:grid-cols-4">
          <Stat k="累计收益" v={simulationPercent(paper.net.total_return)} />
          <Stat k="年化收益" v={simulationPercent(paper.net.cagr)} />
          <Stat k="最大回撤" v={simulationPercent(paper.net.max_drawdown)} />
          {paper.indexName && <Stat k={paper.indexName} v={simulationPercent(paper.indexReturn)} />}
        </div>
      </section>}
      {paper && <section aria-label="探索回测曲线" className="rounded border border-line">
        <BacktestChart paper indexName={paper.indexName} series={series} />
      </section>}
      {limitations.length ? (
        <section aria-label="不足之处" className="rounded border border-warn/30 bg-warn/5 px-4 py-3 text-xs leading-6">
          <h3 className="font-semibold">不足之处</h3>
          <ul className="list-disc pl-4">
            {limitations.map(item => <li key={item}>{item}</li>)}
          </ul>
        </section>
      ) : null}

      {sample ? <section aria-label="信号样本核对" className="rounded border border-line bg-panel2/30 px-4 py-3 text-xs leading-6">
        <h3 className="font-semibold">信号样本核对</h3>
        <p>行情始于 {sample.input_start}，预热 {sample.warmup_days} 个交易日。自 {sample.evaluation_start} 起评价 {sample.evaluation_days} 日。
          {quality && (quality.first_fill ? <>首次模拟成交于 {quality.first_fill}。</> : '没有模拟成交。')}</p>
        <p>区间共 {sample.union_stocks} 只股票，每日入池 {sample.members_min === sample.members_max ? sample.members_min : `${sample.members_min}–${sample.members_max}`} 只。
          {quality && <>每日 RankIC 有效 {quality.daily_ic_days} 日。
            {quality.ic_consistent == null ? '统计证据不足，暂无法核对。' : quality.ic_consistent
              ? '预筛与统计的均值、有效日数一致。' : <span className="text-warn">预筛与统计读数不一致，请复核。</span>}</>}</p>
        <p className="text-muted">归因表的 RankIC 只统计有效调仓日。信号版本 {sample.version}</p>
      </section> : snap.kind === 'prescreen' && snap.evaluated && snap.fingerprints?.protocol_version === 'v2.4' &&
        <p className="rounded border border-warn/30 px-3 py-2 text-xs text-warn">旧版预筛原始记录。截面排名、预热和每日 RankIC 样本可能受旧口径影响，请按新版复算后再比较。</p>}
      {metrics.score_basis === 'selection-score-v1' && (
        <section aria-label="选股方向核对" className="rounded border border-line bg-panel2/30 px-4 py-3 text-xs leading-6">
          <h3 className="font-semibold">选股方向核对</h3>
          <p>{metrics.selection_sign === -1 ? '公式低值优先，选股分数为公式值 × (−1)。'
            : metrics.direction_declared ? '公式高值优先，选股分数为公式原值。'
            : '未声明方向，按默认高值优先展示。统计检验仍需明确方向。'}</p>
          <p>公式原值 RankIC {fmt(metrics.raw_rankic, 5)}，ICIR {fmt(metrics.raw_icir, 4)}。
            按选股方向计算的 RankIC {fmt(metrics.rankic, 5)}，ICIR {fmt(metrics.icir, 4)}。</p>
          <p className="text-muted">下方预筛指标、分组和换手均按选股分数计算。</p>
        </section>
      )}
      {/* 指标条 */}
      <div className="grid gap-y-3 rounded border border-line bg-panel2/40 px-4 py-3 text-center grid-cols-7">
        <Stat k="RankIC" v={fmt(metrics.rankic, 4)} />
        <Stat k="ICIR" v={fmt(metrics.icir, 3)} />
        {paper ? <>
          <Stat k="信号覆盖率" v={simulationPercent(metrics.coverage)} />
          <Stat k="有效 IC 日数" v={String(metrics.rankic_days ?? '—')} />
        </> : <>
          <Stat k="DSR" v={fmt(metrics.dsr)} />
          <Stat k="PBO" v={metrics.pbo == null ? '无参数族' : fmt(metrics.pbo)} />
        </>}
        <Stat k="账本 Sharpe" v={hasExecutionReturns ? fmt(metrics.sharpe, 2) : '—'} />
        <Stat k="账本最大回撤" v={hasExecutionReturns ? fmt(metrics.max_dd, 3, true) : '—'} />
        <Stat k={paper ? '信号年化换手' : '年化换手'} v={metrics.annual_turnover != null ? fmt(metrics.annual_turnover, paper ? 2 : 0) + 'x' : '—'} />
      </div>
      {snap.paper_data_check?.status !== 'paper_inspired' &&
        <HistoryForwardValidationPanel key={runId} runId={runId} />}
      {snap.kind === 'prescreen' && <StyleAttributionPanel result={snap.style_attribution} />}
      <PortfolioEvaluationPanel runId={runId} />
      {metrics.portfolio_execution_status && (
        <div className="rounded border border-line bg-panel2/30">
          <div className="border-b border-line px-4 py-2.5 text-xs font-semibold">
            组合执行证据 · 同池同窗同成交时点
          </div>
          {metrics.portfolio_execution_status === 'COMPUTED' ? (
            <div className="grid gap-y-3 px-4 py-3 text-center grid-cols-6">
              <Stat k="毛收益" v={fmt(metrics.portfolio_gross_return, 3, true)} />
              <Stat k="净收益" v={fmt(metrics.portfolio_net_return, 3, true)} />
              <Stat k="换手" v={fmt(metrics.portfolio_turnover, 2)} />
              <Stat k="未成交" v={fmt(metrics.portfolio_unfilled_weight, 3, true)} />
              <Stat k="现金" v={fmt(metrics.portfolio_cash_weight, 3, true)} />
              <Stat k="容量" v={metrics.portfolio_capacity_estimate == null ? '—' : `¥${(metrics.portfolio_capacity_estimate / 1e6).toFixed(1)}m`} />
              <Stat k="佣金" v={fmt(metrics.portfolio_commission, 4, true)} />
              <Stat k="印花税" v={fmt(metrics.portfolio_stamp_tax, 4, true)} />
              <Stat k="价差+滑点" v={fmt(metrics.portfolio_spread_cost == null || metrics.portfolio_slippage_cost == null
                ? null : metrics.portfolio_spread_cost + metrics.portfolio_slippage_cost, 4, true)} />
              <Stat k="冲击" v={fmt(metrics.portfolio_impact_cost, 4, true)} />
              <Stat k="买/卖受阻" v={`${metrics.portfolio_blocked_buy_count ?? 0} / ${metrics.portfolio_blocked_sell_count ?? 0}`} />
              <Stat k="退市核销" v={metrics.portfolio_delisting_writeoff_count
                ? `${metrics.portfolio_delisting_writeoff_count} · ${fmt(metrics.portfolio_delisting_writeoff, 3, true)}` : '0'} />
              {impact ? <div className="col-span-full border-t border-line pt-3 text-left text-xs leading-6">
                <p>冲击成本按截至信号日收盘的最近 {impact.window} 个交易日数据估算，波动率使用复权收盘价的日收益率。成交与估值使用原始价格。</p>
                {costs && <p>交易总成本 {costs.total_cny.toLocaleString('zh-CN')} 元，其中冲击成本 {costs.impact_cny.toLocaleString('zh-CN')} 元。</p>}
                <p>成交额或日收益率有效观测不足 {impact.minimum_obs} 个时按 {impact.cap_bps} 个基点计冲击。
                  共 {impact.short_history_fill_count} 笔成交适用，计入冲击成本 {impact.short_history_impact_cny.toLocaleString('zh-CN')} 元。</p>
                {impact.short_history_fill_count > 0 && <details>
                  <summary className="cursor-pointer text-warn">查看因历史不足按上限计费的成交</summary>
                  <div className="max-h-56 overflow-auto"><table className="w-full text-right tabular-nums">
                    <thead><tr>{['信号日','成交日','证券代码','成交额观测数','收益率观测数','冲击成本（元）'].map(h => <th key={h}>{h}</th>)}</tr></thead>
                    <tbody>{impact.short_history_fills.map(f => <tr key={f.exec_date + f.order_id}>
                      <td>{f.signal_date}</td><td>{f.exec_date}</td><td>{f.instrument}</td>
                      <td>{f.amount_obs}</td><td>{f.return_obs}</td><td>{(f.impact_cents / 100).toFixed(2)}</td>
                    </tr>)}</tbody>
                  </table></div>
                </details>}
              </div> : <p className="col-span-full text-left text-xs text-warn">旧记录缺少冲击成本观测明细。请复算后核对波动率预热与除权除息影响。</p>}
            </div>
          ) : (
            <p className="px-4 py-3 text-xs text-warn">
              组合证据不足：{metrics.portfolio_execution_reason || '执行必需字段或公司行动证据不完整'}；未使用理想化净值替代。
            </p>
          )}
        </div>
      )}
      {/* 区分度小节: 分组单调性 / 严格单调 / Top-Bottom价差 */}
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 rounded border border-line bg-panel2/20 px-4 py-2 text-[11px] text-muted">
        <span>区分度</span>
        <span className="font-mono">
          单调性 <b className={monoColor(metrics.monotonicity)}>{fmt(metrics.monotonicity, 2)}</b>
        </span>
        <span className="font-mono">
          严格单调 <b>{metrics.strict_monotonic ? '✅' : '—'}</b>
        </span>
        <span className="font-mono">
          {paper && metrics.layer_spread_order === 'Q1-Q5' && metrics.top_bottom_spread != null
            ? <>高分减低分（Q5 − Q1） <b>{(-metrics.top_bottom_spread * 100).toFixed(4)}%</b></>
            : <>{metrics.layer_spread_order === 'Q1-Q5' ? '低分减高分（Q1 − Q5）' : 'Top-Bottom价差'} <b>{fmt(metrics.top_bottom_spread, 4)}</b></>}
        </span>
        {/* 读数升级 #4/#5: 单调性置换检验 p 值 + 信号半衰期 */}
        <span className="font-mono" title="Spearman 组均值排序置换；≤7组完整枚举，其余蒙特卡洛。依赖组间可交换性，不等于因子整体有效">
          单调性p值 <b className={metrics.monotonicity_pvalue != null && metrics.monotonicity_pvalue < 0.05 ? 'text-ok' : ''}>{metrics.monotonicity_pvalue != null ? fmt(metrics.monotonicity_pvalue, 3) : '—'}</b>
        </span>
        <span className="font-mono" title="截面自相关 ρ(k)=ρ0·exp(-k/τ) 拟合; 短于换手周期=未兑现先翻仓">
          信号半衰期 <b>{metrics.signal_halflife_days != null ? fmt(metrics.signal_halflife_days, 1) + '日' : '—'}</b>
        </span>
        {metrics.layer_days && metrics.group_means?.length === 5 ?
          <section aria-label="五组平均远期收益" className="w-full rounded border border-line px-3 py-2 text-xs">
            <h3 className="font-semibold">五组平均远期收益{snap.chart?.hold ? ' · ' + snap.chart.hold + ' 个交易日' : ''}</h3>
            <p className="my-1 text-muted">按选股得分由低到高，先分组再观察收益。共 {metrics.layer_days} 个有效日，未扣交易费用。</p>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
              {metrics.group_means.map((x,i) => <div key={i} className="font-mono">Q{i+1} <b>{(x*100).toFixed(4)}%</b></div>)}
            </div>
          </section> : groupMeansLabel(metrics.group_means)}
      </div>
      {/* 治理读数小节: DSR 口径 / 试验预算 / 封存压力 (读数升级 #2/#7/#8) */}
      {(metrics.trial_budget_ratio != null || metrics.frozen_out_of_set_share != null) && (
        <div className="mt-1 flex flex-wrap items-center gap-x-5 gap-y-1 rounded border border-line bg-panel2/20 px-4 py-2 text-[11px] text-muted">
          <span>治理</span>
          <span className="font-mono" title="campaign 消耗试验数 / 30(检验力下限); <1 = DSR 证据不足">
            试验预算比 <b className={metrics.trial_budget_ratio != null && metrics.trial_budget_ratio < 1 ? 'text-warn' : 'text-ok'}>{metrics.trial_budget_ratio != null ? fmt(metrics.trial_budget_ratio, 2) : '—'}</b>
          </span>
          <span className="font-mono" title="冻结集外候选占当前候选集比例; 高 = 封存纪律压力大">
            冻结集外占比 <b>{metrics.frozen_out_of_set_share != null ? fmt(metrics.frozen_out_of_set_share, 2) : '—'}</b>
          </span>
        </div>
      )}
      {!paper && snap.kind !== 'confirm' && (
        <p className="text-[11px] text-muted">
          DSR/PBO 需要完整同口径候选收益矩阵；IC 诊断不替代净策略 DSR。具体统计输入与缺口请查看任务详情中的交易账本。
        </p>
      )}

      {/* 回测图 */}
      {!paper && (series || snap.chart_error || snap.chart?.error) && (
        <div className="rounded border border-line">
          <div className="border-b border-line px-4 py-2.5 text-xs font-semibold">回测图</div>
          <BacktestChart series={series} summary={snap.chart} error={snap.chart_error} />
        </div>
      )}

      {/* 测试摘要 + 优化意见 (确定性规划, 可点击触发新一轮回测) */}
      <AdviceBlock runId={snap.runId} />

      {/* stdout */}
      <details open={!paper}>
        <summary className="cursor-pointer text-xs text-muted">运行日志</summary>
        <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded border border-line bg-bg p-2.5 font-mono text-[10px] leading-relaxed text-muted">
          {snap.stdout || '（无 stdout）'}
        </pre>
      </details>

      {/* 复跑入口(编辑→运行在回测进程页完成; 此处快速同参复跑) */}
      {snap.kind !== 'ai_generate' && (
        <p className="flex items-center gap-1.5 text-[11px] text-muted">
          <Check size={11} className="text-ok" />
          要修改代码重跑? 到「回测进程」页选择该策略编辑后点「编译运行」。
        </p>
      )}
      </div>
      )}
    </div>
  )
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-[11px] text-muted">{k}</div>
      <div className="mt-0.5 font-mono text-sm font-semibold text-ink">{v}</div>
    </div>
  )
}

function simulationPercent(value?:number|null) {
  return typeof value === 'number' && Number.isFinite(value) ? (value*100).toFixed(2)+'%' : '—'
}

function fmt(v: number | null | undefined, d = 2, pct = false) {
  if (v == null || Number.isNaN(v)) return '—'
  return pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(d)
}

// 区分度-单调性着色: |单调性| 越高越接近 ±1 → 越绿; 接近0 → 中性
function monoColor(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return ''
  const a = Math.abs(v)
  if (a >= 0.6) return 'text-ok'
  if (a >= 0.3) return 'text-brand'
  return 'text-muted'
}

// 各组未来收益均值展示 (区分度的诊断信息)
function groupMeansLabel(gm: number[] | null | undefined): ReactNode {
  if (!gm || gm.length < 2) return ''
  return (
    <span className="font-mono">
      分组收益 [{gm.map((x) => fmt(x, 4)).join(', ')}]
    </span>
  )
}

// ---------------------------------------------------------------------------
// 测试摘要 + 可点击优化意见 — 点击某条意见 → 以带参数的新因子立即发起新一轮回测
// (确定性规划; 通过 launch() 跨页触发, 结束后自动切到「回测进程」实时查看)
// ---------------------------------------------------------------------------
interface AdviceItem {
  id: string; text: string; hint: string
  kind: string
  factor: { name?: string; expression?: string; family?: string
            hypothesis?: string; mechanism?: string
            data_source?: string; universe?: string
            start_date?: string; end_date?: string }
}
interface AdviceResp {
  runId: string; summary: string; status: string
  title?: string
  config?: [string, string][]
  metrics_rows?: [string, string][]
  reason?: string
  principle?: string
  advices: AdviceItem[]
}

function AdviceBlock({ runId }: { runId: string }) {
  const { setPendingChatPrompt, goto } = useWorkspace()
  const [adv, setAdv] = useState<AdviceResp | null>(null)
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [learnMsg, setLearnMsg] = useState('')

  useEffect(() => {
    let alive = true
    api.runAdvice(runId).then((d) => { if (alive) setAdv(d) }).catch(() => { if (alive) setErr('优化意见生成失败') })
    return () => { alive = false }
  }, [runId])

  if (err) return <p className="text-xs text-bad">{err}</p>
  if (!adv) return <p className="text-xs text-muted">生成测试摘要与优化意见…</p>

  const learn = async () => {
    if (busy) return
    setBusy('learn')
    try {
      const r = await api.logLearning(runId)
      setLearnMsg(r.ok ? `已沉淀为知识库笔记 ${r.file}（RAG 可检索）` : (r.error ?? '沉淀失败'))
    } catch (e) {
      setLearnMsg(String((e as Error)?.message ?? e))
    } finally {
      setBusy('')
    }
  }

  // 将本次证据和所选问题交给 AI，先形成可审阅的验证计划。
  const run = (a: AdviceItem) => {
    if (busy) return
    const f = a.factor
    const expr = f.expression || ''
    const name = f.name || '候选因子'
    const family = f.family || ''
    const principle = f.hypothesis || f.mechanism || ''
    const prompt = [
      `请针对历史运行 ${runId} 的因子「${name}」${family ? `(${family})` : ''}分析以下具体问题，提出可执行的验证计划。`,
      `表达式: \`${expr}\``,
      principle ? `构建假设: ${principle}` : '',
      `本次运行状态: ${adv.status}；结果说明: ${adv.reason || '未记录'}`,
      `运行配置: ${(adv.config || []).map(([k, v]) => `${k}=${v}`).join('；') || '缺失'}`,
      `已记录指标: ${(adv.metrics_rows || []).map(([k, v]) => `${k}=${v}`).join('；') || '缺失'}`,
      `需要核查的问题: ${a.text}；依据: ${a.hint}`,
      `请区分记录事实、可能原因与待补证据；给出同口径对照、明确参数和验收指标。不得编造数据或推断缺失口径；不自动调用回测或使用正式留出集，先给出计划。`,
    ].filter(Boolean).join('\n')
    setPendingChatPrompt(prompt)
    goto('chat')
  }

  return (
    <div className="space-y-2">
      <div className="rounded border border-line bg-panel2/40 px-3 py-2.5">
        <span className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-muted">
          <Sparkles size={11} /> 测试摘要
        </span>
        {/* 标题(状态行) */}
        {adv.title && (
          <div className={`mb-2 text-sm font-semibold ${
            adv.status === 'success' ? 'text-ok' : adv.status === 'rejected' ? 'text-bad' : 'text-warn'}`}>
            {adv.title}
          </div>
        )}
        {/* 0. 因子构建原理 */}
        {adv.principle && (
          <div className="mb-2 rounded border border-line/60 bg-bg/50 px-2.5 py-1.5">
            <div className="mb-0.5 text-[10px] font-semibold text-muted">0 · 因子构建原理</div>
            <div className="break-words text-[11px] leading-relaxed text-ink/85">{adv.principle}</div>
          </div>
        )}
        <div className="grid gap-3 grid-cols-2">
          {/* 1. 运行配置 */}
          {adv.config && adv.config.length > 0 && (
            <div>
              <div className="mb-1 text-[10px] font-semibold text-muted">1 · 运行配置</div>
              <table className="w-full text-[11px]">
                <tbody>
                  {adv.config.map(([k, v]) => (
                    <tr key={k} className="border-b border-line/40 last:border-0">
                      <td className="w-16 py-1 pr-2 align-top text-muted">{k}</td>
                      <td className="break-all py-1 font-mono text-ink/90">{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {/* 2. 测试指标表格 */}
          {adv.metrics_rows && adv.metrics_rows.length > 0 && (
            <div>
              <div className="mb-1 text-[10px] font-semibold text-muted">2 · 测试指标</div>
              <table className="w-full text-[11px]">
                <tbody>
                  {adv.metrics_rows.map(([k, v]) => (
                    <tr key={k} className="border-b border-line/40 last:border-0">
                      <td className="w-16 py-1 pr-2 text-muted">{k}</td>
                      <td className={`py-1 text-right font-mono ${v === '—' ? 'text-muted' : 'text-ink'}`}>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        {/* 3. 结果说明 */}
        {adv.reason && (
          <div className="mt-2 rounded border border-line/60 bg-bg/50 px-2.5 py-1.5">
            <div className="mb-0.5 text-[10px] font-semibold text-muted">3 · 结果说明</div>
            <div className="break-words text-[11px] leading-relaxed text-ink/85">{adv.reason}</div>
          </div>
        )}
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <button type="button" disabled={!!busy} onClick={learn}
            className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-1 text-[11px] text-muted transition-colors hover:border-brand-dim hover:text-brand disabled:opacity-50"
            title="把本次测试的经验(含失败原因与优化方向)写入知识库, 供后续 AI 因子挖掘检索, 避免重复踩坑">
            {busy === 'learn' ? '沉淀中…' : '沉淀到知识库（RAG）'}
          </button>
          {learnMsg && <span className="text-[11px] text-brand">{learnMsg}</span>}
        </div>
      </div>
      {adv.advices.length > 0 && (
        <div>
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wide text-muted">4 · 针对本次结果的核查建议（点击交给 AI 制定计划）</div>
          <ol className="space-y-1.5">
            {adv.advices.map((a, i) => (
              <li key={a.id}>
                <button type="button" disabled={!!busy} onClick={() => run(a)}
                  className="group w-full rounded border border-brand-dim/50 bg-brand/5 px-2.5 py-1.5 text-left text-xs text-brand transition-colors hover:bg-brand/15 disabled:opacity-50"
                  title={a.hint}>
                  <span className="block">
                    <span className="mr-1.5 inline-flex h-4 w-4 items-center justify-center rounded-full bg-brand/15 font-mono text-[10px]">{i + 1}</span>
                    {busy === a.id ? '发起中…' : a.text}
                  </span>
                  <span className="mt-0.5 block pl-6 text-[10px] text-muted">{a.hint} · 点击后在 AI 对话中制定验证计划</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  )
}
