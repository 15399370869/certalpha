import { afterCommit } from '../lib/afterCommit'
import { matchesListSearch } from '../lib/listSearch'
import '../styles/research-lists.css'
// 因子实验室 — 待验证队列(首页送入 + 内置候选) + 三维原理验证报告 + 结论横幅
// 数学: math_check 确定性检查; 金融/经济: 机制归类 + LLM 批判(原理闸门留痕)
// 结论: ✅可进入回测 / ⚠️证据不足 / ❌不适合 — 一键发起回测(跳回测进程页)
import { AlertTriangle, BarChart3, Calendar, CheckCircle2, FlaskConical, GitBranch, Play, RefreshCw, ShieldCheck, XCircle } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { FactorCandidate } from '../lib/api'
import { api } from '../lib/api'
import { useWorkspace } from '../state'
import { LoadingBlock } from '../components/LoadingBlock'
import { CandidateLoading } from '../components/CandidateLoading'
import { AIGenPanel } from '../components/AIGenPanel'
import { Btn, Panel, PanelHead } from '../components/ui'
import { PrincipleExplainCards } from '../components/PrincipleExplainCards'
import { SourceLinks } from '../components/SourceLinks'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'
import { RobustnessMatrixPanel } from '../components/RobustnessMatrixPanel'

type Verdict = 'ok' | 'weak' | 'bad'

/** 由 principle 报告推导三维结论(诚实缺省: 无报告=待验证) */
function deriveVerdict(p: Record<string, unknown> | undefined): {
  v: Verdict; label: string; math: string; econ: string; issues: string[]
} {
  const issues = (p?.issues as string[]) ?? []
  const mathIssues = (p?.math_issues as string[]) ?? []
  const align = p?.alignment as number | undefined
  const sanity = p?.math_sanity as number | undefined
  const critic = p?.critic_used as boolean | undefined
  if (mathIssues.length > 0 || (critic && (p?.verdict === 'revise'))) {
    return { v: 'bad', label: '不适合回测', math: '未通过', econ: '机制或对齐不合格', issues: [...mathIssues, ...issues] }
  }
  if (critic) {
    const okScore = (align ?? 0) >= 3 && (sanity ?? 0) >= 3
    return {
      v: okScore ? 'ok' : 'weak',
      label: okScore ? '可进入回测' : '证据不足, 建议修改',
      math: sanity != null ? `${sanity}/5` : '—',
      econ: `对齐 ${align ?? '—'}/5 · ${(p?.mechanism as string) || '机制未归类'}`,
      issues,
    }
  }
  return { v: 'weak', label: '待验证', math: '已通过基础检查', econ: 'LLM 批判未执行(离线轨或未生成)', issues }
}

export function LabPage() {
  const { launch, goto, pendingFactor, setPendingFactor } = useWorkspace()
  const [factors, setFactors] = useState<FactorCandidate[] | null>(null)
  const [generatedAt, setGeneratedAt] = useState('')
  const [candidateQuery,setCandidateQuery] = useState('')
  const visibleFactors = useMemo(()=>(factors || []).filter(f=>matchesListSearch([f.name,f.id,f.expression,f.family,f.mechanism],candidateQuery)),[factors,candidateQuery])
  const [busy, setBusy] = useState(true)  // mount 即加载态(effect 内同步 setBusy 的等价迁移, 消 set-state-in-effect)
  const [err, setErr] = useState('')
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')

  const requestRef = useRef<AbortController | null>(null)
  const [regenerating, setRegenerating] = useState(false)
  const load = (regen: boolean) => {
    requestRef.current?.abort()
    const controller = new AbortController()
    requestRef.current = controller
    setRegenerating(regen)
    setBusy(true)
    setErr('')
    const timer = window.setTimeout(() => controller.abort(), 60_000)
    api.factors(regen, controller.signal)
      .then((d) => {
        if (requestRef.current !== controller) return
        setFactors(d.rows); setGeneratedAt(d.generatedAt); setErr('')
      })
      .catch((e) => {
        if (requestRef.current !== controller) return
        setErr(controller.signal.aborted ? '等待超过 60 秒，已停止本次等待。服务端可能仍在处理，请先重新读取结果。' : String(e))
      })
      .finally(() => {
        window.clearTimeout(timer)
        if (requestRef.current === controller) setBusy(false)
      })
  }
  useEffect(() => afterCommit(() => {
    load(false)
    return () => { const current = requestRef.current; requestRef.current = null; current?.abort() }
  }), []) // eslint-disable-line react-hooks/exhaustive-deps

  // 首页送入的待验证因子(取队首)
  const pending = useMemo(() => pendingFactor, [pendingFactor])
  const pendingVerdict = useMemo(
    () => deriveVerdict(pending?.principle as Record<string, unknown> | undefined),
    [pending])
  const labStats = useMemo(() => {
    const list = factors ?? []
    return {
      total: list.length,
      verified: list.filter((f) => ['E2', 'E3', 'E4', 'E5'].includes(f.evidence_grade?.evidence_code)).length,
      pending: list.filter((f) => !f.state || /待|验证/i.test(f.state)).length,
    }
  }, [factors])

  const runFactor = async (f: { id: string; name: string; expression: string; family: string; hypothesis: string; mechanism: string }, kind: 'prescreen' | 'confirm') => {
    await launch(kind, { ...f, start_date: startDate, end_date: endDate })
  }

  return (
    <div className="lab-workspace space-y-5"><div className="page-intro"><h1>因子实验室</h1><p>查看候选、核对证据，再选择下一步验证。</p></div>
      {/* 回测区间选择(作用于下方所有预筛/严格确认按钮) */}
      <Panel className="lab-filter-panel px-5 py-3">
        <div className="lab-filter-controls flex flex-wrap items-center gap-3 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5"><Calendar size={13} /> 回测区间（留空 = 全样本）</span>
          <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)}
            className="rounded border border-line bg-bg px-2.5 py-1.5 text-xs" aria-label="起始日期" />
          <span>~</span>
          <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)}
            className="rounded border border-line bg-bg px-2.5 py-1.5 text-xs" aria-label="结束日期" />
        </div>
      </Panel>

      {factors === null ? (busy ? <LoadingBlock label="正在读取候选统计" compact /> : <p className="text-muted">候选统计暂不可用，请重新读取。</p>) : <dl className="lab-stats">
        <div><dt>候选因子</dt><dd>{labStats.total}<small> 个</small></dd></div>
        <div><dt>有 E2+ 证据的候选</dt><dd>{labStats.verified}<small> 个</small></dd></div>
        <div><dt>待验证</dt><dd>{labStats.pending}<small> 个</small></dd></div>
        <div><dt>当前窗口</dt><dd>{startDate || endDate ? `${startDate || '起始'} → ${endDate || '最新'}` : '全样本'}</dd></div>
      </dl>}
      <details className="lab-methods"><summary>验证流程与证据口径</summary>
      <div className="rounded-xl border border-line bg-panel/70 px-4 py-3">
        <div className="mb-2 flex items-center justify-between gap-3">
          <div className="text-xs font-semibold tracking-wide text-ink">因子验证路径</div>
          <div className="text-xs text-muted">每一步都保留证据，再进入下一步</div>
        </div>
        <div className="grid gap-2 text-xs grid-cols-3">
          {[
            { icon: GitBranch, title: '01 表达式', text: '白名单算子与窗口检查', tone: 'text-brand' },
            { icon: ShieldCheck, title: '02 来源与机制核验', text: '原文定位、人工复核与方法对齐', tone: 'text-ok' },
            { icon: BarChart3, title: '03 回测与严格确认', text: '预筛 → 严格确认 → 风险闸门', tone: 'text-warn' },
          ].map(({ icon: Icon, title, text, tone }, i) => (
            <div key={title} className="flex items-center gap-2 rounded-lg border border-line bg-bg/45 px-3 py-2.5">
              <Icon size={16} className={tone} />
              <div className="min-w-0"><div className="font-medium text-ink">{title}</div><div className="mt-0.5 truncate text-xs text-muted">{text}</div></div>
              {i < 2 && <span className="ml-auto text-muted inline">→</span>}
            </div>
          ))}
        </div>
      </div>

      </details>

      {/* 待验证(首页送入) */}
      {pending && (
        <Panel className="border-brand-dim/50">
          <PanelHead
            title="待验证因子（来自 AI 对话）"
            sub={`来源: ${pending.source === 'chat_manual' ? '手动输入' : 'AI 生成'} · 验证通过即可发起回测`}
            right={<Btn onClick={() => setPendingFactor(null)} title="移除">移除</Btn>}
          />
          <div className="space-y-3 px-5 py-4">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-semibold">{pending.name}</span>
              <span className="rounded border border-line px-2 py-0.5 text-xs text-muted">
                族 <span className="font-mono">{pending.family}</span>
              </span>
              <span className="rounded border border-line px-2 py-0.5 text-xs text-muted">
                机制 <span className="text-ink/80">{pending.mechanism || '—'}</span>
              </span>
              <VerdictBadge v={pendingVerdict.v} label={pendingVerdict.label} />
              <EvidenceGradeBadge grade={pending.evidence_grade} />
            </div>
            <pre className="overflow-x-auto whitespace-pre-wrap break-all rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-brand/90">
              {pending.expression}
            </pre>
            <VerdictReport v={pendingVerdict} />
            <div className="flex flex-wrap gap-2 border-t border-line/60 pt-3">
              <Btn variant="primary" onClick={() =>
                runFactor({ id: pending.name.replace(/\W+/g, '_') + '_' + Date.now().toString(36).slice(-4),
                            name: pending.name, expression: pending.expression,
                            family: pending.family, hypothesis: pending.hypothesis || pending.name,
                            mechanism: pending.mechanism }, 'prescreen')}>
                <Play size={13} /> 发起预筛回测
              </Btn>
              <Btn onClick={() =>
                runFactor({ id: pending.name.replace(/\W+/g, '_') + '_' + Date.now().toString(36).slice(-4),
                            name: pending.name, expression: pending.expression,
                            family: pending.family, hypothesis: pending.hypothesis || pending.name,
                            mechanism: pending.mechanism }, 'confirm')}>
                运行严格确认
              </Btn>
              <Btn onClick={() => goto('chat')}>回对话修改</Btn>
            </div>
          </div>
        </Panel>
      )}

      {/* AI 生成(真实 LLM API, 可选) */}
      <details className="lab-generation"><summary>用 AI 生成新候选</summary><AIGenPanel onGoChat={() => goto('chat')} /></details>

      {/* 正式因子不得只看最好结果；矩阵固定优先展示最差折、失败比例与敏感区域。 */}


      {/* 内置离线候选 */}
      <Panel>
        <PanelHead
          title="内置候选（离线可用）"
          sub={`公式仅用工程白名单算子 · RAG 命中仅作线索，等级由证据门禁判定${generatedAt ? ` · 生成于 ${generatedAt}` : ""}`}
          right={
            <Btn onClick={() => load(true)} disabled={busy}>
              <RefreshCw size={13} className={busy ? 'animate-spin' : ''} /> 重新生成
            </Btn>
          }
        />
        <div className="list-search-bar"><label>搜索候选<input type="search" value={candidateQuery} onChange={e=>setCandidateQuery(e.target.value)} placeholder="名称、公式、家族或机制" /></label><p role="status">{factors===null ? '候选尚未读取' : `显示 ${visibleFactors.length} / ${factors.length} 个候选`}</p>{candidateQuery && <button type="button" onClick={()=>setCandidateQuery('')}>清空搜索</button>}</div>
        {busy && <CandidateLoading regenerating={regenerating} />}
        {err && <div className="load-error mx-5 mt-4" role="alert"><span>{err.startsWith('等待超过') ? '候选读取已超时，请重新读取结果。' : '暂时无法读取候选因子。'}</span><button type="button" onClick={() => load(false)}>重新读取</button><details><summary>技术详情</summary><p className="break-all">{err}</p></details></div>}
        <div className="grid grid-cols-1 gap-4 p-5 xl:grid-cols-2">
          {factors && factors.length > 0 && visibleFactors.length === 0 && <div className="list-no-match"><strong>没有匹配的候选</strong><p>调整名称或公式关键词，也可以清空搜索查看全部候选。</p><button type="button" onClick={()=>setCandidateQuery('')}>显示全部候选</button></div>}
          {factors?.length === 0 && !busy && !err && <p className="col-span-full py-6 text-sm text-muted">候选池为空。可以重新生成候选，或从 AI 对话送入公式。</p>}
          {visibleFactors.map((f) => (
            <article key={f.id} className="factor-candidate rounded-lg bg-panel2/45 p-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold">{f.name}</h3>
                  <div className="mt-0.5 text-xs text-muted">
                    家族 <span className="font-mono">{f.family}</span>
                    ｜ 机制 <span className="text-ink/80">{f.mechanism || '—'}</span>
                  </div>
                </div>
                <span className={`shrink-0 rounded border px-2 py-0.5 text-xs ${
                  f.citationStatus.startsWith('证据不足') ? 'border-warn/40 text-warn' : 'border-line text-muted'
                }`}>
                  {f.state || '待验证'}
                </span>
              </div>
              <div className="mt-2"><EvidenceGradeBadge grade={f.evidence_grade} /></div>
              <pre className="mt-3 overflow-x-auto whitespace-pre-wrap break-all rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-brand/90">
                {f.expression}
              </pre>
              <p className="mt-3 text-xs leading-relaxed text-muted">{f.economic_rationale}</p>
              <div className={`mt-3 flex items-start gap-1.5 text-xs ${f.citationStatus.startsWith('证据不足') ? 'text-warn' : 'text-muted'}`}>
                {f.citationStatus}
              </div>
              <SourceLinks sources={f.kbDocs} compact />
              <details className="mt-2 rounded border border-line bg-bg/60">
                <summary className="cursor-pointer px-3 py-1.5 text-xs text-brand">原理</summary>
                <div className="px-2 pb-2">
                  <PrincipleExplainCards explain={{ math: f.math ?? '', econ: f.econ ?? '', finance: f.finance ?? '' }} compact />
                </div>
              </details>
              <div className="mt-4 flex flex-wrap gap-2 border-t border-line/60 pt-3.5">
                <Btn variant="primary" onClick={() =>
                  runFactor({ id: f.id, name: f.name, expression: f.expression, family: f.family,
                              hypothesis: f.economic_rationale, mechanism: f.mechanism }, 'prescreen')}>
                  <Play size={13} /> 运行预筛/回测
                </Btn>
                <Btn onClick={() =>
                  runFactor({ id: f.id, name: f.name, expression: f.expression, family: f.family,
                              hypothesis: f.economic_rationale, mechanism: f.mechanism }, 'confirm')}>
                  运行严格确认
                </Btn>
              </div>
            </article>
          ))}
        </div>
      </Panel>

      <details className="lab-robustness"><summary>正式因子稳健性矩阵</summary><RobustnessMatrixPanel /></details>
      <p className="flex items-center gap-2 text-xs text-muted">
        <FlaskConical size={13} className="text-brand" aria-hidden />
        验证口径: 数学(确定性检查) + 金融/经济(机制归类与 LLM 批判) + 下游回测闸门(DSR/PBO/holdout)。
        离线生成不调用任何大模型 API。
      </p>
    </div>
  )
}

export function VerdictBadge({ v, label }: { v: Verdict; label: string }) {
  const cls = v === 'ok' ? 'border-ok/40 text-ok'
    : v === 'bad' ? 'border-bad/40 text-bad' : 'border-warn/40 text-warn'
  const Icon = v === 'ok' ? CheckCircle2 : v === 'bad' ? XCircle : AlertTriangle
  return (
    <span className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs ${cls}`}>
      <Icon size={13} /> {label}
    </span>
  )
}

export function VerdictReport({ v }: {
  v: { math: string; econ: string; issues: string[] }
}) {
  return (
    <div className="grid gap-2 text-xs grid-cols-3">
      <div className="rounded border border-line bg-panel2/40 p-3">
        <div className="mb-1 font-medium text-ink">数学原理</div>
        <p className="text-muted">{v.math} — 无量纲化/窗口范围/复杂度/前视检查(运行时强制)</p>
      </div>
      <div className="rounded border border-line bg-panel2/40 p-3">
        <div className="mb-1 font-medium text-ink">金融/经济原理</div>
        <p className="text-muted">{v.econ} — 七类经济机制归类 + 假设-表达式对齐批判</p>
      </div>
      <div className="rounded border border-line bg-panel2/40 p-3">
        <div className="mb-1 font-medium text-ink">批判意见</div>
        {v.issues.length === 0
          ? <p className="text-muted">无否决性意见</p>
          : <ul className="list-disc space-y-0.5 pl-4 text-muted">
              {v.issues.slice(0, 4).map((i, k) => <li key={k}>{i}</li>)}
            </ul>}
      </div>
    </div>
  )
}
