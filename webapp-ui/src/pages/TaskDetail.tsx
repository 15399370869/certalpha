import { afterCommit } from '../lib/afterCommit'
import { WorkspacePath } from '../components/IterationTree'
import { BranchFeedbackCard } from '../components/BranchFeedbackCard'
import {ObservationLinks} from '../components/ObservationLinks'
import { RunDiagnostics } from '../components/RunDiagnostics'
// 任务详情页(方案 §10): 一个 runId 的七段式解释
// 1 想解决什么金融问题 → 2 机制说明与来源状态 → 3 假设如何转成公式 → 4 已完成哪些检查
// → 5 哪一步通过或拒绝 → 6 当前能得出什么结论 → 7 下一步需要用户授权什么
import { useCallback, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { ArrowLeft, Ban, XCircle } from 'lucide-react'
import {
  api, type FactorLifecycle, type HistoryRow, type ReportSnapshot,
} from '../lib/api'
import { useWorkspace } from '../state'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'
import { TradeJournalPanel } from '../components/TradeJournalPanel'
import { PortfolioEvaluationPanel } from '../components/PortfolioEvaluationPanel'

const KIND_ZH: Record<string, string> = {
  prescreen: '预筛（快速排除明显无效候选）',
  confirm: '严格确认（防试参偶然性）',
  ai_generate: 'AI 生成（探索性候选）',
}
const STATUS_ZH: Record<string, string> = {
  queued: '排队中', running: '运行中', success: '执行成功', rejected: '执行完成·被拒绝',
  needs_revision: '需修订', duplicate: '重复候选', failed: '执行失败',
  cancelled: '已取消', interrupted: '已中断（服务重启）',
  not_evaluated: '未评价', blacklisted: '已跳过（黑名单）', timeout: '运行超时',
}
const EXECUTION_ZH: Record<string, string> = {
  created: '已创建', queued: '排队中', running: '运行中', succeeded: '执行完成',
  static_check_failed: '静态检查未通过', data_error: '数据错误',
  infra_error: '工程错误', timed_out: '运行超时', cancelled: '已取消',
  interrupted: '服务重启中断',
}
const VERDICT_ZH: Record<string, string> = {
  draft: '草稿（证据不完整）', needs_revision: '需修订',
  prescreen_rejected: '预筛拒绝', prescreen_passed: '预筛通过（非正式有效）',
  confirm_rejected: '确认拒绝', confirm_passed: '确认通过',
  not_evaluated: '未判定',
}
const DIRECTION_ZH: Record<string, string> = {
  normal: '方向与假设一致', conflict: '方向与假设冲突（阻止晋级）',
  needs_human: '方向待人工确认（规则不可单判）', unknown: '未检查',
}
type Advice = Awaited<ReturnType<typeof api.runAdvice>>

/** 拒绝/未过 → 拒绝类别(方案 §10: 不只显示 ICIR 不达标) */
function rejectCategory(verdict: string | undefined, status: string, coverage?: number | null): { cat: string; worth: string } {
  if (verdict === 'needs_revision') {
    return { cat: '理论证据 / 假设-公式方向', worth: '值得继续：补齐七段合同或修正方向后可重新登记为新候选版本' }
  }
  if (verdict === 'confirm_rejected') {
    return { cat: '严格确认未过（参数反复试探下的偶然性未排除）', worth: '不值得原样重试：同参数重复提交不会改变结论；换口径属新假设须重新登记' }
  }
  if (verdict === 'prescreen_rejected') {
    if (coverage !== undefined && coverage !== null && coverage < 0.8) {
      return { cat: '数据覆盖不足（该口径下大量股票无读数）', worth: '值得先查数据口径与股票池，而不是调公式' }
    }
    return { cat: '预测稳定性（预筛 IC/ICIR 未达阈值）', worth: '值得有限复查：先核对方向与数据，再决定是否作为新假设登记；不要直接调参回测循环' }
  }
  if (status === 'failed' || status === 'interrupted' || status === 'cancelled') {
    return { cat: '执行异常（非研究拒绝）', worth: '先恢复执行再谈研究结论；此条不计入任何研究判定' }
  }
  return { cat: '尚未得出研究结论', worth: '完成适用检查后再判定' }
}

const Sec = ({ n, title, children, hint }: { n: number; title: string; children: ReactNode; hint?: string }) => (
  <section className="rounded-lg border border-line bg-panel/60 p-4">
    <div className="mb-2 flex items-baseline gap-2">
      <span className="font-mono text-xs text-brand">{n}.</span>
      <h2 className="text-sm font-semibold text-ink">{title}</h2>
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </div>
    <div className="text-sm text-ink/90">{children}</div>
  </section>
)

export function TaskDetailPage() {
  const { taskRunId, goto, openTask } = useWorkspace()
  const [rep, setRep] = useState<ReportSnapshot | null>(null)
  const [row, setRow] = useState<HistoryRow | null>(null)
  const [advice, setAdvice] = useState<Advice | null>(null)
  const [life, setLife] = useState<FactorLifecycle | null>(null)
  const [runStatus, setRunStatus] = useState<string>('')
  const [err, setErr] = useState('')
  const [cancelling, setCancelling] = useState(false)

  const rid = taskRunId

  const load = useCallback(async () => {
    if (!rid) return
    setErr('')
    try {
      const rows = (await api.history()).rows ?? []
      setRow(rows.find((r) => r.runId === rid) ?? null)
    } catch { /* 历史行可能不存在(运行中): 不算错误 */ }
    try {
      const r = await api.report(rid)
      if (r.runId !== rid) throw new Error('报告编号与请求不一致')
      setRep(r)
      setRunStatus(r.status)
    } catch (e) {
      // 报告快照可能未生成(运行中): 回退读运行记录
      try {
        const live = await api.run(rid)
        if (live.runId !== rid) throw new Error('任务编号与请求不一致')
        setRunStatus(live.status)
        setRep({
          runId: live.runId, kind: live.kind, status: live.status,
          execution_state: live.execution_state, state_history: live.state_history, error_class: live.error_class,
          factor: live.factor, metrics: live.result?.metrics ?? {},
          reason: live.result?.reason ?? '', fingerprints: live.result?.fingerprints,
          n_trials: live.result?.n_trials ?? null, elapsed_s: live.result?.elapsed_s ?? null,
          data: live.result?.data, executionMode: live.executionMode,
          stdout: live.stdout, stderr: live.stderr, exitCode: live.exitCode,
          startedAt: live.startedAt, finishedAt: live.finishedAt,
        })
      } catch (e2) {
        setErr(String((e2 as Error).message ?? e2))
      }
      void e
    }
    try { setAdvice(await api.runAdvice(rid)) } catch { setAdvice(null) }
  }, [rid])

  useEffect(() => afterCommit(() => { void load() }), [load])

  // 表达式就绪后再取生命周期(阶段/相似候选 → 重复试探检测)
  const observationRefs=rep?.factor?.observationRefs??rep?.factor?.params?.observationRefs??[]
  const expr = rep?.factor?.expression ?? row?.factor?.expression ?? ''
  useEffect(() => afterCommit(() => {
    if (!expr) { setLife(null); return }
    let alive = true
    api.factorLifecycle(expr).then((d) => { if (alive) setLife(d) })
      .catch(() => { if (alive) setLife(null) })
    return () => { alive = false }
  }), [expr])

  // 运行中任务持续轮询状态
  const active = runStatus === 'queued' || runStatus === 'running'
  useEffect(() => {
    if (!active || !rid) return
    const t = window.setInterval(async () => {
      try {
        const live = await api.run(rid)
        setRunStatus(live.status)
        if (live.status !== 'queued' && live.status !== 'running') {
          await load()
        }
      } catch { /* 单次失败下一轮 */ }
    }, 2000)
    return () => window.clearInterval(t)
  }, [active, rid, load])

  const cancel = async () => {
    if (!rid) return
    setCancelling(true)
    try {
      const r = await api.cancelRun(rid)
      if (r.error) setErr(r.error)
      window.setTimeout(() => void load(), 500)
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally {
      setCancelling(false)
    }
  }

  if (!rid) {
    return (
      <div className="text-sm text-muted">
        未选择任务。<button className="text-brand underline" onClick={() => goto('history')}>去历史结果</button>
      </div>
    )
  }

  const verdict = rep?.research_verdict ?? row?.research_verdict
  const verdictZh = rep?.research_verdict_zh ?? row?.research_verdict_zh
    ?? (verdict ? VERDICT_ZH[verdict] : undefined)
  const note = rep?.research_note ?? row?.research_note ?? ''
  const direction = rep?.direction_check ?? row?.direction_check ?? ''
  const status = rep?.status ?? runStatus ?? row?.status ?? ''
  const execution = rep?.execution_state ?? row?.execution_state
  const errorClass = rep?.error_class ?? row?.error_class ?? ''
  const metrics = rep?.metrics ?? {}
  const rejected = ['rejected', 'needs_revision', 'failed', 'duplicate'].includes(status)
    || ['prescreen_rejected', 'confirm_rejected', 'needs_revision'].includes(verdict ?? '')
  const rc = rejectCategory(verdict, status, metrics.coverage)

  return (
    <div className="mx-auto max-w-4xl space-y-4">
      <ObservationLinks refs={observationRefs}/>
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={() => goto('history')}
                className="inline-flex items-center gap-1 rounded border border-line px-2 py-1 text-xs text-muted hover:text-brand">
          <ArrowLeft size={12} /> 返回历史
        </button>
        <code className="text-xs text-muted">{rid}</code>
        <span className="rounded border border-line px-2 py-0.5 text-xs">
          {(execution ? EXECUTION_ZH[execution] ?? execution
            : STATUS_ZH[status] ?? status) || '读取中…'}
        </span>
        {verdict && (
          <span className="rounded border border-brand/50 px-2 py-0.5 text-xs text-brand" title={note || '研究判定与执行状态分列'}>
            {verdictZh ?? verdict}
          </span>
        )}
        {active && (
          <button type="button" onClick={() => void cancel()} disabled={cancelling}
                  className="ml-auto inline-flex items-center gap-1 rounded border border-warn/50 px-2.5 py-1 text-xs text-warn hover:bg-warn/10">
            <XCircle size={12} /> {cancelling ? '取消中…' : '取消任务'}
          </button>
        )}
      </div>

      {err && (
        <div className="rounded border border-warn/50 bg-warn/10 px-3 py-2 text-xs text-warn">{err}</div>
      )}
      {execution && execution !== 'succeeded' && !['queued', 'running'].includes(execution) && (
        <div className="rounded border border-warn/50 bg-warn/10 px-3 py-2 text-xs text-warn">
          本次未形成研究结论：{EXECUTION_ZH[execution] ?? execution}
          {errorClass ? ` · ${errorClass}` : ''}。该记录不会作为因子拒绝样本。
        </div>
      )}
      {!rep && !err && <div className="text-sm text-muted">加载中…</div>}

      {rep?.iteration_path && <WorkspacePath path={rep.iteration_path} current={rep.runId} jump={openTask} />}
      {rep?.branch_feedback && <BranchFeedbackCard receipt={rep.branch_feedback} factor={rep.factor} />}
      {(rep || err) && <RunDiagnostics runId={rid} report={rep} />}

      {rep && (
        <>
          <Sec n={1} title="想解决什么金融问题">
            <p>{rep.factor?.hypothesis || row?.factor?.expression || '（历史未记录）'}</p>
            {rep.factor?.family && <p className="mt-1 text-xs text-muted">因子族：{rep.factor.family}</p>}
            <p className="mt-1 text-xs text-muted">任务类型：{KIND_ZH[rep.kind] ?? rep.kind}</p>
          </Sec>

          <Sec n={2} title="机制说明与来源状态" hint="等级卡决定可信范围；文件名或检索命中不等于原文支持">
            <div className="mb-2"><EvidenceGradeBadge grade={rep.factor?.evidence_grade} /></div>
            <p>{rep.factor?.mechanism || '（未记录机制）'}</p>
            {rep.factor?.economic_rationale && (
              <p className="mt-1.5 text-muted">{rep.factor.economic_rationale}</p>
            )}
            {rep.factor?.kb_docs && rep.factor.kb_docs.length > 0 ? (
              <div className="mt-2">
                <p className="mb-1.5 text-xs text-warn">以下仅为检索线索；是否完成原文定位、人工复核与方法对齐，以证据等级和确认合同为准。</p>
                <ul className="flex flex-wrap gap-1.5">
                  {rep.factor.kb_docs.map((d) => (
                    <li key={d} className="rounded border border-line px-1.5 py-0.5 text-[11px] text-muted">📄 {d}</li>
                  ))}
                </ul>
              </div>
            ) : (
              <p className="mt-2 text-xs text-warn">无绑定原始文献 — 该候选只能按"自产/推断记录"对待，不能标为理论已核验。</p>
            )}
            {rep.factor?.model && (
              <p className="mt-2 text-[11px] text-muted">生成模型 {rep.factor.model}{rep.factor.prompt_hash ? ` · prompt ${rep.factor.prompt_hash.slice(0, 8)}` : ''}</p>
            )}
          </Sec>

          <Sec n={3} title="假设如何转成公式" hint="公式 + 方向 + 参数 + 股票池 = 候选身份（AST 哈希只是公式指纹）">
            <pre className="overflow-x-auto rounded bg-panel2 p-2 font-mono text-xs text-ink">{expr || '（无表达式）'}</pre>
            <div className="mt-2 flex flex-wrap gap-2 text-xs">
              <span className={`rounded border px-2 py-0.5 ${direction === 'conflict' ? 'border-warn/60 text-warn' : 'border-line text-muted'}`}>
                方向检查：{DIRECTION_ZH[direction] ?? direction ?? '未检查'}
              </span>
              <span className="rounded border border-line px-2 py-0.5 font-mono text-muted"
                    title="公式 AST 指纹；完整身份还需方向/参数/股票池">
                {rep.ast_hash ?? row?.ast_hash
                  ? `ast ${(rep.ast_hash ?? row?.ast_hash ?? "").slice(0, 12)}`
                  : '候选身份指纹：历史未记录（该任务早于身份字段落盘）'}
              </span>
              {rep.factor?.universe && <span className="rounded border border-line px-2 py-0.5 text-muted">池：{rep.factor.universe}</span>}
            </div>
            {note && <p className="mt-2 text-xs text-warn">{note}</p>}
          </Sec>

          <Sec n={4} title="已完成哪些检查" hint="每格说明用途：前视=别用当时不知道的数据；预筛=快速排除；确认=防试参偶然">
            {life && Array.isArray(life.stages) && life.stages.length > 0 ? (
              <ul className="space-y-1.5">
                {life.stages.map((s) => (
                  <li key={s.label} className="flex flex-wrap items-center gap-2 text-xs">
                    <span className={`inline-flex h-4 w-4 items-center justify-center rounded-full text-[10px] ${
                      s.state === 'complete' ? 'bg-brand/20 text-brand'
                        : s.state === 'ready' ? 'bg-panel2 text-muted'
                          : s.state === 'blocked' ? 'bg-warn/20 text-warn' : 'bg-panel2 text-muted'}`}>
                      {s.state === 'complete' ? '✓' : s.state === 'blocked' ? '!' : '·'}
                    </span>
                    <span className="text-ink">{s.label}</span>
                    <span className="text-muted">{s.detail}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-muted">生命周期记录暂不可用（运行中或无历史匹配）。</p>
            )}
            <div className="mt-2 text-xs text-muted">当前研究判定：
              <span className="text-ink">{verdictZh ?? verdict ?? '历史未记录（该任务早于三类状态分离上线，不回填）'}</span>
            </div>
          </Sec>

          <Sec n={5} title="哪一步通过或拒绝">
            <ul className="space-y-1 text-xs">
              <li>· 执行状态：<span className="text-ink">{STATUS_ZH[status] ?? status}</span>
                {rep.exitCode !== null && rep.exitCode !== undefined && <span className="text-muted">（exit {rep.exitCode}）</span>}</li>
              {rep.reason && <li>· 结果原因：{rep.reason}</li>}
              <li>· 关键读数：
                <span className="text-ink">
                  {metrics.rankic != null ? ` |RankIC| ${metrics.rankic.toFixed(4)}` : ''}
                  {metrics.icir != null ? ` · ICIR ${metrics.icir.toFixed(3)}` : ''}
                  {metrics.coverage != null ? ` · 覆盖 ${(metrics.coverage * 100).toFixed(1)}%` : ''}
                  {!metrics.rankic && !metrics.icir && !metrics.coverage ? ' 无' : ''}
                </span>
                {rep.kind === 'prescreen' && (
                  <span className="ml-1 text-muted">（协议阈值：|RankIC|≥0.02 且 ICIR≥0.3 且覆盖≥80%）</span>
                )}
              </li>
              {metrics.dsr != null && <li>· DSR {metrics.dsr.toFixed(3)}{metrics.pbo != null ? ` · PBO ${metrics.pbo.toFixed(3)}` : ''}</li>}
              {rep.data && (
                <li>· 数据：{rep.data.start ?? ''}~{rep.data.end ?? ''} · {rep.data.stocks ?? '?'} 只
                  {rep.data.universe ? ` · ${rep.data.universe}` : ''}{rep.fwd_timing ? ` · ${rep.fwd_timing}` : ''}</li>
              )}
              {rep.fingerprints && (
                <li className="font-mono text-[11px] text-muted">
                  指纹 code:{rep.fingerprints.code?.slice(0, 8) ?? '—'} · data:{rep.fingerprints.data?.slice(0, 8) ?? '—'}
                  {rep.fingerprints.protocol ? ` · protocol:${rep.fingerprints.protocol.slice(0, 8)}` : ''}
                </li>
              )}
            </ul>
          </Sec>

          <PortfolioEvaluationPanel runId={rid} refreshKey={runStatus} />
          <TradeJournalPanel runId={rid} refreshKey={runStatus} />

          <Sec n={6} title="当前能得出什么结论" hint="执行成功 ≠ 研究通过；预筛通过 ≠ 正式有效">
            <p className="text-ink">{verdictZh ?? verdict ?? '历史未记录（不回填、不冒充已核验）'}</p>
            {note && <p className="mt-1 text-xs text-muted">{note}</p>}
            <ul className="mt-2 space-y-1 text-xs text-muted">
              {verdict === 'prescreen_passed' && <li>· 预筛通过只说明"值得进入严格确认"，不构成有效因子结论。</li>}
              {verdict === 'confirm_passed' && <li>· 严格确认通过；外样本 holdout 未开放，不显示外样本结论。</li>}
              {verdict === 'draft' && <li>· 证据不完整：只能保留为探索性候选，不能标"理论已核验"。</li>}
              {(metrics.rankic != null || metrics.icir != null) && rep.kind === 'prescreen' && (
                <li>· 单次预筛读数是点估计，不带置信区间，不外推为稳定收益能力。</li>
              )}
              <li>· 适用范围以本任务的数据池、周期与协议版本为准，换口径需重新登记。</li>
            </ul>
          </Sec>

          <Sec n={7} title="下一步需要用户授权什么">
            {active && <p className="text-xs text-warn">任务进行中：可取消；取消后子进程树会被清理，不消耗后续预算。</p>}
            {!active && verdict === 'prescreen_passed' && (
              <p className="text-xs">预筛已过 → <span className="text-brand">严格确认需另行授权</span>（按任务的确认流程）。授权绑定候选版本：改公式/范围后原授权作废。</p>
            )}
            {!active && verdict === 'prescreen_rejected' && (
              <p className="text-xs">预筛拒绝 → 不自动调参重试。修正方向/数据后属新候选版本，须重新走证据与授权。</p>
            )}
            {!active && verdict === 'needs_revision' && (
              <p className="text-xs">需修订 → 补齐七段合同或修正公式方向后重新提交；修订版不沿用旧判定。</p>
            )}
            {!active && verdict === 'confirm_passed' && (
              <p className="text-xs">确认通过 → 组合评估按现行协议另行授权；正式 holdout 不自动开放。</p>
            )}
            {!active && !verdict && !['rejected', 'failed', 'duplicate', 'needs_revision'].includes(status) && (
              <p className="text-xs">未判定 → 完成理论证据与检查后才能申请预筛。</p>
            )}
            {!active && !verdict && ['rejected', 'failed', 'duplicate', 'needs_revision'].includes(status) && (
              <p className="text-xs">该任务无研究判定字段（历史未记录，不回填）；按执行状态不进入下一步 ——
                如要继续，以新候选版本重新走证据与授权，原结果按原协议保留。</p>
            )}
          </Sec>

          {/* 拒绝解释卡片(方案 §10) */}
          {rejected && (
            <section className="rounded-lg border border-warn/40 bg-warn/5 p-4">
              <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-warn">
                <Ban size={14} /> 拒绝解释
              </div>
              <ul className="space-y-1.5 text-xs text-ink/90">
                <li><span className="text-muted">拒绝类别：</span>{rc.cat}</li>
                <li><span className="text-muted">是否值得继续：</span>{rc.worth}</li>
                {life && Array.isArray(life.similar) && life.similar.length > 0 && (
                  <li>
                    <span className="text-muted">相似候选（重复试探提示）：</span>
                    {life.similar.slice(0, 4).map((s) => `${s.runId}(${Math.round(s.similarity * 100)}%)`).join('、')}
                    {' '}— 相似候选已有记录，重复提交同一逻辑不产生新证据。
                  </li>
                )}
                <li><span className="text-muted">哪些改动算新假设：</span>换方向、换股票池、换预测周期、换协议口径 → 候选版本变化，须重新登记与授权；同版本重试不改变结论。</li>
                {advice && Array.isArray(advice.advices) && advice.advices.length > 0 && (
                  <li>
                    <span className="text-muted">系统建议：</span>
                    {advice.advices.slice(0, 3).map((a) => `${a.text}${a.hint ? `（${a.hint}）` : ''}`).join('；')}
                  </li>
                )}
              </ul>
            </section>
          )}
        </>
      )}

      {/* 快捷跳转 */}
      <div className="flex flex-wrap gap-3 text-xs">
        <button className="text-brand underline" onClick={() => goto('chat')}>回到 AI 对话</button>
        {row && <button className="text-brand underline" onClick={() => openTask(row.runId)}>刷新本页</button>}
      </div>
    </div>
  )
}
