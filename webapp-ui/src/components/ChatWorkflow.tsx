import {ObservationLinks} from './ObservationLinks'
import { Check, ChevronRight, Loader2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { ChatWorkflowState, WorkflowAction } from '../lib/api'
import { secondsDuration } from '../lib/duration'
import { Btn } from './ui'

const stages = [
  ['explore', 'Explore', '探索'], ['plan', 'Plan', '计划'],
  ['implement', 'Implement', '实现'], ['commit', 'Commit', '提交'],
] as const
const statusNames: Record<string, string> = {
  pending: '待执行', running: '执行中', succeeded: '已执行', failed: '失败', uncertain: '待核验',
}
const scopeNames: Record<string, string> = {
  interval: '时间区间', universe: '股票池', costs: '成本', protocol: '实验协议',
  data_version: '数据版本', code_version: '代码版本', data_source: '数据源',
}

export function ChatWorkflow({ state, busy, actionBusy, onAction, onContinue }: {
  state?: ChatWorkflowState; busy: boolean; actionBusy: boolean
  onAction: (action: WorkflowAction) => void; onContinue: () => void
}) {
  const [open, setOpen] = useState(true)
  const [clock, tick] = useState(() => Date.now())
  useEffect(() => {
    if (!busy) return
    const timer = window.setInterval(() => tick(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [busy])
  const stage = state?.stage ?? 'explore'
  const current = stages.findIndex(row => row[0] === stage)
  const blocked = busy || actionBusy
  const plan = state?.plan
  const allDone = !!state?.steps.length && state.steps.every(step => step.status === 'succeeded')
  const failed = state?.steps.some(step => ['failed', 'uncertain'].includes(step.status))
  const labels = {
    explore: '读取资料、核对研究条件；研究操作需先形成计划。',
    plan: plan ? '请审查下方步骤和参数。批准只适用于这一版计划。' : '正在修改计划，旧批准已失效。',
    implement: failed ? '执行遇到问题。请查看错误并修改计划，系统不会自动重跑。' : '按批准步骤执行；已执行的步骤不会因重新生成而重复运行。',
    commit: state?.receipt ? '本次研究成果已提交，证书状态保持原有判定。' : '执行已完成。审查结果后提交研究成果。',
  }
  return <section aria-label="研究工作流" className="border-b border-line pb-4 text-sm">
    <ol aria-label="四阶段进度" className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
      {stages.map(([key, english, chinese], index) => <li key={key}
        aria-current={stage === key ? 'step' : undefined}
        className={`flex min-w-0 items-center gap-1.5 ${stage === key ? 'font-semibold text-brand' : 'text-muted'}`}>
        {index < current || (key === 'commit' && state?.receipt)
          ? <Check size={14} aria-hidden className="shrink-0" /> : <span className="w-3.5 text-center text-xs">{index + 1}</span>}
        <span>{english} <span className="font-normal">{chinese}</span></span>
      </li>)}
    </ol>
    <p className="mt-2 text-xs leading-6 text-muted" role="status">{labels[stage]}</p>
    {plan && <>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
        className="flex min-h-10 w-full items-center gap-2 rounded text-left hover:text-brand focus-visible:outline-2 focus-visible:outline-brand">
        <ChevronRight size={16} aria-hidden className={`shrink-0 ${open ? 'rotate-90' : ''}`} />
        <span className="min-w-0 break-words">计划 v{state?.version} · {plan.goal}</span>
      </button>
      {open && <div className="max-h-80 space-y-3 overflow-y-auto pb-2 pr-2 text-xs leading-6">
        <p className="whitespace-pre-wrap break-words"><strong>研究假设：</strong>{plan.hypothesis}</p>
        <ObservationLinks refs={plan.observationRefs??[]}/>
        <dl className="grid grid-cols-1 gap-x-5 sm:grid-cols-2">{Object.entries(plan.scope).map(([key, value]) =>
          <div key={key} className="min-w-0"><dt className="inline text-muted">{scopeNames[key] || key}：</dt><dd className="inline break-words">{value}</dd></div>)}</dl>
        <ol className="divide-y divide-line">{plan.steps.map((step, i) => {
          const receipt = state?.steps[i]
          const elapsed = receipt?.started_at ? Math.max(0, (receipt.finished_at ? Date.parse(receipt.finished_at) : clock) - Date.parse(receipt.started_at)) : 0
          return <li key={i} className="py-2">
            <p className="flex flex-wrap items-center gap-2 font-medium"><span>{i + 1}. {step.title}</span>
              {receipt && <span className={['failed', 'uncertain'].includes(receipt.status) ? 'text-bad' : 'text-muted'}>
                {statusNames[receipt.status] || receipt.status}{receipt.started_at ? ` · ${secondsDuration(elapsed)}` : ''}
              </span>}</p>
            {typeof step.command.name === 'string' && <p className="break-words">名称：{step.command.name}</p>}
            {typeof step.command.expression === 'string' && <p className="break-all">公式：<code>{step.command.expression}</code></p>}
            {typeof step.command.timeout_s === 'number' && <p>执行预算：最多 {step.command.timeout_s} 秒 · 本步骤一次</p>}
            <details><summary className="cursor-pointer py-1 text-muted">查看冻结的完整参数</summary>
              <pre className="mt-1 whitespace-pre-wrap break-all font-mono text-xs text-muted">{JSON.stringify(step.command, null, 2)}</pre>
            </details>
            {receipt?.error && <p role="alert" className="break-words text-bad">{receipt.error}</p>}
            {receipt?.result && <details><summary className="cursor-pointer py-1 text-brand">查看实际执行结果</summary>
              <p className="whitespace-pre-wrap break-words">{receipt.result}</p></details>}
          </li>
        })}</ol>
        <p className="whitespace-pre-wrap"><strong>验证标准：</strong>{plan.validation}</p>
        <p className="whitespace-pre-wrap"><strong>交付内容：</strong>{plan.deliverables}</p>
        {state?.approval && <p className="text-muted">用户批准：{new Date(state.approval.at).toLocaleString('zh-CN')} · v{state.approval.version}</p>}
        {state?.receipt && <div className="space-y-1 border-t border-line pt-2">
          <p className="font-medium">提交回执 {state.receipt.id}</p><p>{state.receipt.note}</p>
          {[...state.receipt.published, ...state.receipt.artifacts].map((artifact, i) => <p key={i} className="break-all font-mono">{artifact.path}</p>)}
        </div>}
      </div>}
    </>}
    <div className="mt-2 flex flex-wrap items-center gap-2">
      {stage === 'plan' && plan && <Btn variant="primary" disabled={blocked} onClick={() => onAction('approve')}>批准并执行 v{state?.version}</Btn>}
      {stage === 'implement' && !failed && !allDone && <Btn disabled={blocked} onClick={onContinue}>继续已批准步骤</Btn>}
      {stage === 'implement' && allDone && <Btn variant="primary" disabled={blocked} onClick={() => onAction('finish')}>验收并进入提交</Btn>}
      {stage === 'commit' && !state?.receipt && <Btn variant="primary" disabled={blocked} onClick={() => onAction('commit')}>提交研究成果</Btn>}
      {plan && !state?.receipt && <Btn disabled={blocked} onClick={() => onAction('revise')}>修改计划</Btn>}
      {state?.receipt && <Btn disabled={blocked} onClick={() => onAction('new_task')}>开始下一任务</Btn>}
      {actionBusy && <span className="flex items-center gap-1 text-xs text-muted" role="status"><Loader2 size={13} aria-hidden className="animate-spin" />正在更新流程…</span>}
    </div>
  </section>
}
