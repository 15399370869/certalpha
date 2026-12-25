import { afterCommit } from '../lib/afterCommit'
import { useCallback, useEffect, useState } from 'react'
import { Brain, ChevronDown, ChevronRight, Loader2, Plus, Trash2, X } from 'lucide-react'
import { api, type ChatMemoryView } from '../lib/api'

type Props = {
  sessionId: string
  onClose: () => void
  onJump: (messageId: string) => void
}

const KIND_LABEL: Record<string, string> = {
  preference: '稳定偏好',
  agreement: '研究约定',
  task_state: '任务状态',
}

const STATUS_LABEL: Record<string, string> = {
  active: '生效中',
  candidate: '候选待确认',
  disabled: '已停用',
  superseded: '已被替代',
  expired: '已过期',
}

/**
 * 记忆与上下文: 查看/修改长期记忆、任务状态、摘要与本轮用量。
 * 所有内容来自服务端; 页面不自行推断"已确认"或"已完成"。
 */
export default function ChatMemoryPanel({ sessionId, onClose, onJump }: Props) {
  const [data, setData] = useState<ChatMemoryView | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showInactive, setShowInactive] = useState(false)
  const [busy, setBusy] = useState('')
  const [expanded, setExpanded] = useState<string>('')
  const [draft, setDraft] = useState({ text: '', kind: 'agreement', scope: 'session' })
  const [editing, setEditing] = useState('')
  const [editText, setEditText] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setData(await api.chatMemory(sessionId, showInactive))
    } catch (e) {
      setError(String((e as Error).message ?? e))
    } finally {
      setLoading(false)
    }
  }, [sessionId, showInactive])

  useEffect(() => afterCommit(() => { void load() }), [load])

  const run = async (key: string, body: { action: string } & Record<string, unknown>) => {
    setBusy(key)
    setError('')
    try {
      const result = await api.chatMemoryAction(body)
      if (!result.ok) throw new Error(result.error || '操作未生效')
      await load()
    } catch (e) {
      setError(String((e as Error).message ?? e))
    } finally {
      setBusy('')
    }
  }

  const addMemory = async () => {
    const text = draft.text.trim()
    if (!text) return
    const scope = draft.scope === 'session' ? `session:${sessionId}` : draft.scope
    await run('add', { action: 'add', text, kind: draft.kind, scope })
    setDraft({ text: '', kind: draft.kind, scope: draft.scope })
  }

  const usage = data?.context_usage ?? {}
  const task = data?.task_state

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/45 px-4 py-8"
      role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <section className="w-full max-w-3xl rounded-xl border border-line bg-panel shadow-xl" role="dialog"
        aria-modal="true" aria-label="记忆与上下文">
        <header className="flex items-center justify-between border-b border-line px-5 py-3">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Brain size={16} className="text-brand" aria-hidden /> 记忆与上下文
          </div>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1.5 text-xs text-muted">
              <input type="checkbox" checked={showInactive} onChange={(e) => setShowInactive(e.target.checked)} />
              显示停用与候选
            </label>
            <button type="button" onClick={onClose} aria-label="关闭" className="rounded p-1 text-muted hover:text-ink">
              <X size={14} />
            </button>
          </div>
        </header>

        <div className="max-h-[75vh] space-y-5 overflow-y-auto px-5 py-4 text-sm">
          {loading && <p className="flex items-center gap-2 text-xs text-muted"><Loader2 size={13} className="animate-spin" /> 正在读取…</p>}
          {error && <p className="rounded border border-bad/40 bg-bad/10 px-3 py-2 text-xs text-bad" role="alert">{error}</p>}

          {/* 本轮使用情况 */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">本轮使用情况</h3>
            <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs text-muted sm:grid-cols-4">
              <span>模式：{usage.mode ?? '—'}</span>
              <span>预算：{usage.budget_tokens ?? '—'} tokens</span>
              <span>原文：{usage.original_tokens ?? '—'}</span>
              <span>实发：{usage.sent_tokens ?? '—'}</span>
              <span>近期原文：{usage.sent_messages ?? '—'} 条</span>
              <span>摘要版本：{usage.summary_version ?? '—'}</span>
              <span>记忆：{usage.memory_ids?.length ?? 0} 条</span>
              <span>取回原文：{usage.recalled_ids?.length ?? 0} 条</span>
            </div>
            {!!usage.error && <p className="mt-1 text-xs text-warn">{usage.error}</p>}
            {!!usage.note && <p className="mt-1 text-xs text-muted">{usage.note}</p>}
          </div>

          {/* 任务状态 */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">当前任务状态</h3>
            {!task ? <p className="text-xs text-muted">本会话暂无任务状态。</p> : (
              <div className="space-y-1 rounded-lg border border-line bg-bg/50 p-3 text-xs">
                <p><span className="text-muted">阶段：</span>{task.stage}　
                  <span className="text-muted">计划版本：</span>{task.plan_version}　
                  <span className="text-muted">已批准：</span>{task.approved ? '是' : '否'}</p>
                {task.goal && <p><span className="text-muted">目标：</span>{task.goal}</p>}
                {task.open_steps.length > 0
                  ? <ul className="list-disc space-y-0.5 pl-5">{task.open_steps.map(s =>
                    <li key={s.index}>{s.command || '(未命名步骤)'} · {s.status}</li>)}</ul>
                  : <p className="text-muted">暂无未完成步骤。</p>}
                <p className="text-muted">{task.note || task.scope_note}</p>
                {(task.sources?.message_ids?.length ?? 0) > 0 && (
                  <p className="text-muted">来源消息：
                    {task.sources!.message_ids!.map(id =>
                      <button key={id} type="button" onClick={() => onJump(id)}
                        className="ml-1 font-mono text-brand hover:underline">{id}</button>)}
                  </p>
                )}
              </div>
            )}
          </div>

          {/* 长期记忆 */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">长期记忆</h3>
            {(data?.memory.length ?? 0) === 0
              ? <p className="text-xs text-muted">还没有长期记忆。只有你明确说“记住/以后按这个来”或在此手动添加时才会保存。</p>
              : <ul className="space-y-2">{data!.memory.map(item => (
                <li key={item.id} className="rounded-lg border border-line bg-bg/50 p-2.5">
                  <div className="flex items-start justify-between gap-3">
                    {editing === item.id ? (
                      <textarea value={editText} rows={2} maxLength={2000} autoFocus
                        onChange={(e) => setEditText(e.target.value)}
                        aria-label="编辑记忆内容"
                        className="min-w-0 flex-1 rounded border border-line bg-panel px-2 py-1 text-xs text-ink outline-none focus:border-brand-dim" />
                    ) : <p className="min-w-0 flex-1 text-xs leading-relaxed">{item.text}</p>}
                    <div className="flex shrink-0 items-center gap-1">
                      {editing === item.id ? (
                        <>
                          <button type="button" disabled={!editText.trim() || !!busy}
                            onClick={async () => {
                              await run(item.id, { action: 'update', id: item.id, text: editText.trim() })
                              setEditing('')
                            }}
                            className="rounded border border-brand-dim px-1.5 py-0.5 text-xs text-brand">保存</button>
                          <button type="button" onClick={() => setEditing('')}
                            className="rounded border border-line px-1.5 py-0.5 text-xs text-muted">取消</button>
                        </>
                      ) : (
                        <button type="button" disabled={!!busy}
                          onClick={() => { setEditing(item.id); setEditText(item.text) }}
                          className="rounded border border-line px-1.5 py-0.5 text-xs text-muted">编辑</button>
                      )}
                      {item.status === 'candidate' && (
                        <button type="button" disabled={!!busy} onClick={() => void run(item.id, { action: 'approve', id: item.id })}
                          className="rounded border border-brand-dim px-1.5 py-0.5 text-xs text-brand">确认</button>
                      )}
                      {item.status === 'active'
                        ? <button type="button" disabled={!!busy} onClick={() => void run(item.id, { action: 'disable', id: item.id })}
                          className="rounded border border-line px-1.5 py-0.5 text-xs text-muted">停用</button>
                        : item.status !== 'superseded' && (
                          <button type="button" disabled={!!busy} onClick={() => void run(item.id, { action: 'enable', id: item.id })}
                            className="rounded border border-line px-1.5 py-0.5 text-xs text-muted">启用</button>)}
                      <button type="button" aria-label="删除记忆" disabled={!!busy}
                        onClick={() => void run(item.id, { action: 'delete', id: item.id })}
                        className="rounded p-1 text-muted hover:text-bad"><Trash2 size={12} /></button>
                    </div>
                  </div>
                  <p className="mt-1 text-[11px] text-muted">
                    {KIND_LABEL[item.kind] ?? item.kind} · {item.scope} · {STATUS_LABEL[item.status] ?? item.status}
                    {item.source?.message_ids?.length
                      ? <> · 来源：{item.source.message_ids.map(id =>
                        <button key={id} type="button" onClick={() => onJump(id)}
                          className="ml-1 font-mono text-brand hover:underline">{id}</button>)}</>
                      : null}
                  </p>
                </li>
              ))}</ul>}

            <div className="mt-2 rounded-lg border border-line bg-bg/50 p-2.5">
              <label className="block text-xs text-muted" htmlFor="memory-draft">手动添加（保存时为“生效中”，可随时停用或删除）</label>
              <textarea id="memory-draft" value={draft.text} maxLength={2000} rows={2}
                onChange={(e) => setDraft({ ...draft, text: e.target.value })}
                placeholder="例如：历史股票池使用对应历史成分股"
                className="mt-1 w-full rounded border border-line bg-panel px-2 py-1.5 text-xs text-ink outline-none focus:border-brand-dim" />
              <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
                <select aria-label="记忆类型" value={draft.kind}
                  onChange={(e) => setDraft({ ...draft, kind: e.target.value })}
                  className="rounded border border-line bg-panel px-2 py-1">
                  <option value="preference">稳定偏好</option>
                  <option value="agreement">研究约定</option>
                  <option value="task_state">任务状态</option>
                </select>
                <select aria-label="记忆范围" value={draft.scope}
                  onChange={(e) => setDraft({ ...draft, scope: e.target.value })}
                  className="rounded border border-line bg-panel px-2 py-1">
                  <option value="session">仅本会话</option>
                  <option value="global">整个工作台</option>
                </select>
                <button type="button" disabled={!draft.text.trim() || !!busy} onClick={() => void addMemory()}
                  className="inline-flex items-center gap-1 rounded bg-brand px-2 py-1 text-white disabled:opacity-40">
                  <Plus size={12} /> 添加
                </button>
              </div>
            </div>
          </div>

          {/* 对话摘要 */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">对话摘要</h3>
            {(data?.summaries.length ?? 0) === 0
              ? <p className="text-xs text-muted">当前对话未压缩；历史原文仍完整保存在本机。</p>
              : <ul className="space-y-2">{[...data!.summaries].reverse().map(row => (
                <li key={row.id} className="rounded-lg border border-line bg-bg/50">
                  <button type="button" onClick={() => setExpanded(expanded === row.id ? '' : row.id)}
                    aria-expanded={expanded === row.id}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-xs">
                    <span>摘要 v{row.version} · {row.created_at.slice(0, 19).replace('T', ' ')} · 覆盖 {row.covered_ids.length} 条原文</span>
                    {expanded === row.id ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  </button>
                  {expanded === row.id && (
                    <div className="space-y-1.5 border-t border-line px-3 py-2 text-xs">
                      {Object.entries(row.sections).map(([head, body]) =>
                        <p key={head}><span className="text-muted">{head}：</span>{body || '无'}</p>)}
                      {row.refs.length > 0 && <p className="text-muted">引用：
                        {row.refs.map(id => <button key={id} type="button" onClick={() => onJump(id)}
                          className="ml-1 font-mono text-brand hover:underline">{id}</button>)}
                      </p>}
                      <p className="text-[11px] text-muted">摘要不是原文；需要细节时请跳转原文核对。</p>
                    </div>
                  )}
                </li>
              ))}</ul>}
          </div>
        </div>
      </section>
    </div>
  )
}
