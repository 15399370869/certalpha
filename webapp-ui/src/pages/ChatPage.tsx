// AI 对话页(主页面) — ZCode/Hermes 式首页: 时间问好 + 附件 + 居中大输入框 + 快捷chips
// 双因子模式: 「AI 生成因子」(对话产出候选→送实验室) / 「我自己写因子」(三字段直送)
// 实时: 轮询会话快照(1.2s); 事件流仅做展示不入历史(与 Hermes stream_events 同纪律)
import { MessageSquare, BookOpenText, Bot, Check, ChevronRight, CircleUser, FileCode2, FlaskConical, FolderPlus, Loader2, Pencil, Send, Settings2, ShieldCheck, Square, Trash2, Wrench, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChatProgressRecord, ChatEvent, ChatGroupRow, ChatMessage, ChatSnapshot, ChatSessionRow, FactorEvidenceGrade, FactorLifecycle } from '../lib/api'
import { api } from '../lib/api'
import { sortSessions, activityLabel, shouldSendOnEnter, ATTACHMENT_ACCEPT } from '../lib/chatExperience'
import { LoadingBlock } from '../components/LoadingBlock'
import { extractExpression, extractExpressions, resolveChatModel } from '../lib/chatExpression'
import { useWorkspace } from '../state'
import { ApiSettingsModal } from '../components/ApiSettingsModal'
import { ChatProgress, secondsDuration } from '../components/ChatProgress'
import { StrategyScope, StrategyEvidence } from '../components/StrategyScope'
import { buildStrategyTask, emptyStrategyDraft } from '../lib/strategyTask'
import { ChatActions, lastQuestion } from '../components/ChatActions'
import { ChatWorkflow } from '../components/ChatWorkflow'
import type { WorkflowAction } from '../lib/api'
import { AssistantAnswer } from '../components/AssistantAnswer'
import { replyContext } from '../lib/answerPresentation'
import type { AnswerSource } from '../lib/answerPresentation'
import { TruncationReport } from '../components/TruncationReport'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'
import { Btn, Panel } from '../components/ui'

const SID_KEY = 'certalpha_chat_sid'
const COLLAPSED_GROUPS_KEY = 'certalpha_chat_collapsed_groups_v1'
const UNGROUPED_KEY = '__ungrouped__'
const MAX_ATTACH = 4
// 附件内容会随本轮消息进入模型上下文。单文件 16k + 总量 48k
// 在扩大可读内容的同时，给常见 32k/64k 上下文模型留出系统提示、历史和回复空间。
const MAX_ATTACH_CHARS = 16_000
const MAX_ATTACH_TOTAL_CHARS = 48_000

type ChatMode = 'ai' | 'manual'
type Attachment = {
  name: string
  text: string
  originalChars: number
  truncated: boolean
}
type Item =
  | { kind: 'msg'; ts: string; m: ChatMessage }
  | { kind: 'ev'; ts: string; e: ChatEvent }
  | { kind: 'progress'; ts: string; p: ChatProgressRecord }
type DeleteTarget =
  | { kind: 'session'; id: string; label: string }
  | { kind: 'group'; name: string; count: number }

export function ChatPage() {
  const { goto, setPendingFactor, pendingChatPrompt, setPendingChatPrompt } = useWorkspace()
  const [showSessions, setShowSessions] = useState(false)
  const [sessionId, setSessionId] = useState(() =>
    localStorage.getItem(SID_KEY) ?? '')
  const [snap, setSnap] = useState<ChatSnapshot | null>(null)
  const [snapshotState, setSnapshotState] = useState<'loading' | 'ready' | 'error'>(sessionId ? 'loading' : 'ready')
  const [snapshotRetry, setSnapshotRetry] = useState(0)
  const [sessionSort, setSessionSort] = useState<'recent' | 'oldest' | 'title'>('recent')
  const [sessions, setSessions] = useState<ChatSessionRow[]>([])
  const [sessionsState, setSessionsState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [groups, setGroups] = useState<ChatGroupRow[]>([])
  const [renamingId, setRenamingId] = useState('')
  const [renameDraft, setRenameDraft] = useState('')
  const [groupEditorOpen, setGroupEditorOpen] = useState(false)
  const [newGroupName, setNewGroupName] = useState('')
  const [renamingGroup, setRenamingGroup] = useState('')
  const [groupRenameDraft, setGroupRenameDraft] = useState('')
  const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(COLLAPSED_GROUPS_KEY) || '[]')
      return new Set(Array.isArray(saved) ? saved.filter((name): name is string => typeof name === 'string') : [])
    } catch {
      return new Set()
    }
  })
  const [deleteTarget, setDeleteTarget] = useState<DeleteTarget | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [customModel, setCustomModel] = useState('')
  const [pickerOpen, setPickerOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [models, setModels] = useState<{ models: string[]; current: string; source: string }>(
    { models: [], current: '', source: '' })
  const [mode, setMode] = useState<ChatMode>('ai')
  const [manual, setManual] = useState({ name: '', expression: '', family: 'reversal', mechanism: '' })
  const [input, setInput] = useState('')
  const [strategyEnabled, setStrategyEnabled] = useState(false)
  const [strategyDraft, setStrategyDraft] = useState(emptyStrategyDraft)
  const strategyMode = strategyEnabled || Boolean(snap?.strategyTask)
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [sending, setSending] = useState(false)
  const [workflowBusy, setWorkflowBusy] = useState(false)
  const workflowBusyRef = useRef(false)
  const activeSessionRef = useRef(sessionId)
  activeSessionRef.current = sessionId
  const [stopping, setStopping] = useState(false)
  const stoppingRef = useRef(false)
  const [pendingMessageTs, setPendingMessageTs] = useState('')
  const sendingRef = useRef(false)
  const sendEpochRef = useRef(0)
  const [readingAttachments, setReadingAttachments] = useState(false)
  const readingAttachmentsRef = useRef(false)
  const [sessionQuery, setSessionQuery] = useState('')
  const [searchRows, setSearchRows] = useState<ChatSessionRow[]>([])
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState('')
  const [searchedQuery, setSearchedQuery] = useState('')
  const attachmentChars = attachments.reduce((sum, item) => sum + item.text.length, 0)
  const attachmentsFull = attachments.length >= MAX_ATTACH || attachmentChars >= MAX_ATTACH_TOTAL_CHARS

  const [err, setErr] = useState('')
  const [pendingModel, setPendingModel] = useState('')
  const [lifecycle, setLifecycle] = useState<FactorLifecycle | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const pollFailRef = useRef(0)                       // §6.3 轮询连续失败计数
  const reqRidRef = useRef<{ rid: string; msg: string } | null>(null)  // §6.3 请求编号

  const running = snap?.status === 'running'
  const activeModel = snap?.override || snap?.model || ''
  const selectedModel = resolveChatModel(pendingModel, activeModel, models.current) || ''
  const hasConversation = (snap?.messages.length ?? 0) > 0 || (snap?.events.length ?? 0) > 0 || (snap?.progress?.length ?? 0) > 0 || running
  const candidateExpression = useMemo(() => {
    for (const message of [...(snap?.messages ?? [])].reverse()) {
      const expression = extractExpression(message.text)
      if (expression) return expression
    }
    return ''
  }, [snap?.messages])

  const loadSessions = () => {
    api.chatSessions().then((d) => {
      setSessions(d.sessions)
      setGroups(d.groups ?? [])
      setSessionsState('ready')
      setErr(previous => previous.startsWith('会话列表加载失败') ? '' : previous)
    }).catch((e) => { setSessionsState('error'); setErr(`会话列表加载失败：${String((e as Error).message ?? e)}`) })
  }

  useEffect(() => {
    if (!sessionQuery.trim()) return
    let active = true
    const timer = window.setTimeout(() => {
      setSearching(true)
      setSearchError('')
      api.chatSessions(sessionQuery).then(data => {
        if (active) { setSearchRows(data.sessions); setSearchedQuery(sessionQuery) }
      }).catch(() => { if (active) setSearchError('搜索失败，请修改关键词重试。') })
        .finally(() => { if (active) setSearching(false) })
    }, 250)
    return () => { active = false; window.clearTimeout(timer) }
  }, [sessionQuery, sessions])

  const isSearching = !!sessionQuery.trim() && (searching || searchedQuery !== sessionQuery) && !searchError
  const visibleSessions = sortSessions(sessionQuery.trim()
    ? (isSearching || searchError ? [] : searchRows) : sessions, sessionSort)
  const sessionSections = useMemo(() => [
    { name: '', rows: visibleSessions.filter((s) => !s.group) },
    ...groups.map((g) => ({ name: g.name, rows: visibleSessions.filter((s) => s.group === g.name) })),
  ].filter(section => !sessionQuery.trim() || section.rows.length > 0), [visibleSessions, groups, sessionQuery])

  const groupKey = (name: string) => name || UNGROUPED_KEY
  const toggleGroupVisibility = (name: string) => {
    const key = groupKey(name)
    setCollapsedGroups((current) => {
      const next = new Set(current)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }

  useEffect(() => {
    localStorage.setItem(COLLAPSED_GROUPS_KEY, JSON.stringify([...collapsedGroups]))
  }, [collapsedGroups])

  useEffect(() => {
    let alive = true
    const tick = async () => {
      if (!sessionId) return
      const epoch = sendEpochRef.current
      try {
        const s = await api.chatSnapshot(sessionId)
        if (alive && !sendingRef.current && epoch === sendEpochRef.current) {
          setSnap(s)
          setSnapshotState('ready')
          if (pollFailRef.current >= 3) {   // 恢复: 清连接中断横幅(只清本模块发的)
            pollFailRef.current = 0
            setErr((cur) => (cur.startsWith('连接中断') ? '' : cur))
          }
        }
      } catch {
        // §6.3: 连续失败显示"连接中断", 不无限转圈; 轮询继续, 服务端任务不受影响
        if (!alive) return
        setSnapshotState('error')
        pollFailRef.current += 1
        if (pollFailRef.current >= 3) {
          setErr(`连接中断：连续 ${pollFailRef.current} 次读取会话状态失败，正在重试（服务端任务可能仍在运行）`)
        }
      }
    }
    tick()
    loadSessions()
    api.chatModels().then((m) => alive && setModels(m)).catch(() => {})
    if (running) {
      const t = window.setInterval(tick, 1200)
      return () => { alive = false; window.clearInterval(t) }
    }
    return () => { alive = false }
  }, [sessionId, running, snapshotRetry]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [snap?.messages.length, snap?.events.length])

  useEffect(() => {
    if (!candidateExpression) { setLifecycle(null); return }
    let alive = true
    api.factorLifecycle(candidateExpression).then((data) => {
      if (alive) setLifecycle(data)
    }).catch(() => { if (alive) setLifecycle(null) })
    return () => { alive = false }
  }, [candidateExpression])

  const addFiles = async (files: FileList | null) => {
    if (!files?.length || readingAttachmentsRef.current || sendingRef.current) return
    readingAttachmentsRef.current = true
    setReadingAttachments(true)
    const next: Attachment[] = []
    let usedChars = attachments.reduce((n, a) => n + a.text.length, 0)
    const availableSlots = Math.max(0, MAX_ATTACH - attachments.length)
    const selected = Array.from(files).slice(0, availableSlots)
    if (selected.length < files.length) {
      setErr(`最多添加 ${MAX_ATTACH} 个附件`)
    }
    for (const f of selected) {
      if (!ATTACHMENT_ACCEPT.split(',').some(ext => f.name.toLowerCase().endsWith(ext))) {
        setErr(`不支持的附件格式：${f.name}。请选择 TXT、MD、CSV、JSON 或 LOG。`)
        continue
      }
      try {
        const raw = await f.text()
        const remaining = Math.max(0, MAX_ATTACH_TOTAL_CHARS - usedChars)
        if (remaining <= 0) {
          setErr(`附件总内容不能超过 ${MAX_ATTACH_TOTAL_CHARS.toLocaleString()} 字符`)
          break
        }
        const limit = Math.min(MAX_ATTACH_CHARS, remaining)
        const text = raw.slice(0, limit)
        next.push({
          name: f.name,
          text,
          originalChars: raw.length,
          truncated: raw.length > text.length,
        })
        usedChars += text.length
        if (raw.length > text.length) {
          setErr(`附件已截断：${f.name} 发送 ${text.length.toLocaleString()} / ${raw.length.toLocaleString()} 字符`)
        }
      } catch { setErr(`无法读取附件：${f.name}，请检查文件后重新添加。`) }
    }
    setAttachments((prev) => [...prev, ...next].slice(0, MAX_ATTACH))
    if (fileRef.current) fileRef.current.value = ''
    readingAttachmentsRef.current = false
    setReadingAttachments(false)
  }

  const send = async (text?: string, regenerate = false, approvedContinuation = false) => {
    if (workflowBusyRef.current && !approvedContinuation) return
    const msg = (text ?? input).trim()
    if ((!msg && attachments.length === 0) || sendingRef.current || readingAttachmentsRef.current || running) return
    let strategyTask = snap?.strategyTask?.parameters
    try {
      if (!strategyTask && strategyEnabled) strategyTask = buildStrategyTask(strategyDraft)
    } catch (error) { setErr((error as Error).message); return }
    sendingRef.current = true
    sendEpochRef.current += 1
    const submittedTs = nowTs()
    setPendingMessageTs(submittedTs)
    setSending(true)
    setErr('')
    const attached = !regenerate && attachments.length
      ? '\n\n' + attachments.map((a) => {
          const note = a.truncated
            ? `\n[附件提示：原文 ${a.originalChars.toLocaleString()} 字符，仅发送前 ${a.text.length.toLocaleString()} 字符]`
            : ''
          return `【附件: ${a.name}】${note}\n${a.text}`
        }).join('\n\n')
      : ''
    const prevSnap = snap        // §6.3 失败回滚用: 发送前的会话快照
    if (!regenerate) { setInput(''); setAttachments([]) }
    setSnap((prev) => ({
      id: prev?.id ?? 'pending', status: 'running', created: prev?.created ?? '',
      model: prev?.model ?? '', override: prev?.override ?? '',
      messages: [...(prev?.messages ?? []),
        { role: 'user', text: msg + (attached ? `\n\n📎 已附加 ${attachments.length} 个附件` : ''), ts: submittedTs }],
      events: [], progress: prev?.progress, workflow: prev?.workflow, strategyTask: prev?.strategyTask,
    }))
    try {
      // Explicit choice, existing session, then provider default; never list order.
      const effective = selectedModel || undefined
      // §6.3 requestId: 同文本重试复用编号 —— 服务端命中缓存直接回放, 不重复执行
      const full = msg + attached
      const requestKey = JSON.stringify([sessionId, full, effective, strategyTask])
      const rid = !regenerate && reqRidRef.current?.msg === requestKey
        ? reqRidRef.current.rid
        : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
      reqRidRef.current = { rid, msg: requestKey }
      const s = await api.chatSend(sessionId, full, effective, rid, strategyTask)
      reqRidRef.current = null
      setSessionId(s.id)
      localStorage.setItem(SID_KEY, s.id)
      setSnap(s)
      setPendingModel('')
      loadSessions()
    } catch (e) {
      // §6.3 发送失败: 退出假"运行中"、回滚乐观消息、保留输入与附件草稿
      setSnap(prevSnap ? { ...prevSnap, status: 'error' } : null)
      if (!regenerate) {
        setInput((cur) => (cur || msg))
        setAttachments((cur) => (cur.length > 0 ? cur : attachments))
      }
      setErr(String((e as Error).message ?? e))
    } finally {
      sendingRef.current = false
      setPendingMessageTs('')
      setSending(false)
    }
  }

  // 中断当前轮(2026-10-06): 只停"本轮", 不清历史 —— 中断前的对话内容留在面板上。
  // 服务端置闸后掐断在途 LLM 连接, worker 收口时把状态写成 stopped。
  const stop = async () => {
    if (!sessionId || stoppingRef.current || sendingRef.current) return
    stoppingRef.current = true
    setStopping(true)
    setErr('')
    try {
      const s = await api.chatCancel(sessionId)
      setSnap(s)
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally {
      stoppingRef.current = false
      setStopping(false)
    }
  }

  // 点击优化意见 → 打开 AI 对话页自动发送 pendingChatPrompt
  useEffect(() => {
    if (pendingChatPrompt && !sending) {
      const p = pendingChatPrompt
      setPendingChatPrompt(null)
      setInput(p)
      // 用 setTimeout 等 send 函数和 input state 都就绪
      setTimeout(() => send(p), 100)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingChatPrompt])

  const switchModel = async (model: string) => {
    setPickerOpen(false)
    if (!sessionId) { setPendingModel(model); return }
    try {
      const s = await api.chatSetModel(sessionId, model)
      setSnap(s)
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    }
  }

  const newChat = () => {
    if (sendingRef.current) return
    localStorage.removeItem(SID_KEY)
    setSessionId('')
    setStrategyEnabled(false)
    setStrategyDraft(emptyStrategyDraft())
    setSnapshotState('ready')
    setSnap(null)
    setErr('')
    setInput('')
    setAttachments([])
    setPendingModel('')
    setPickerOpen(false)
    api.chatModels().then(setModels).catch(() => {})
  }

  const openSession = (sid: string) => {
    if (sendingRef.current || sid === sessionId) return
    setStrategyEnabled(false)
    setStrategyDraft(emptyStrategyDraft())
    setSnapshotState('loading')
    setErr('')
    pollFailRef.current = 0
    setSnap(null)
    setPendingModel('')
    setPickerOpen(false)
    setSessionId(sid)
    localStorage.setItem(SID_KEY, sid)
  }

  const saveRename = async () => {
    const sid = renamingId
    if (!sid) return
    setRenamingId('')
    try {
      await api.chatRename(sid, renameDraft.trim())
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    }
  }

  const createGroup = async () => {
    const name = newGroupName.trim()
    if (!name) { setErr('分组名称不能为空'); return }
    setErr('')
    try {
      await api.chatGroupCreate(name)
      setCollapsedGroups((current) => {
        const next = new Set(current)
        next.delete(name)
        return next
      })
      setNewGroupName('')
      loadSessions()
    } catch (e) {
      setErr(`创建分组失败：${String((e as Error).message ?? e)}`)
    }
  }

  const saveGroupRename = async () => {
    const oldName = renamingGroup
    const newName = groupRenameDraft.trim()
    if (!oldName) return
    if (!newName) { setErr('分组名称不能为空'); return }
    setErr('')
    try {
      await api.chatGroupRename(oldName, newName)
      setCollapsedGroups((current) => {
        const next = new Set(current)
        if (next.delete(oldName)) next.add(newName)
        return next
      })
      setRenamingGroup('')
      setGroupRenameDraft('')
      loadSessions()
    } catch (e) {
      setErr(`重命名分组失败：${String((e as Error).message ?? e)}`)
    }
  }

  const moveSession = async (sid: string, group: string) => {
    setErr('')
    try {
      await api.chatGroupAssign(sid, group)
      loadSessions()
    } catch (e) {
      setErr(`移动对话失败：${String((e as Error).message ?? e)}`)
    }
  }

  const confirmDelete = async () => {
    if (!deleteTarget || deleting) return
    setDeleting(true)
    setErr('')
    try {
      if (deleteTarget.kind === 'session') {
        await api.chatDelete(deleteTarget.id)
        if (deleteTarget.id === sessionId) newChat()
      } else {
        await api.chatGroupDelete(deleteTarget.name)
        setCollapsedGroups((current) => {
          const next = new Set(current)
          next.delete(deleteTarget.name)
          return next
        })
      }
      setDeleteTarget(null)
      loadSessions()
    } catch (e) {
      setErr(`${deleteTarget.kind === 'session' ? '删除对话' : '删除分组'}失败：${String((e as Error).message ?? e)}`)
    } finally {
      setDeleting(false)
    }
  }

  const workflowAction = async (action: WorkflowAction) => {
    if (!sessionId || !snap?.workflow || running || sendingRef.current || workflowBusyRef.current) return
    const origin = sessionId
    workflowBusyRef.current = true
    setWorkflowBusy(true)
    setErr('')
    try {
      const next = await api.chatWorkflow(origin, action, snap.workflow.plan_hash, snap.workflow.version)
      setSnap(current => current?.id === origin ? next : current)
      if (activeSessionRef.current !== origin) return
      if (action === 'approve') await send('执行当前已批准计划，严格按步骤和冻结参数推进。', true, true)
      if (action === 'revise') setInput('请根据以下修改意见重新生成计划：')
      if (action === 'new_task') setInput('')
    } catch (e) {
      setErr(`工作流操作失败：${String((e as Error).message ?? e)}`)
    } finally {
      workflowBusyRef.current = false
      setWorkflowBusy(false)
    }
  }

  const sendToLab = (expression: string, name: string, mechanism = '', family = 'reversal') => {
    if (mode === 'ai') {
      setInput(`请为候选 ${expression} 制定预筛计划，先明确名称、数据区间、股票池与验证标准，等待我批准。`)
      return
    }
    setPendingFactor({
      name: name || '对话因子', expression, family, mechanism,
      hypothesis: `来自 AI 对话: ${expression}`, source: mode === 'manual' ? 'chat_manual' : 'chat_ai',
    })
    goto('lab')
  }

  // 对话生成完整回测代码: 用户命名 → 生成 → 存入策略库 → 回测进程页完整显示
  const genCodeFromExpr = async (expression: string) => {
    setInput(`请为 ${expression} 制定生成策略代码的计划，先确认名称和假设，批准后生成草稿，提交后保存策略。`)
  }

  const submitManual = () => {
    if (!manual.expression.trim() || !manual.name.trim()) {
      setErr('名称与表达式必填')
      return
    }
    sendToLab(manual.expression.trim(), manual.name.trim(),
      manual.mechanism.trim(), manual.family)
    setManual({ name: '', expression: '', family: 'reversal', mechanism: '' })
  }

  // 归并时间线(排序: 归一化 ts 去毫秒, 避免消息带 .123 而事件不带导致顺序错乱)
  const items: Item[] = [
    ...(snap?.messages ?? []).map((m): Item => ({ kind: 'msg', ts: m.ts, m })),
    ...(snap?.progress ?? []).map((p): Item => ({ kind: 'progress', ts: p.question_ts, p })),
    ...(snap?.events ?? []).filter(e => !(snap?.progress?.length) || e.type === 'reply' || e.type === 'probe_report').filter(e => e.type !== 'reply' || !(snap?.messages ?? []).some(m => m.role === 'assistant' && m.text === e.text)).map((e): Item => ({ kind: 'ev', ts: e.ts, e })),
  ].sort((a, b) => {
    const c = sortKey(a.ts).localeCompare(sortKey(b.ts))
    if (c !== 0) return c
    if (a.kind === 'progress' || b.kind === 'progress') {
      const order = (it: Item) => it.kind === 'msg' && it.m.role === 'user' ? 0 : it.kind === 'progress' ? 1 : 2
      return order(a) - order(b)
    }
    if (a.kind === 'ev' && b.kind === 'msg') return -1
    if (a.kind === 'msg' && b.kind === 'ev') return 1
    return 0
  })

  // 模式 Tab + 附件(输入区复用)
  const ModeTabs = (
    <fieldset className="chat-mode-picker">
      <legend className="sr-only">因子输入方式</legend>
      {([['ai', 'AI 生成因子'], ['manual', '我自己写因子']] as const).map(([k, label]) => (
        <label key={k} className={`chat-mode-option ${mode === k ? 'is-selected' : ''}`}>
          <input type="radio" name="chat-mode" value={k} checked={mode === k}
            onChange={() => { setMode(k); setErr('') }} />
          <span>{label}</span>
        </label>
      ))}
    </fieldset>
  )

  const InputArea = (
    <div className="space-y-2">
      {err && (/GET \/api\//.test(err)
        ? <div className="load-error" role="alert"><span>暂时无法读取研究服务，请检查服务连接后重试。</span><button type="button" onClick={loadSessions}>重新连接</button><details><summary>技术详情</summary><p className="break-all">{err}</p></details></div>
        : <p role="alert" className="text-xs text-bad">{err}</p>)}
      {mode === 'ai' ? (
        <>
          <StrategyScope enabled={strategyEnabled} setEnabled={setStrategyEnabled} draft={strategyDraft} setDraft={setStrategyDraft}
            locked={Boolean(snap?.messages.length) || sending || Boolean(running)} fixed={snap?.strategyTask?.parameters} />
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (shouldSendOnEnter(e.key, e.shiftKey, e.nativeEvent.isComposing, e.keyCode)) { e.preventDefault(); send() }
            }}
            rows={2}
            disabled={sending}
            placeholder="向 AI 研究助手提问… (Enter 发送, Shift+Enter 换行)"
            className="w-full resize-none rounded-lg border border-line bg-bg px-3 py-2 text-sm focus:border-brand"
            aria-label="对话输入框"
          />
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {attachments.map((a, i) => (
                <span key={i} className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-0.5 text-xs text-muted">
                  📎 {a.name}{a.truncated && <span className="text-warn" title={`原文 ${a.originalChars.toLocaleString()} 字符，仅发送 ${a.text.length.toLocaleString()} 字符`}>（已截断）</span>}
                  <button type="button" onClick={() => setAttachments((p) => p.filter((_, j) => j !== i))}
                    className="text-muted hover:text-bad" aria-label={`移除附件 ${a.name}`}>
                    <X size={10} />
                  </button>
                </span>
              ))}
            </div>
          )}
          <div className="chat-composer-actions flex items-center gap-2">
            <button type="button" onClick={() => fileRef.current?.click()}
              disabled={attachmentsFull || readingAttachments || sending}
              aria-describedby="attachment-capacity"
              className="disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand"
              title="添加附件(文本文件: 论文摘录/研报笔记/CSV 摘要)" aria-label="添加附件">
              + 附件
            </button>
            <span id="attachment-capacity" className="text-xs text-muted" role="status">
              {readingAttachments ? '正在读取附件…' : `附件 ${attachments.length}/${MAX_ATTACH} · ${attachmentChars.toLocaleString()}/${MAX_ATTACH_TOTAL_CHARS.toLocaleString()} 字符`}
              <span className="block">{attachmentsFull ? '已达上限，请移除附件后再添加。' : '每个最多 16,000 字符；附件随消息发送。'}</span>
            <span className="block">支持 TXT、MD、CSV、JSON、LOG；PDF 请到 RAG 文章库阅读。</span></span>
            {sending ? (
              <Btn variant="primary" className="ml-auto" disabled><Loader2 size={14} className="animate-spin" aria-hidden />发送中…</Btn>
            ) : running ? (
              <Btn variant="primary" className="ml-auto" onClick={() => stop()}>
                <Square size={14} /> 停止
              </Btn>
            ) : (
              <Btn variant="primary" className="ml-auto" onClick={() => send()}
                disabled={sending || readingAttachments || (!input.trim() && attachments.length === 0)}>
                <Send size={14} /> 发送
              </Btn>
            )}
          </div>
        </>
      ) : (
        <>
          <div className="grid gap-2 grid-cols-[1fr_2fr]">
            <input value={manual.name} onChange={(e) => setManual({ ...manual, name: e.target.value })}
              className="rounded border border-line bg-bg px-3 py-2 text-sm"
              placeholder="因子名称, 如: 缩量企稳" aria-label="因子名称" />
            <input value={manual.expression} onChange={(e) => setManual({ ...manual, expression: e.target.value })}
              className="rounded border border-line bg-bg px-3 py-2 font-mono text-sm"
              placeholder="rank(-ts_delta(close, 21))" aria-label="因子表达式" />
          </div>
          <div className="flex items-end gap-2">
            <select value={manual.family} onChange={(e) => setManual({ ...manual, family: e.target.value })}
              className="rounded border border-line bg-bg px-2.5 py-2 text-xs" aria-label="异象族">
              {['reversal', 'momentum', 'lowvol', 'volume', 'price_volume', 'liquidity', 'event', 'fundamental'].map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
            <input value={manual.mechanism} onChange={(e) => setManual({ ...manual, mechanism: e.target.value })}
              className="flex-1 rounded border border-line bg-bg px-3 py-2 text-sm"
              placeholder="经济机制, 如: 行为偏差(过度反应)" aria-label="经济机制" />
            <Btn variant="primary" onClick={submitManual}
              disabled={!manual.expression.trim() || !manual.name.trim()}>
              <FlaskConical size={14} /> 送入实验室验证
            </Btn>
          </div>
        </>
      )}
    </div>
  )

  return (
    <div className={`chat-workspace ${showSessions ? 'sessions-open' : ''}`}>
      <div className="chat-tools">
        <button type="button" className="chat-history-toggle" aria-expanded={showSessions} aria-controls="chat-sessions" onClick={() => setShowSessions(v => !v)}><BookOpenText size={15} />{showSessions ? '收起历史对话' : '历史对话'}</button>
        <span className="text-xs text-muted block">从假设开始，让每一步研究都有据可查</span>
        <button type="button" className="chat-history-toggle ml-auto" disabled={sending} onClick={newChat}><Pencil size={14} />新建对话</button>
      </div>
      {/* 会话侧栏 */}
      <aside id="chat-sessions" className={`chat-sessions min-h-0 flex-col rounded-xl border border-line bg-panel ${showSessions ? 'flex' : 'hidden'}`}>
        <div className="border-b border-line p-3">
          <div className="flex gap-2">
            <Btn variant="primary" className="min-w-0 flex-1" disabled={sending} onClick={newChat}>新建对话</Btn>
            <button type="button" onClick={() => setGroupEditorOpen((v) => !v)}
              aria-expanded={groupEditorOpen} aria-label="管理对话分组" title="管理分组"
              className={`rounded-lg border px-2.5 transition-colors ${
                groupEditorOpen ? 'border-brand-dim bg-brand/10 text-brand' : 'border-line bg-panel2 text-muted hover:text-ink'}`}>
              <FolderPlus size={15} />
            </button>
          </div>
          <label htmlFor="chat-search" className="mt-3 block text-xs text-muted">搜索历史对话</label>
          <div className="mt-1 flex gap-1">
            <input id="chat-search" type="search" value={sessionQuery} maxLength={200}
              onChange={e => { setSessionQuery(e.target.value); setSearchError('') }}
              placeholder="标题、分组或消息内容"
              className="min-w-0 flex-1 rounded border border-line bg-bg px-2 py-1.5 text-xs" />
            {sessionQuery && <button type="button" aria-label="清除历史搜索" onClick={() => setSessionQuery('')} className="rounded px-1 text-muted"><X size={14} aria-hidden /></button>}
          </div>
          {sessionQuery.trim() && <p className="mt-1 text-xs text-muted" role="status">{isSearching ? '正在搜索全部消息…' : searchError || `找到 ${visibleSessions.length} 条对话`}</p>}
          <label className="chat-sort-label">分组内排序
            <select aria-label="历史对话排序" value={sessionSort} onChange={e => setSessionSort(e.target.value as typeof sessionSort)}>
              <option value="recent">最近活动优先</option><option value="oldest">最早创建优先</option><option value="title">名称顺序</option>
            </select>
          </label>
          {groupEditorOpen && (
            <div className="mt-3 space-y-2 rounded-lg border border-line bg-bg/60 p-2">
              <label className="block text-xs font-medium text-muted" htmlFor="new-chat-group">新建分组</label>
              <div className="flex gap-1.5">
                <input id="new-chat-group" value={newGroupName} maxLength={40}
                  onChange={(e) => setNewGroupName(e.target.value)}
                  onKeyDown={(e) => { if (e.key === 'Enter') void createGroup() }}
                  placeholder="如：论文精读"
                  className="min-w-0 flex-1 rounded border border-line bg-panel px-2 py-1.5 text-xs text-ink outline-none focus:border-brand-dim" />
                <button type="button" onClick={createGroup} disabled={!newGroupName.trim()}
                  className="rounded bg-brand px-2 text-xs text-white disabled:opacity-40">添加</button>
              </div>
              {groups.length === 0 && <p className="py-1 text-xs text-muted">还没有分组。</p>}
              {groups.map((g) => (
                <div key={g.name} className="flex min-w-0 items-center gap-1.5 text-xs">
                  {renamingGroup === g.name ? (
                    <input autoFocus value={groupRenameDraft} maxLength={40}
                      onChange={(e) => setGroupRenameDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') void saveGroupRename()
                        else if (e.key === 'Escape') setRenamingGroup('')
                      }}
                      className="min-w-0 flex-1 rounded border border-brand-dim bg-panel px-2 py-1 text-xs outline-none"
                      aria-label="新分组名称" />
                  ) : <span className="min-w-0 flex-1 truncate text-ink" title={g.name}>{g.name} <span className="text-muted">{g.count}</span></span>}
                  {renamingGroup === g.name ? (
                    <button type="button" onClick={saveGroupRename} className="rounded p-1 text-ok" title="保存分组名称"><Check size={12} /></button>
                  ) : (
                    <button type="button" onClick={() => { setRenamingGroup(g.name); setGroupRenameDraft(g.name) }}
                      className="rounded p-1 text-muted hover:text-brand" title="重命名分组"><Pencil size={12} /></button>
                  )}
                  <button type="button" onClick={() => setDeleteTarget({ kind: 'group', name: g.name, count: g.count })}
                    className="rounded p-1 text-muted hover:text-bad" title="删除分组"><Trash2 size={12} /></button>
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-2">
          {sessionsState === 'loading' && <p className="px-2 py-6 text-xs text-muted" role="status">正在读取历史对话…</p>}
          {sessionsState === 'error' && <div className="load-error">暂时无法读取历史对话。<button type="button" onClick={loadSessions}>重试</button></div>}
          {sessionsState === 'ready' && sessions.length === 0 && (
            <p className="px-2 py-6 text-center text-xs text-muted">暂无历史对话<br /><span className="text-xs">发送第一条消息后会自动保存</span></p>
          )}
          {sessionQuery.trim() && !isSearching && !searchError && visibleSessions.length === 0 && <p className="px-2 py-4 text-xs text-muted">没有匹配的对话，请换一个关键词。</p>}
          {sessionSections.map((section) => (
            <section key={section.name || '__ungrouped'} className="mb-3">
              <button type="button"
                onClick={() => toggleGroupVisibility(section.name)} disabled={!!sessionQuery.trim()}
                aria-expanded={(!!sessionQuery.trim() || !collapsedGroups.has(groupKey(section.name)))}
                aria-label={sessionQuery.trim() ? `搜索匹配分组 ${section.name || '未分组'}` : `${collapsedGroups.has(groupKey(section.name)) ? '展开' : '折叠'}分组 ${section.name || '未分组'}`} 
                className="mb-1 flex w-full items-center gap-1.5 rounded-md px-2 py-1.5 text-left text-xs font-semibold text-muted outline-none transition-colors hover:bg-panel2 hover:text-ink focus-visible:ring-1 focus-visible:ring-brand">
                <span className="min-w-0 flex-1 truncate" title={section.name || '未分组'}>{section.name || '未分组'}</span>
                <span className="shrink-0 font-mono text-xs font-normal text-muted/80">{section.rows.length}</span>
                <ChevronRight size={13} aria-hidden
                  className={`shrink-0 transition-transform duration-200 ${!sessionQuery.trim() && collapsedGroups.has(groupKey(section.name)) ? '' : 'rotate-90'}`} />
              </button>
              {(!!sessionQuery.trim() || !collapsedGroups.has(groupKey(section.name))) && section.rows.length === 0 && groups.length > 0 && (
                <p className="px-2 py-1.5 text-xs text-muted/70">空分组</p>
              )}
              {(!!sessionQuery.trim() || !collapsedGroups.has(groupKey(section.name))) && section.rows.map((s) => (
                <div key={s.id}
                  className={`chat-session-row group mb-1 w-full rounded-lg px-2.5 py-2 text-left transition-colors ${
                    s.id === sessionId ? 'bg-brand/12 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'
                  }`}>
                  {renamingId === s.id ? (
                    <input autoFocus value={renameDraft}
                      onChange={(e) => setRenameDraft(e.target.value)}
                      onClick={(e) => e.stopPropagation()}
                      onKeyDown={(e) => {
                        e.stopPropagation()
                        if (e.key === 'Enter') void saveRename()
                        else if (e.key === 'Escape') setRenamingId('')
                      }}
                      onBlur={() => setRenamingId('')}
                      maxLength={80}
                      className="w-full rounded border border-brand-dim bg-bg px-1.5 py-1 text-xs font-medium text-ink outline-none"
                      aria-label="会话名称" />
                  ) : (
                    <div className="flex items-start justify-between gap-1">
                      <button type="button" disabled={sending} onClick={() => openSession(s.id)}
                        className="min-w-0 flex-1 truncate rounded text-left text-xs font-medium outline-none hover:underline focus-visible:ring-1 focus-visible:ring-brand"
                        aria-current={s.id === sessionId ? 'true' : undefined}
                        title={`打开对话：${s.title || s.preview || '(空会话)'}`}>
                        {s.title || s.preview || '(空会话)'}
                      </button>
                      <div className="flex shrink-0 opacity-70 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                        <button type="button" aria-label="重命名对话" title="重命名"
                          onClick={() => { setRenamingId(s.id); setRenameDraft(s.title || s.preview || '') }}
                          className="rounded p-1.5 text-muted hover:bg-panel hover:text-brand"><Pencil size={13} /></button>
                        <button type="button" aria-label="删除对话" title={s.status === 'running' ? '请先停止运行' : '删除对话'}
                          disabled={s.status === 'running'}
                          onClick={() => setDeleteTarget({ kind: 'session', id: s.id, label: s.title || s.preview || '(空会话)' })}
                          className="rounded p-1.5 text-muted hover:bg-panel hover:text-bad disabled:cursor-not-allowed disabled:opacity-50 disabled:text-bad/40 disabled:bg-panel2"><Trash2 size={13} /></button>
                      </div>
                    </div>
                  )}
                  <div className="mt-1 flex min-w-0 items-center gap-1.5 text-xs">
                    <span className="shrink-0">{s.n_msgs} 条消息</span>
                    {s.status === 'running' && <span className="shrink-0 text-brand">运行中 · 暂不可删除</span>}
                    <select value={s.group || ''}
                      onChange={(e) => void moveSession(s.id, e.target.value)}
                      className="min-w-0 flex-1 truncate rounded border border-transparent bg-transparent px-0.5 py-0.5 text-xs text-muted outline-none hover:border-line focus:border-brand-dim"
                      aria-label={`移动对话 ${s.title || s.preview || ''} 到分组`}>
                      <option value="">未分组</option>
                      {groups.map((g) => <option key={g.name} value={g.name}>{g.name}</option>)}
                    </select>
                  </div>
                  <p className="chat-session-time">{activityLabel(s)}</p>
                </div>
              ))}
            </section>
          ))}
        </div>
        <div className="border-t border-line px-3 py-2.5 text-xs leading-relaxed text-muted">
          对话与分组保存在本地；删除对话不会删除因子运行记录或 RAG 文档。
        </div>
      </aside>

      {/* 主区: 空状态 = 居中问好+大输入框; 有对话 = 时间线+底部输入 */}
      {sessionId && !snap ? (
        <div className="chat-session-gate">
          {snapshotState === 'error' ? <div className="load-error" role="alert"><span>无法读取这条对话，历史内容尚未加载。</span><button type="button" onClick={() => { setSnapshotState('loading'); setSnapshotRetry(v => v + 1) }}>重新读取对话</button></div> : <LoadingBlock label="正在读取对话内容" />}
        </div>
      ) : !hasConversation ? (
        <div className="chat-welcome flex min-w-0 flex-col items-center justify-center gap-5 py-6 px-6">
          <div className="chat-introduction pointer-events-none select-none text-center"><div className="research-emblem" aria-hidden><FlaskConical size={25} strokeWidth={1.6} /></div>
            <h1 className="text-2xl font-semibold text-ink">{sessionId ? '这条对话还没有消息' : '开始一项因子研究'}</h1>
            <p className="mt-2 text-sm text-muted">提出经济假设、分析文献，或检查已有公式。</p>
          </div>
          <div className="research-composer w-full max-w-3xl rounded-xl border border-line bg-panel p-5">
            <div className="flex items-center justify-between">
              {ModeTabs}
              <button type="button" onClick={() => setSettingsOpen(true)}
                className="rounded border border-line bg-panel2 px-2 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
                title="API 设置" aria-label="打开 API 设置">
                <Settings2 size={13} />
              </button>
            </div>
            {mode === 'ai' && (
              <details className="chat-model-settings mt-3 text-xs text-muted"><summary className="cursor-pointer py-1">模型设置 · {selectedModel || models.current || '配置默认模型'}</summary><div className="mt-2 flex flex-wrap items-center gap-2">
                <span>模型</span>
                <select value={selectedModel}
                  onChange={(e) => setPendingModel(e.target.value)}
                  className="max-w-full rounded border border-line bg-bg px-2 py-1 font-mono text-xs"
                  aria-label="选择模型">
                  {!selectedModel && <option value="">使用配置默认模型</option>}
                  {[...new Set([models.current, selectedModel, ...models.models].filter(Boolean))].map(m =>
                    <option key={m} value={m}>{m}{m === models.current ? '（默认）' : ''}</option>)}
                </select>
                <span>{models.models.length} 个模型</span>
                <input value={customModel} onChange={e => setCustomModel(e.target.value)}
                  placeholder="自定义模型 id" aria-label="自定义模型"
                  className="min-w-0 w-32 rounded border border-line bg-bg px-2 py-1 font-mono text-xs" />
                <button type="button" disabled={!customModel.trim()} onClick={() => {
                  setPendingModel(customModel.trim()); setCustomModel('')
                }}>使用</button>
                {pendingModel && <span className="text-brand">将在下次发送时生效</span>}
              </div></details>
            )}
            <div className="mt-2">
              {InputArea}
            </div>
          </div>
          <section className="research-shortcuts" aria-label="快捷动作">
          <p>快捷动作 · 将问题填入输入框</p>
          <div className="research-prompts" aria-label="研究起点">
            <button type="button" onClick={() => { setMode('ai'); setInput('请帮助我提出一个可证伪的因子研究假设，并说明所需数据与验证方法。') }}><MessageSquare size={15} aria-hidden />提出经济假设</button>
            <button type="button" onClick={() => { setMode('ai'); setInput('请帮助我检查以下因子公式的数据时点、方向和潜在失效场景：') }}><FlaskConical size={15} aria-hidden />检查因子公式</button>
            <button type="button" onClick={() => { setMode('ai'); setInput('请分析我将提供的文献，区分原文证据、研究假设和需要进一步验证的结论。') }}><BookOpenText size={15} aria-hidden />分析研究文献</button>
          </div>
          </section>
          <details className="w-full max-w-3xl text-xs leading-relaxed text-muted"><summary className="cursor-pointer">模型切换与知识库说明</summary><p className="mt-2">
            任务启动时固定服务商、接口与请求模型，论文、假设、挖掘和修订沿用同一配置。同模型重试仍失败时明确停止；配置冲突需处理后才能继续。
            精读概要自动落盘知识库，供因子生成检索线索；不会直接升级证据等级。
          </p></details>
          <details className="w-full max-w-3xl text-xs text-muted"><summary className="cursor-pointer">研究假设的七项要求</summary><div className="mt-3"><HypothesisContractCard compact onStart={() => setInput('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} /></div></details>
        </div>
      ) : (
        <Panel className="flex min-h-0 min-w-0 flex-1 flex-col">
          <header className="relative flex items-center justify-between border-b border-line px-5 py-3">
            <div className="flex items-center gap-2">
              <Bot size={16} className="text-brand" aria-hidden />
              <span className="text-sm font-semibold">{strategyMode ? '策略问股 · 条件与证据' : 'AI 因子研究台'}</span>
            </div>
            <div className="flex items-center gap-2 text-xs">
              {running ? (
                <span className="inline-flex items-center gap-1.5 text-brand" role="status">
                  <Loader2 size={13} className="animate-spin" aria-hidden /> {sending ? '消息发送中…' : '对话中…（可点「停止」中断）'}
                </span>
              ) : snap?.status === 'stopped' ? (
                <span className="inline-flex items-center gap-1.5 text-warn" role="status">
                  <Square size={12} /> 已中断 · 中断前内容已保留
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-ok">
                  <span className="h-1.5 w-1.5 rounded-full bg-ok" aria-hidden /> 就绪
                </span>
              )}
              <button type="button" onClick={() => setSettingsOpen(true)}
                className="rounded border border-line bg-panel2 px-2 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
                title="API 设置" aria-label="打开 API 设置">
                <Settings2 size={13} />
              </button>
              <button type="button" onClick={() => setPickerOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 font-mono text-xs text-brand transition-colors hover:bg-brand/20"
                aria-haspopup="listbox" aria-expanded={pickerOpen}>
                <Bot size={12} /> {activeModel || '选择模型'} ▾
              </button>
              {pickerOpen && (
                <div className="absolute right-5 top-12 z-20 w-72 rounded-lg border border-line bg-panel shadow-xl"
                  role="listbox" aria-label="选择模型">
                  <div className="flex items-center justify-between border-b border-line px-3 py-2">
                    <span className="text-xs font-semibold">切换模型</span>
                    <button type="button" onClick={() => setPickerOpen(false)}
                      className="text-muted hover:text-ink" aria-label="关闭">
                      <X size={13} />
                    </button>
                  </div>
                  <div className="max-h-64 overflow-y-auto p-1">
                    {models.models.length === 0 && (
                      <p className="px-3 py-3 text-xs text-muted">暂无发现的模型 — 可在下方直接输入任意模型 id</p>
                    )}
                    {models.models.map((m) => (
                      <button key={m} type="button" role="option" aria-selected={m === activeModel}
                        onClick={() => switchModel(m)}
                        className="flex w-full items-center justify-between rounded px-3 py-2 text-left font-mono text-xs text-ink transition-colors hover:bg-brand/10">
                        <span>{m}</span>
                        {m === activeModel && <Check size={13} className="text-ok" />}
                      </button>
                    ))}
                  </div>
                  <div className="border-t border-line p-2">
                    <div className="flex items-center gap-1.5">
                      <input value={customModel} onChange={(e) => setCustomModel(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && customModel.trim()) {
                            const v = customModel.trim(); setCustomModel(''); void switchModel(v)
                          }
                        }}
                        placeholder="输入任意模型 id…" maxLength={200}
                        className="min-w-0 flex-1 rounded border border-line bg-bg px-2 py-1 font-mono text-xs text-ink outline-none focus:border-brand-dim"
                        aria-label="自定义模型" />
                      <button type="button"
                        onClick={() => { const v = customModel.trim(); if (v) { setCustomModel(''); void switchModel(v) } }}
                        className="rounded border border-brand-dim bg-brand/10 px-2 py-1 text-xs text-brand transition-colors hover:bg-brand/20">
                        使用
                      </button>
                    </div>
                  </div>
                  <p className="border-t border-line px-3 py-2 text-xs leading-relaxed text-muted">
                    {models.source || '模型列表'} · 模型 ID 须由当前服务商支持；任务运行期间保持固定模型，失败不会切换其他模型
                  </p>
                </div>
              )}
            </div>
          </header>

          <div className="chat-transcript min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-4">
            {!strategyMode && <ChatWorkflow state={snap?.workflow} busy={running || sending} actionBusy={workflowBusy}
              onAction={action => { void workflowAction(action) }}
              onContinue={() => { void send('继续当前已批准计划中的未完成步骤，不重复任何已尝试步骤。', true) }} />}
            {!strategyMode && <HypothesisContractCard onStart={() => setInput('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} />}
            {lifecycle && <FactorLifecycleCard lifecycle={lifecycle} />}
            {items.map((it, i) =>
              it.kind === 'msg'
                ? <MessageBubble key={`m${i}`} m={it.m} pending={sending && it.m.role === 'user' && it.m.ts === pendingMessageTs}
                    context={replyContext(it.m, snap?.messages ?? [], snap?.events ?? [])}
                    latestExpression={candidateExpression}
                    latestGrade={lifecycle?.evidence_grade}
                    onSendToLab={(expression) => sendToLab(expression, 'AI 对话因子')}
                    onGenCode={genCodeFromExpr} />
                : it.kind === 'progress' ? <ChatProgress key={it.p.id} record={it.p} />
                : <EventLine key={`e${i}`} ev={it.e} model={snap?.model} />,
            )}
            {running && !sending && items.length > 0 && (snap?.events.length ?? 0) === 0 && (
              <p className="flex items-center gap-2 pl-1 text-xs text-muted" role="status">
                <Loader2 size={12} className="animate-spin" /> 模型思考中…
              </p>
            )}
            <ChatActions key={sessionId} messages={snap?.messages ?? []} running={running}
              busy={sending || readingAttachments || workflowBusy} stopping={stopping} onStop={stop}
              onRegenerate={() => { const question = lastQuestion(snap?.messages ?? []); if (question) void send(question, true) }} />
            <div ref={bottomRef} />
          </div>

          <div className="border-t border-line px-5 py-3">
            {ModeTabs}
            <div className="mt-2">
              {InputArea}
            </div>
          </div>
        </Panel>
      )}

      {deleteTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-4"
          role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget && !deleting) setDeleteTarget(null) }}>
          <div role="dialog" aria-modal="true" aria-labelledby="chat-delete-title"
            className="w-full max-w-sm rounded-xl border border-line bg-panel p-5 shadow-2xl">
            <div className="flex items-start gap-3">
              <span className="rounded-lg bg-bad/10 p-2 text-bad"><Trash2 size={17} /></span>
              <div className="min-w-0 flex-1">
                <h2 id="chat-delete-title" className="text-sm font-semibold text-ink">
                  {deleteTarget.kind === 'session' ? '永久删除这条对话？' : '删除这个分组？'}
                </h2>
                <p className="mt-1 break-words text-xs leading-relaxed text-muted">
                  {deleteTarget.kind === 'session'
                    ? `“${deleteTarget.label}”的消息历史将从本机删除，无法在工作台中恢复；因子运行记录和 RAG 文档不会被删除。`
                    : `分组“${deleteTarget.name}”将被删除，其中 ${deleteTarget.count} 条对话会移回“未分组”，对话内容不会删除。`}
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" autoFocus disabled={deleting} onClick={() => setDeleteTarget(null)}
                className="rounded-lg border border-line px-3 py-1.5 text-xs text-muted hover:text-ink disabled:opacity-50">取消</button>
              <button type="button" disabled={deleting} onClick={confirmDelete}
                className="inline-flex items-center gap-1.5 rounded-lg bg-bad px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50">
                {deleting ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />}
                {deleteTarget.kind === 'session' ? '删除对话' : '删除分组'}
              </button>
            </div>
          </div>
        </div>
      )}

      <input ref={fileRef} type="file" multiple className="hidden" accept={ATTACHMENT_ACCEPT}
        onChange={(e) => addFiles(e.target.files)} aria-hidden />
      <ApiSettingsModal open={settingsOpen} onClose={() => { setSettingsOpen(false); api.chatModels().then(setModels).catch(() => {}) }} />
    </div>
  )
}

function MessageBubble({ m, pending = false, context, latestExpression, latestGrade, onSendToLab, onGenCode }: {
  m: ChatMessage
  pending?: boolean
  context: { question: string; sources: AnswerSource[] }
  latestExpression?: string
  latestGrade?: FactorEvidenceGrade
  onSendToLab: (expression: string) => void
  onGenCode: (expression: string) => void
}) {
  const expressions = extractExpressions(m.text)
  const [choice, setChoice] = useState('')
  const expression = expressions.includes(choice) ? choice : expressions[0]
  const normalized = (value?: string) => (value ?? '').replace(/\s+/g, '')
  const expressionGrade = normalized(expression) === normalized(latestExpression) ? latestGrade : undefined
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[78%] items-start gap-2">
          <div className={`whitespace-pre-wrap rounded-lg rounded-tr-sm border px-3.5 py-2 text-sm leading-relaxed ${pending ? 'chat-pending-message' : 'border-brand-dim/50 bg-brand/10 text-ink'}`}>
            {m.text}
            {pending && <div className="mt-2 flex items-center gap-1.5 text-xs" role="status"><Loader2 size={12} className="animate-spin" aria-hidden />发送中… <time dateTime={m.ts}>{new Date(m.ts).toLocaleTimeString('zh-CN', { hour12: false })}</time></div>}
          </div>
          <CircleUser size={18} className="mt-1 shrink-0 text-muted" aria-hidden />
        </div>
      </div>
    )
  }
  const isErr = m.model === 'error' || m.model === '(离线)' || m.model === 'tool_error'
  const hasExpr = !isErr && !!expression
  return (
    <div className="flex justify-start">
      <div className="flex max-w-[82%] items-start gap-2">
        <Bot size={18} className="mt-1 shrink-0 text-brand" aria-hidden />
        <div className="space-y-2">
          <div className={`rounded-lg rounded-tl-sm border px-3.5 py-2 text-sm leading-relaxed ${
            isErr ? 'border-bad/30 bg-bad/5 text-bad/90' : 'border-line bg-panel2 text-ink/90'
          }`}>
            {isErr ? <div className="whitespace-pre-wrap">{m.text}</div> : <AssistantAnswer text={m.text} question={context.question} sources={context.sources} />}
            {m.model && !isErr && (
              <div className="mt-1.5 border-t border-line/60 pt-1 font-mono text-xs text-muted">
                {m.model === 'tool_result' ? '系统工具记录' : m.model}
              </div>
            )}
          </div>
          {hasExpr && (
            <div className="flex flex-wrap gap-2">
              {expressions.length > 1 && <select aria-label="选择本条回复的表达式" value={expression}
                onChange={e => setChoice(e.target.value)} className="w-full max-w-xl rounded border border-line bg-bg p-1 font-mono text-xs">
                {expressions.map((expr, i) => <option key={expr} value={expr}>{i + 1}. {expr}</option>)}
              </select>}
              <div className="w-full">
                <EvidenceGradeBadge grade={expressionGrade} />
                {!expressionGrade && (
                  <span className="ml-2 text-xs text-muted">该表达式尚未由服务端完成证据评级</span>
                )}
              </div>
              <button type="button" onClick={() => onSendToLab(expression)}
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 text-xs text-brand transition-colors hover:bg-brand/20">
                <FlaskConical size={12} /> 制定预筛计划
              </button>
              <button type="button" onClick={() => onGenCode(expression)}
                className="inline-flex items-center gap-1.5 rounded border border-ok/40 bg-ok/10 px-2.5 py-1 text-xs text-ok transition-colors hover:bg-ok/20">
                <FileCode2 size={12} /> 制定策略代码计划
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function EventLine({ ev, model }: { ev: ChatEvent; model?: string }) {
  if (ev.type === 'strategy_observation') return <StrategyEvidence result={ev.result} />
  const [open, setOpen] = useState(false)
  if (ev.type === 'tool_start') return <p className="text-xs text-muted">正在执行：{ev.action}</p>
  if (ev.type === 'switch') {
    return (
      <div className="flex items-center gap-2 text-xs text-warn">
        <span className="h-px flex-1 bg-warn/25" aria-hidden />
        <span className="font-mono">⇄ {ev.text}</span>
        <span className="h-px flex-1 bg-warn/25" aria-hidden />
      </div>
    )
  }
  if (ev.type === 'notice') {
    return <p className="pl-1 text-xs text-muted">{ev.text}</p>
  }
  if (ev.type === 'sources') {
    // 来源卡由工具账本确定性回显；等级描述来源范围，不能替代人工的经济解释核验。
    return (
      <div className="space-y-2 pl-1">
        <p className="text-xs font-medium text-muted">📎 证据来源卡片</p>
        <ul className="space-y-2">
          {ev.items.map((s) => (
            <li key={s.n} className="rounded-lg border border-line bg-panel2/45 px-3 py-2 text-xs">
              <a href={s.url} target="_blank" rel="noreferrer"
                className="font-medium text-brand underline-offset-2 hover:underline" title={s.url}>
                [{s.n}] {s.title || s.url}
              </a>
              <p className="mt-1 break-all text-xs text-muted">来源链接：{s.url}</p>
              <p className="mt-1 text-xs leading-relaxed text-ink/80">
                摘录：{s.excerpt || '检索结果未返回可核验摘录；请打开原链接核验。'}
              </p>
              <span className={`mt-1 inline-flex rounded border px-1.5 py-0.5 text-xs ${
                s.pdf_verified ? 'border-ok/35 bg-ok/8 text-ok' : 'border-warn/35 bg-warn/8 text-warn'}`}>
                {s.evidence_level || '来源链接（待核验）'}
              </span>
              {s.pdf_name && (
                <div className="mt-1.5 rounded border border-line/70 bg-bg/50 px-2 py-1 font-mono text-xs text-muted">
                  <div>{s.pdf_verified ? '[OK] 原始 PDF 已落盘并校验' : '⚠ PDF 尚未通过正文门禁'} · {s.pdf_name}</div>
                  {s.pdf_sha256 && <div title={s.pdf_sha256}>SHA256 {s.pdf_sha256.slice(0, 16)}…</div>}
                  {s.paper_id && <div>paper_id {s.paper_id}</div>}
                  {s.page_store_name && <div title={s.page_store_sha256 || ''}>[OK] 页级引文侧车 {s.page_store_name}</div>}
                  {s.rag_doc && <div>RAG 文章库 {s.rag_doc}</div>}
                </div>
              )}
            </li>
          ))}
        </ul>
      </div>
    )
  }
  if (ev.type === 'probe_report') {
    return <TruncationReport text={ev.text} model={model} />
  }
  if (ev.type === 'reply') {
    // reply 事件 = 本轮面向用户的回复文本(不入历史), 渲染为正文而非工具按钮
    return <p className="pl-1 whitespace-pre-wrap text-sm leading-relaxed text-ink/90">{ev.text}</p>
  }
  return (
    <div className="pl-1">
      <button type="button" onClick={() => setOpen((v) => !v)}
        className={`inline-flex items-center gap-1.5 whitespace-nowrap text-xs ${ev.ok ? 'text-muted hover:text-ink' : 'text-bad'}`}
        aria-expanded={open}>
        <span className="font-mono text-xs text-muted" title={ev.ts}>
          {formatEventTime(ev.ts)}
        </span>
        <ChevronRight size={12} className={`shrink-0 transition-transform ${open ? 'rotate-90' : ''}`} aria-hidden />
        <Wrench size={11} className={ev.ok ? 'shrink-0 text-brand' : 'shrink-0 text-bad'} aria-hidden />
        <span className="font-mono">{ev.action}</span>
        <span className="text-xs text-muted">({formatDuration(ev.dur_ms)})</span>
        {ev.action === 'mine_factor' && ev.mine_budget_limit != null && (
          <span className="text-xs text-muted" title="每个用户回合最多一次真实预筛">
            · 预筛额度 {ev.mine_budget_used ?? 0}/{ev.mine_budget_limit}
          </span>
        )}
        {!ev.ok && <span>· 失败</span>}
      </button>
      {open && (
        <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded border border-line bg-bg p-2 font-mono text-xs text-muted">
          {ev.preview}
        </pre>
      )}
    </div>
  )
}

/** 研究假设的输出合同。它是前端可见的检查单，同时由 CHAT_SYSTEM 强制模型遵守。 */
function HypothesisContractCard({ compact = false, onStart }: { compact?: boolean; onStart?: () => void }) {
  const steps = [
    '市场异常或经济机制', '可证伪假设', '可观测变量', '因子表达式',
    '已知失效场景', '所需验证口径', '证据来源与可信等级',
  ]
  return (
    <section className={`rounded-xl border border-brand-dim/45 bg-brand/5 ${compact ? 'max-w-2xl px-4 py-3' : 'px-4 py-3'}`}>
      <div className="flex items-start gap-2">
        <BookOpenText size={16} className="mt-0.5 shrink-0 text-brand" aria-hidden />
        <div>
          <h2 className="text-xs font-semibold text-ink">带证据的经济假设契约</h2>
          <p className="mt-0.5 text-xs leading-relaxed text-muted">
            AI 先检索来源，再按七步生成可证伪假设；摘要检索只算研究线索，不能当作因果证明。
          </p>
          <ol className="mt-2 grid gap-1 text-xs text-ink/85 grid-cols-4">
            {steps.map((step, index) => <li key={step} className="flex gap-1.5"><span className="font-mono text-brand">{index + 1}.</span>{step}</li>)}
          </ol>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {!compact && <p className="text-xs text-muted">来源卡将显示标题、链接、摘录与证据等级；没有直接证据时必须明确标出。</p>}
            {onStart && <button type="button" onClick={onStart}
              className="rounded border border-brand-dim bg-brand/10 px-2 py-1 text-xs text-brand transition-colors hover:bg-brand/20">
              生成带证据的经济假设
            </button>}
          </div>
        </div>
      </div>
    </section>
  )
}

/** 生命周期只读展示：任何 pending/blocked 状态都不会由前端自动执行或晋级。 */
function FactorLifecycleCard({ lifecycle }: { lifecycle: FactorLifecycle }) {
  const tone = (state: string) => state === 'complete' || state === 'ready'
    ? 'border-ok/35 bg-ok/5 text-ok' : state === 'blocked'
      ? 'border-bad/35 bg-bad/5 text-bad' : 'border-line bg-panel2 text-muted'
  const label = (state: string) => state === 'complete' ? '已留痕'
    : state === 'ready' ? '就绪' : state === 'blocked' ? '不可自动晋级' : '待执行'
  return (
    <section className="rounded-xl border border-line bg-panel/70 p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-start gap-2">
          <ShieldCheck size={16} className="mt-0.5 shrink-0 text-brand" aria-hidden />
          <div>
            <h2 className="text-xs font-semibold text-ink">因子生命周期与重复提示</h2>
            <p className="mt-0.5 text-xs text-muted">来自历史台账和报告快照；页面不会自动预筛、确认或接入组合。</p>
          </div>
        </div>
        {lifecycle.ast_hash && <span className="font-mono text-xs text-muted">canonical hash · {lifecycle.ast_hash}</span>}
      </div>
      {lifecycle.error && <p className="mt-2 text-xs text-bad">{lifecycle.error}</p>}
      <pre className="mt-3 max-h-20 overflow-auto whitespace-pre-wrap break-all rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-ink/85">
        {lifecycle.canonical || lifecycle.expression}
      </pre>
      {lifecycle.semantic_identity && (
        <div className="mt-2 grid gap-1.5 text-xs grid-cols-3">
          <div className="rounded border border-line bg-bg/40 px-2 py-1.5"><span className="text-muted">AST 精确</span><div className="font-mono text-ink/80">{lifecycle.semantic_identity.exact_hash.slice(0, 12)}</div></div>
          <div className="rounded border border-line bg-bg/40 px-2 py-1.5"><span className="text-muted">代数规范</span><div className="font-mono text-ink/80">{lifecycle.semantic_identity.algebraic_hash.slice(0, 12)}</div></div>
          <div className="rounded border border-line bg-bg/40 px-2 py-1.5"><span className="text-muted">排序语义 · 方向 {lifecycle.semantic_identity.rank_semantic_orientation > 0 ? '+' : '−'}</span><div className="font-mono text-ink/80">{lifecycle.semantic_identity.rank_semantic_hash.slice(0, 12)}</div></div>
        </div>
      )}
      <div className="mt-2"><EvidenceGradeBadge grade={lifecycle.evidence_grade} /></div>
      <div className="mt-3 grid gap-2 grid-cols-2 xl:grid-cols-4">
        {lifecycle.stages.map((stage) => (
          <div key={stage.label} className={`rounded-lg border px-3 py-2 ${tone(stage.state)}`}>
            <div className="flex items-center justify-between gap-2"><span className="text-xs font-medium">{stage.label}</span><span className="text-xs">{label(stage.state)}</span></div>
            <p className="mt-1 line-clamp-3 text-xs leading-relaxed text-muted">{stage.detail}</p>
            {stage.runId && <p className="mt-1 font-mono text-xs text-muted">{stage.runId}</p>}
          </div>
        ))}
      </div>
      <div className="mt-3 grid gap-3 grid-cols-3">
        <div className="rounded-lg border border-line bg-bg/40 p-3">
          <div className="text-xs font-medium text-ink">AST 精确等价</div>
          {lifecycle.matches.length === 0 ? <p className="mt-1 text-xs text-muted">尚无相同规范化表达式的运行记录。</p> : (
            <ul className="mt-1 space-y-1 text-xs text-muted">{lifecycle.matches.map((row) => <li key={row.runId}><span className="font-mono text-brand">{row.kind}</span> · {row.status} · {row.reason || row.finishedAt}</li>)}</ul>
          )}
        </div>
        <div className="rounded-lg border border-line bg-bg/40 p-3">
          <div className="text-xs font-medium text-ink">代数与排序等价</div>
          {!lifecycle.semantic_matches?.length ? <p className="mt-1 text-xs text-muted">未发现更强规范化下的历史重复。</p> : (
            <ul className="mt-1 space-y-1 text-xs text-muted">{lifecycle.semantic_matches.map((row) => <li key={`${row.runId}-${row.layer}`}><span className="font-mono text-brand">{row.layer === 'algebraic' ? '代数' : '排序'}</span> · 方向 {row.orientation > 0 ? '同向' : '反向'} · {row.name || row.runId}</li>)}</ul>
          )}
          {lifecycle.behavior_policy && <p className="mt-2 border-t border-line pt-2 text-xs leading-relaxed text-muted">行为层：需固定 mine 样本比较输出、排名、Top-K 与缺失模式；{lifecycle.behavior_policy.claim_boundary}</p>}
        </div>
        <div className="rounded-lg border border-line bg-bg/40 p-3">
          <div className="text-xs font-medium text-ink">结构近邻（仅提示）</div>
          {lifecycle.similar.length === 0 ? <p className="mt-1 text-xs text-muted">未发现相似度 ≥ 0.35 的其他历史公式。</p> : (
            <ul className="mt-1 space-y-1 text-xs text-muted">{lifecycle.similar.map((row) => <li key={row.runId}><span className="font-mono text-brand">{(row.similarity * 100).toFixed(0)}%</span> · {row.name || row.runId} · {row.status}</li>)}</ul>
          )}
        </div>
      </div>
    </section>
  )
}

function nowTs(): string {
  const d = new Date()
  const q = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${q(d.getMonth() + 1)}-${q(d.getDate())} ` +
    `${q(d.getHours())}:${q(d.getMinutes())}:${q(d.getSeconds())}` +
    `.${String(d.getMilliseconds()).padStart(3, '0')}`
}

/** 从任意时间字符串稳健提取 HH:MM:SS(兼容有无毫秒/ISO 分隔符)。 */
function formatEventTime(ts: string): string {
  const m = String(ts ?? '').match(/(\d{2}):(\d{2}):(\d{2})/)
  return m ? `${m[1]}:${m[2]}:${m[3]}` : ''
}

/** 工具耗时格式化: 毫秒 → 可读时分秒结构(<1s 毫秒; <60s 秒; <3600s 分秒; 否则时分秒)。 */
function formatDuration(ms: number): string { return secondsDuration(ms) }

/** 归一化时间用于排序: 去掉毫秒, 统一为 "YYYY-MM-DD HH:MM:SS"。 */
function sortKey(ts: string): string {
  return String(ts ?? '').split('.')[0].replace('T', ' ')
}
