import { useGenerationModels } from '../lib/generationModels'
import { afterCommit } from '../lib/afterCommit'
import { characterCount, MAX_ATTACHMENT_CHARS, takeText } from '../lib/attachmentText'
import { ChatInspection } from '../components/ChatInspection'
import { ResearchSubagents, type ChildRole } from '../components/ResearchSubagents'

import {ObservationLinks} from '../components/ObservationLinks'
import '../styles/research-reading.css'
import { streamConnected, subscribeWorkspace } from '../lib/workspaceEvents'
// AI 对话页(主页面) — ZCode/Hermes 式首页: 时间问好 + 附件 + 居中大输入框 + 快捷chips
// 双因子模式: 「AI 生成因子」(对话产出候选→送实验室) / 「我自己写因子」(三字段直送)
// 正文使用本轮独立的只读流。快照负责正式回答、工具回执及断线兜底。
import { ArrowUpRight, MessageSquare, BookOpenText, Bot, Check, ChevronRight, CircleUser, FileCode2, FlaskConical, FolderPlus, Info, Loader2, Paperclip, Pencil, Send, Settings2, ShieldCheck, Square, Trash2, Wrench, X } from 'lucide-react'
import { useCallback, useLayoutEffect, useEffect, useMemo, useRef, useState } from 'react'
import type { FactorTurnOptions, ObservationRef, ChatProgressRecord, ChatEvent, ChatGroupRow, ChatMessage, ChatSnapshot, ChatSessionRow, FactorEvidenceGrade, FactorLifecycle } from '../lib/api'
import { api } from '../lib/api'
import { sortSessions, activityLabel, shouldSendOnEnter, ATTACHMENT_ACCEPT } from '../lib/chatExperience'
import { LoadingBlock } from '../components/LoadingBlock'
import { extractExpression, extractExpressions, resolveChatModel } from '../lib/chatExpression'
import { useWorkspace } from '../state'
import { ApiSettingsModal } from '../components/ApiSettingsModal'
import { secondsDuration } from '../lib/duration'
import { ChatProgress, ToolReceiptDetails } from '../components/ChatProgress'
import { StrategyScope, StrategyEvidence } from '../components/StrategyScope'
import { emptyStrategyDraft } from '../lib/strategyTask'
import { lastQuestion } from '../lib/chatMessages'
import { ChatActions } from '../components/ChatActions'
import { LiveChatReply } from '../components/LiveChatReply'
import { ChatWorkflow } from '../components/ChatWorkflow'
import { initialPrescreen, PrescreenDialog } from '../components/PrescreenDialog'
import ChatMemoryPanel from '../components/ChatMemoryPanel'
import type { ChatWorkflowState, PrescreenForm, WorkflowAction } from '../lib/api'
import { ChatChart } from '../components/ChatChart'
import { AssistantAnswer } from '../components/AssistantAnswer'
import { AnnotatedMessage } from '../components/AnnotatedMessage'
import type { ChatNote, NoteAnchor } from '../lib/api'
import { replyContexts } from '../lib/answerPresentation'
import type { AnswerSource } from '../lib/answerPresentation'
import { TruncationReport } from '../components/TruncationReport'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'
import { Btn, Panel } from '../components/ui'

const SID_KEY = 'certalpha_chat_sid'
const DRAFT_KEY='certalpha_observation_draft_'
function restoreDraft(owner:string):{text:string;refs:ObservationRef[]} {
  try {const d=JSON.parse(localStorage.getItem(DRAFT_KEY+owner)||'null')
    if(d && typeof d.text==='string' && Array.isArray(d.refs)) return d
  } catch { /* no stored draft */ }
  return {text:'',refs:[]}
}
function freshDraft(){const id='draft_'+crypto.randomUUID();sessionStorage.setItem(DRAFT_KEY,id);return id}
const COLLAPSED_GROUPS_KEY = 'certalpha_chat_collapsed_groups_v1'
const UNGROUPED_KEY = '__ungrouped__'
const MAX_ATTACH = 4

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
  | { kind: 'batch'; rows: { id: string; label: string }[] }

export function ChatPage() {
  const { pendingChatPrompt, setPendingChatPrompt } = useWorkspace()
  const [showSessions, setShowSessions] = useState(false)
  const [sessionId, setSessionId] = useState(() =>
    {
      const linked = new URLSearchParams(location.search).get('sessionId')
      if (linked && /^chat_[a-zA-Z0-9_-]{1,100}$/.test(linked)) return linked
      try { return localStorage.getItem(SID_KEY) ?? '' } catch { return '' }
    })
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
  const [batchMode, setBatchMode] = useState(false)
  const [checkedChats, setCheckedChats] = useState<Set<string>>(new Set())
  const [batchResult, setBatchResult] = useState('')
  const [batchProgress, setBatchProgress] = useState(0)
  // 删除会话时分别控制派生数据: 默认三者一起删, 用户可保留摘要/长期记忆
  const [deleteScopes, setDeleteScopes] = useState({ summaries: true, memory: true })
  const [memoryOpen, setMemoryOpen] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [customModel, setCustomModel] = useState('')
  const [pickerOpen, setPickerOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const models = useGenerationModels()
  const [switching, setSwitching] = useState(false)
  const [mode, setMode] = useState<ChatMode>('ai')
  const [advancedChild, setAdvancedChild] = useState<ChildRole | null>(null)
  const composerRef = useRef<HTMLTextAreaElement>(null)
  const [composerOpen, setComposerOpen] = useState(true)
  const [developDraft, setDevelopDraft] = useState(false)
  const [factorOptions, setFactorOptions] = useState<FactorTurnOptions>({operation:'explain',dataSource:'csmar',universe:'hs300'})
  const [child, setChild] = useState<ChildRole | null>(null)
  const [draftRef,setDraftRef]=useState(()=>sessionStorage.getItem(DRAFT_KEY)||freshDraft())
  const [observations,setObservations]=useState<ObservationRef[]>(()=>restoreDraft(sessionId||draftRef).refs)
  const [manual, setManual] = useState({ name: '', expression: '', family: 'reversal', mechanism: '' })
  const [input,setInput]=useState(()=>restoreDraft(sessionId||draftRef).text)
  const strategyMode = Boolean(snap?.strategyTask)
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [sending, setSending] = useState(false)
  useEffect(()=>{if(sending)return;try {const k=DRAFT_KEY+(sessionId||draftRef); if(input||observations.length)localStorage.setItem(k,JSON.stringify({text:input,refs:observations}));else localStorage.removeItem(k)}catch{/* quota or disabled storage */}},[input,observations,draftRef,sessionId,sending])
  const [workflowBusy, setWorkflowBusy] = useState(false)
  const [prescreen, setPrescreen] = useState<{ form: PrescreenForm; base?: ChatWorkflowState; review?: ChatWorkflowState } | null>(null)
  const [planError, setPlanError] = useState('')
  const workflowBusyRef = useRef(false)
  const activeSessionRef = useRef(sessionId)
  useLayoutEffect(() => { activeSessionRef.current = sessionId }, [sessionId])
  const [stopping, setStopping] = useState(false)
  const stoppingRef = useRef(false)
  const [pendingMessageTs, setPendingMessageTs] = useState('')
  const sendingRef = useRef(false)
  const sendEpochRef = useRef(0)
  const [readingAttachments, setReadingAttachments] = useState(false)
  const readingAttachmentsRef = useRef<AbortController | null>(null)
  const [readProgress, setReadProgress] = useState('')
  useEffect(() => () => readingAttachmentsRef.current?.abort(), [])
  const resetAttachments = () => {
    readingAttachmentsRef.current?.abort()
    reqRidRef.current = null
    readingAttachmentsRef.current = null
    setReadingAttachments(false)
    setReadProgress('')
    setAttachments([])
  }
  const [sessionQuery, setSessionQuery] = useState('')
  const [searchRows, setSearchRows] = useState<ChatSessionRow[]>([])
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState('')
  const [searchedQuery, setSearchedQuery] = useState('')
  const [asOf, setAsOf] = useState('')
  const attachmentChars = attachments.reduce((sum, item) => sum + characterCount(item.text), 0)
  const attachmentsFull = attachments.length >= MAX_ATTACH || attachmentChars >= MAX_ATTACHMENT_CHARS

  const [err, setErr] = useState('')
  const [pendingModel, setPendingModel] = useState('')
  const [lifecycle, setLifecycle] = useState<FactorLifecycle | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const transcriptRef = useRef<HTMLDivElement>(null)
  const modelRequestRef = useRef(0)
  const pollFailRef = useRef(0)                       // §6.3 轮询连续失败计数
  const reqRidRef = useRef<{ rid: string; msg: string } | null>(null)  // §6.3 请求编号

  const refreshTurn = useRef<(() => void) | null>(null)
  const finishTurn = useCallback(() => refreshTurn.current?.(), [])
  const running = snap?.status === 'running'
  const activeModel = snap?.followsDefault ? '' : snap?.override || snap?.taskModel || ''
  const explicitModel = pendingModel || activeModel
  const modelBusy = running || sending || switching
  const selectedModel = resolveChatModel(pendingModel, activeModel, models.current) || ''
  const hasConversation = (snap?.messages.length ?? 0) > 0 || (snap?.events.length ?? 0) > 0 || (snap?.progress?.length ?? 0) > 0 || running
  const candidateExpression = useMemo(() => {
    for (const message of [...(snap?.messages ?? [])].reverse()) {
      const expression = extractExpression(message.text)
      if (expression) return expression
    }
    return ''
  }, [snap?.messages])

  const listEpoch = useRef(0)
  const loadSessions = () => {
    const request = ++listEpoch.current
    api.chatSessions().then((d) => {
      if (request !== listEpoch.current) return
      if (!Array.isArray(d.sessions) || (d.groups != null && !Array.isArray(d.groups))) throw Error('会话列表格式不完整')
      setSessions(d.sessions)
      setGroups(d.groups ?? [])
      setSessionsState('ready')
      setErr(previous => previous.startsWith('会话列表加载失败') ? '' : previous)
    }).catch((e) => { if (request !== listEpoch.current) return; setSessionsState('error'); setErr(`会话列表加载失败：${String((e as Error).message ?? e)}`) })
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
  const visibleSessions = useMemo(() => sortSessions(sessionQuery.trim()
    ? (isSearching || searchError ? [] : searchRows) : sessions, sessionSort),
    [sessionQuery, isSearching, searchError, searchRows, sessions, sessionSort])
  const sessionSections = useMemo(() => [
    { name: '', rows: visibleSessions.filter((s) => !s.group) },
    ...groups.map((g) => ({ name: g.name, rows: visibleSessions.filter((s) => s.group === g.name) })),
  ].filter(section => !sessionQuery.trim() || section.rows.length > 0), [visibleSessions, groups, sessionQuery])

  const groupKey = (name: string) => name || UNGROUPED_KEY
  const eligibleChats = sessionSections
    .filter(g => sessionQuery.trim() || !collapsedGroups.has(groupKey(g.name)))
    .flatMap(g => g.rows).filter(s => s.status !== 'running' && !(s.id === sessionId && (running || sending)))
  const selectedChats = eligibleChats.filter(s => checkedChats.has(s.id))
  const toggleChat = (id: string) => setCheckedChats(current => {
    const next = new Set(current)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })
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
    // A send acknowledgement already includes a snapshot. Don't fetch a
    // second copy or let an older poll replace it.
    if (sending) return
    loadSessions()
    if (!sessionId) return
    let alive = true
    let pending = false
    let refreshQueued = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const current = snap?.id === sessionId && snapshotState === 'ready' ? snap : null
    let lastRevision = current?.revision
    const schedule = () => {
      clearTimeout(timer)
      timer = setTimeout(tick, streamConnected() ? 30_000 : 1200)
    }
    const tick = async () => {
      if (!alive || sendingRef.current) return
      if (pending) { refreshQueued = true; return }
      pending = true
      clearTimeout(timer)
      const epoch = sendEpochRef.current
      try {
        const s = await api.chatSnapshot(sessionId)
        if (s.id !== sessionId || !Array.isArray(s.messages) || !Array.isArray(s.events)) throw new Error('会话响应身份不一致')
        if (!alive || activeSessionRef.current !== sessionId || sendingRef.current || epoch !== sendEpochRef.current) return
        if (!s.revision || lastRevision !== s.revision) setSnap(s)
        lastRevision = s.revision
        setSnapshotState('ready')
        pollFailRef.current = 0
        setErr(cur => cur.startsWith('连接中断') ? '' : cur)
        if (s.status === 'running') schedule()
        else refreshQueued = false
      } catch {
        if (!alive || activeSessionRef.current !== sessionId || epoch !== sendEpochRef.current) return
        refreshQueued = false
        setSnapshotState('error')
        pollFailRef.current += 1
        timer = setTimeout(tick, Math.min(1000 * 2 ** Math.min(pollFailRef.current, 3), 8000))
        if (pollFailRef.current >= 3) setErr('连接中断，正在恢复这条对话。服务端任务可能仍在运行。')
      } finally {
        pending = false
        if (alive && refreshQueued) { refreshQueued = false; void tick() }
      }
    }
    refreshTurn.current = () => { void tick() }
    const unsubscribe = subscribeWorkspace(pulse => {
      const row = pulse.chats.find(chat => chat.id === sessionId)
      if (row && row.revision !== lastRevision && !pending) void tick()
    })
    if (!current || !current.revision) void tick()
    else if (current.status === 'running') schedule()
    return () => { alive = false; refreshTurn.current = null; unsubscribe(); clearTimeout(timer) }
  }, [sessionId, running, sending, snapshotRetry]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    // Only move the message list. Scrolling its ancestors can push the history toolbar off screen.
    const list = transcriptRef.current
    if (list) list.scrollTo({ top: list.scrollHeight, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
  }, [snap?.messages.length, snap?.events.length])

  useEffect(() => afterCommit(() => {
    if (!candidateExpression) { setLifecycle(null); return }
    let alive = true
    api.factorLifecycle(candidateExpression).then((data) => {
      if (alive) setLifecycle(data)
    }).catch(() => { if (alive) setLifecycle(null) })
    return () => { alive = false }
  }), [candidateExpression])

  const addFiles = async (files: FileList | null) => {
    if (!files?.length || readingAttachmentsRef.current || sendingRef.current) return
    const selected = Array.from(files)
    if (fileRef.current) fileRef.current.value = ''
    if (asOf || snap?.pit_as_of || child || strategyMode) {
      setErr('请在未指定历史时点的普通研究对话中添加附件。')
      return
    }
    const controller = new AbortController()
    const { signal } = controller
    readingAttachmentsRef.current = controller
    setReadingAttachments(true)
    setErr('')
    const next: Attachment[] = []
    const notices: string[] = []
    let remaining = MAX_ATTACHMENT_CHARS - attachmentChars
    try {
      for (const f of selected) {
        if (signal.aborted) return
        if (attachments.length + next.length >= MAX_ATTACH || remaining <= 0) {
          notices.push('附件已达上限，后续文件未添加。')
          break
        }
        const name = f.name.toLowerCase()
        if (!ATTACHMENT_ACCEPT.split(',').some(ext => name.endsWith(ext))) {
          notices.push('不支持的附件格式：' + f.name + '。请选择 PDF、TXT、MD、CSV、JSON 或 LOG。')
          continue
        }
        let text: string
        let originalChars: number
        setReadProgress('')
        try {
          if (name.endsWith('.pdf')) {
            const { readPdfAttachment } = await import('../lib/pdfAttachment')
            if (signal.aborted) return
            const pdf = await readPdfAttachment(f, remaining, signal, (page, total) => {
              if (!signal.aborted) setReadProgress('正在读取 PDF 第 ' + page + ' / ' + total + ' 页')
            })
            text = pdf.text
            originalChars = pdf.originalChars
            if (pdf.emptyPages) notices.push(f.name + ' 有 ' + pdf.emptyPages + ' 页未提取到文字，扫描页需先做 OCR。')
          } else {
            const raw = await f.text()
            text = takeText(raw, remaining)
            originalChars = characterCount(raw)
          }
        } catch (e) {
          const detail = e instanceof Error && (e.message.includes('PDF') || e.message.includes('文字'))
            ? e.message : '请检查文件后重新添加。'
          notices.push('无法读取附件 ' + f.name + '。' + detail)
          continue
        }
        const sent = characterCount(text)
        const truncated = originalChars > sent
        next.push({ name: f.name, text, originalChars, truncated })
        remaining -= sent
        if (truncated) notices.push(`附件已截断：${f.name} 发送 ${sent.toLocaleString()} / ${originalChars.toLocaleString()} 字符`)
      }
      if (!signal.aborted) {
        setAttachments(prev => [...prev, ...next])
        setErr(notices.join(' '))
      }
    } finally {
      if (readingAttachmentsRef.current === controller) {
        readingAttachmentsRef.current = null
        setReadingAttachments(false)
        setReadProgress('')
      }
    }
  }

  const send = async (text?: string, regenerate = false, approvedContinuation = false, factorAction?: {message:ChatMessage; latest:boolean}, continuation?:FactorTurnOptions) => {
    if (workflowBusyRef.current && !approvedContinuation) return
    const typed = (text ?? input).trim()
    const msg = typed || (!regenerate && attachments.length ? '请阅读本轮附件，概括主要内容，并说明可见内容的范围。' : '')
    if (!msg || switching || sendingRef.current || readingAttachmentsRef.current || running) return
    const priorUser = factorAction?.message ?? [...(snap?.messages ?? [])].reverse().find(m => m.role === 'user')
    const role = regenerate ? (text === priorUser?.text && !approvedContinuation ? priorUser?.childRole : undefined) : (continuation ? 'factor-iteration' : child ?? undefined)
    const original = priorUser?.factorTurn
    const latestOptions: FactorTurnOptions = {operation:original?.operation ?? 'explain',
      dataSource:original?.dataSource ?? 'csmar', universe:original?.universe ?? 'hs300', feedbackRunId:original?.feedbackRunId}
    const mainOperation = !role && !asOf && !snap?.pit_as_of && !strategyMode && !snap?.strategyTask &&
      (regenerate ? !approvedContinuation && priorUser?.text === msg && priorUser.mainOperation === 'revise' : developDraft)
      ? 'revise' : undefined
    const factorTurn = role !== 'factor-iteration' ? undefined : regenerate
      ? (factorAction?.latest ? latestOptions : priorUser?.id ? {replayMessageId:priorUser.id} : undefined) : continuation ?? factorOptions
    if (role && (asOf || snap?.pit_as_of || strategyMode || snap?.strategyTask || (!regenerate && attachments.length))) {
      setErr('请在普通研究对话中使用子智能体，并先移除附件或退出子智能体。'); return
    }
    let submittedRefs = observations
    if (regenerate && !factorAction?.latest) {
      submittedRefs = role === 'factor-iteration' ? [] : (text === priorUser?.text ? priorUser?.observationRefs ?? [] : [])
    }
    if(submittedRefs.length && (asOf || snap?.pit_as_of || strategyMode || snap?.strategyTask)){setErr('当前主线时点或策略范围不接受问股观察');return}
    const strategyTask = snap?.strategyTask?.parameters
    sendingRef.current = true
    sendEpochRef.current += 1
    const submittedTs = nowTs()
    setPendingMessageTs(submittedTs)
    setSending(true)
    setErr('')
    // ── PIT 时点约束模式：客户端前置拒绝 ────────────────────────────
    // asOf 置入时附件内容可能含未来资料，前端立即拦截，不让请求到达服务端
    if ((asOf || snap?.pit_as_of) && !regenerate && attachments.length) {
      sendingRef.current = false
      setPendingMessageTs('')
      setSending(false)
      setErr('[PIT 附件拒绝] 历史时点模式下不接受未核验时点的附件：附件内容可能包含未来资料。请移除附件，或清除时点后重试。粘贴的正文同样不构成该时点的历史证据。')
      return
    }
    const attached = !regenerate && attachments.length > 0
    const prevSnap = snap        // §6.3 失败回滚用: 发送前的会话快照
    if (!regenerate) { setInput(''); setAttachments([]) }
    setSnap((prev) => ({
      id: prev?.id ?? 'pending', status: 'running', created: prev?.created ?? '',
      model: prev?.model ?? '', override: prev?.override ?? '', taskModel: prev?.taskModel, followsDefault: prev?.followsDefault,
      messages: [...(prev?.messages ?? []),
        { role: 'user', childRole: role, text: msg + (attached ? `\n\n📎 已附加 ${attachments.length} 个附件` : ''), ts: submittedTs }],
      events: [], progress: prev?.progress, workflow: prev?.workflow, strategyTask: prev?.strategyTask,
    }))
    try {
      // Explicit choice, existing session, then provider default; never list order.
      const effective = explicitModel ? selectedModel || undefined : undefined
      // §6.3 requestId: 同文本重试复用编号 —— 服务端命中缓存直接回放, 不重复执行
      const requestKey = JSON.stringify([sessionId, msg, effective, role, factorTurn, mainOperation, strategyTask, asOf, submittedRefs, regenerate ? [] : attachments])
      const rid = reqRidRef.current?.msg === requestKey
        ? reqRidRef.current.rid
        : crypto.randomUUID()
      reqRidRef.current = { rid, msg: requestKey }
      // §6.3 attachments 作为独立字段发送，PIT 模式下前后端均拒绝
      const s = await api.chatSend(sessionId, msg, effective, rid, strategyTask, asOf ? asOf + 'T00:00:00+08:00' : undefined,
        !regenerate && attachments.length ? attachments : undefined, submittedRefs, sessionId || draftRef, role, factorTurn, mainOperation)
      if (!regenerate && role === 'factor-iteration') setFactorOptions(v=>({dataSource:v.dataSource,universe:v.universe,operation:'explain'}))
      if (!regenerate) {setObservations([]);localStorage.removeItem(DRAFT_KEY+(sessionId||draftRef))}
      setDevelopDraft(false)
      reqRidRef.current = null
      setSessionId(s.id)
      persistSession(s.id)
      setSnap(s)
      setSnapshotState('ready')
      setPendingModel('')
    } catch (e) {
      // §6.3 发送失败: 退出假"运行中"、回滚乐观消息、保留输入与附件草稿
      setSnap(prevSnap ? { ...prevSnap, status: 'error' } : null)
      if (!regenerate) {
        setInput((cur) => (cur || typed))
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
      if (activeSessionRef.current === sessionId && s.id === sessionId) setSnap(s)
      loadSessions()
    } catch (e) {
      if (activeSessionRef.current === sessionId) setErr(String((e as Error).message ?? e))
    } finally {
      stoppingRef.current = false
      setStopping(false)
    }
  }

  // 点击优化意见 → 打开 AI 对话页自动发送 pendingChatPrompt
  useEffect(() => afterCommit(() => {
    if (pendingChatPrompt && !sending) {
      const p = pendingChatPrompt
      setPendingChatPrompt(null)
      if (typeof p !== 'string') {
        setChild('factor-iteration')
        setDevelopDraft(false)
        setFactorOptions(p)
        composeDraft('相对父版本，这次修改验证了什么？')
        if (!running && !attachments.length && !readingAttachments && !workflowBusy && !asOf && !snap?.pit_as_of && !strategyMode && !snap?.strategyTask) {
          void send('相对父版本，这次修改验证了什么？',false,false,undefined,p)
        } else composerRef.current?.focus()
        return
      }
      setInput(p)
      // 用 setTimeout 等 send 函数和 input state 都就绪
      setTimeout(() => send(p), 100)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [pendingChatPrompt])

  const switchModel = async (model: string) => {
    if (modelBusy) return
    setPickerOpen(false)
    setErr('')
    if (!sessionId) { setPendingModel(model); return }
    setSwitching(true)
    const request = ++modelRequestRef.current
    sendEpochRef.current += 1
    try {
      const s = await api.chatSetModel(sessionId, model)
      if (request === modelRequestRef.current && activeSessionRef.current === sessionId && s.id === sessionId) {
        setPendingModel('')
        setSnap(s)
      }
      loadSessions()
    } catch (e) {
      if (activeSessionRef.current === sessionId) setErr(String((e as Error).message ?? e))
    } finally {
      if (request === modelRequestRef.current) setSwitching(false)
    }
  }

  const newChat = () => {
    if (sendingRef.current) return
    setComposerOpen(true)
    persistSession('')
    setSessionId('')
    setChild(null)
    setDevelopDraft(false)
    setFactorOptions({operation:'explain',dataSource:'csmar',universe:'hs300'})
    setAdvancedChild(null)
    setDraftRef(freshDraft())
    setSnapshotState('ready')
    setSnap(null)
    setErr('')
    setInput('')
    setObservations([])
    resetAttachments()
    setPendingModel('')
    setPickerOpen(false)
  }

  function persistSession(id: string) {
    try {
      if (id) localStorage.setItem(SID_KEY, id)
      else localStorage.removeItem(SID_KEY)
    } catch {
      setErr('浏览器无法保存会话，刷新后请从历史对话重新打开。')
    }
  }

  const openSession = (sid: string) => {
    if (sendingRef.current) return
    setShowSessions(false)
    if (sid === sessionId) return
    resetAttachments()
    setComposerOpen(true)
    setChild(null)
    setDevelopDraft(false)
    setFactorOptions({operation:'explain',dataSource:'csmar',universe:'hs300'})
    setAdvancedChild(null)
    setDraftRef(freshDraft())
    setSnapshotState('loading')
    const d=restoreDraft(sid)
    setObservations(d.refs)
    setInput(d.text)
    setErr('')
    pollFailRef.current = 0
    setSnap(null)
    setPendingModel('')
    setPickerOpen(false)
    setSessionId(sid)
    persistSession(sid)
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

  const jumpToMessage = (messageId: string) => {
    setMemoryOpen(false)
    requestAnimationFrame(() => {
      const el = document.getElementById(`msg-${messageId}`)
      if (el) el.scrollIntoView({ block: 'center', behavior: 'smooth' })
      else setErr(`未在当前对话找到消息 ${messageId}，可能已被删除或不在本会话`)
    })
  }

  const confirmDelete = async () => {
    if (!deleteTarget || deleting) return
    setDeleting(true)
    setErr('')
    try {
      if (deleteTarget.kind === 'batch') {
        const removed = new Set<string>()
        const failed = new Map<string, string>()
        setBatchProgress(0)
        for (const [i, row] of deleteTarget.rows.entries()) {
          try {
            await api.chatDelete(row.id, { dropSummaries: deleteScopes.summaries, dropMemory: deleteScopes.memory })
            removed.add(row.id)
          } catch (e) {
            failed.set(row.id, row.label + '（' + String((e as Error).message ?? e) + '）')
          }
          setBatchProgress(i + 1)
        }
        for (const id of removed) localStorage.removeItem(DRAFT_KEY + id)
        if (removed.has(activeSessionRef.current)) newChat()
        setSessions(prev => prev.filter(s => !removed.has(s.id)))
        setSearchRows(prev => prev.filter(s => !removed.has(s.id)))
        setCheckedChats(new Set(failed.keys()))
        setBatchMode(failed.size > 0)
        setBatchResult(`已删除 ${removed.size} 条对话。` + (failed.size ? `未完成 ${failed.size} 条：${[...failed.values()].join('、')}` : ''))
      } else if (deleteTarget.kind === 'session') {
        await api.chatDelete(deleteTarget.id, {
          dropSummaries: deleteScopes.summaries, dropMemory: deleteScopes.memory,
        })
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
      setErr(`${deleteTarget.kind === 'group' ? '删除分组' : '删除对话'}失败：${String((e as Error).message ?? e)}`)
    } finally {
      setDeleting(false)
    }
  }

  const workflowAction = async (action: WorkflowAction, reviewed?: ChatWorkflowState) => {
    if (!sessionId || !snap?.workflow || running || sendingRef.current || workflowBusyRef.current) return
    const origin = sessionId
    workflowBusyRef.current = true
    setWorkflowBusy(true)
    setErr('')
    try {
      const target = reviewed ?? snap.workflow
      const next = await api.chatWorkflow(origin, action, target.plan_hash, target.version)
      setSnap(current => current?.id === origin ? next : current)
      if (activeSessionRef.current !== origin) return
      if (action === 'approve') {
        setPrescreen(null)
        await send('执行当前已批准计划，严格按步骤和冻结参数推进。', true, true)
      }
      if (action === 'revise') composeDraft('请根据以下修改意见重新生成计划：')
      if (action === 'new_task') setInput('')
    } catch (e) {
      const message = `工作流操作失败：${String((e as Error).message ?? e)}`
      if (reviewed) setPlanError(message)
      else setErr(message)
    } finally {
      workflowBusyRef.current = false
      setWorkflowBusy(false)
    }
  }

  function composeDraft(text: string) {
    setComposerOpen(true)
    setInput(text)
  }

  const sendToLab = (expression: string, name = '', mechanism = '', family = '') => {
    if (running || sendingRef.current || workflowBusyRef.current || readingAttachments) return
    if (asOf || snap?.pit_as_of || strategyMode || snap?.strategyTask) {
      setErr('请在普通研究会话中制定预筛计划。'); return
    }
    if (sessionId && (!snap?.workflow || snap.id !== sessionId)) {
      setErr('请等当前会话加载完成。'); return
    }
    if (snap?.workflow && !['explore','plan'].includes(snap.workflow.stage)) {
      setErr('已有批准的计划，请先在工作流卡片选择修改计划或开始下一任务。'); return
    }
    setPlanError('')
    setErr('')
    setPrescreen({form: initialPrescreen(expression, name, mechanism, family, snap?.messages ?? []), base: snap?.workflow})
  }

  async function preparePrescreen(form: PrescreenForm) {
    if (!prescreen || workflowBusyRef.current || sendingRef.current || running) return
    const origin = sessionId
    workflowBusyRef.current = true
    sendEpochRef.current += 1
    setWorkflowBusy(true)
    setPlanError('')
    try {
      const next = await api.preparePrescreen(origin, form, prescreen.base)
      if (activeSessionRef.current !== origin) return
      if (!next.workflow?.plan || next.workflow.stage !== 'plan' || (origin && next.id !== origin)) {
        throw Error('没有收到对应会话的待批准计划，请刷新核对')
      }
      setSessionId(next.id)
      persistSession(next.id)
      setSnapshotState('ready')
      setSnap(next)
      setPrescreen({form, base: next.workflow, review: next.workflow})
      loadSessions()
    } catch (e) {
      setPlanError(String((e as Error).message ?? e))
    } finally {
      workflowBusyRef.current = false
      setWorkflowBusy(false)
    }
  }

  // 对话生成完整回测代码: 用户命名 → 生成 → 存入策略库 → 回测进程页完整显示
  const genCodeFromExpr = async (expression: string) => {
    composeDraft(`请为 ${expression} 制定生成策略代码的计划，先确认名称和假设，批准后生成草稿，提交后保存策略。`)
  }

  const submitManual = () => {
    sendToLab(manual.expression.trim(), manual.name.trim(),
      manual.mechanism.trim(), manual.family)
  }

  const contexts = useMemo(() => replyContexts(snap?.messages ?? [], snap?.events ?? [], snap?.progress),
    [snap?.messages, snap?.events, snap?.progress])
  // 归并时间线(排序: 归一化 ts 去毫秒, 避免消息带 .123 而事件不带导致顺序错乱)
  const items = useMemo<Item[]>(() => [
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
  }), [snap?.messages, snap?.progress, snap?.events])

  function fillPrompt(text: string) {
    setMode('ai')
    composeDraft(text)
    requestAnimationFrame(() => composerRef.current?.focus())
  }

  // 模式 Tab + 附件(输入区复用)
  const ModeTabs = (
    <fieldset className="chat-mode-picker">
      <legend className="sr-only">因子输入方式</legend>
      {([['ai', 'AI 生成因子'], ['manual', '我自己写因子']] as const).map(([k, label]) => (
        <label key={k} className={`chat-mode-option ${mode === k ? 'is-selected' : ''}`}>
          <input className="sr-only" type="radio" name="chat-mode" value={k} checked={mode === k}
            onChange={() => { setMode(k); setErr('') }} />
          <span>{label}</span>
        </label>
      ))}
    </fieldset>
  )

  const InputArea = (
    <div className="chat-fields">
      {err && (/GET \/api\//.test(err)
        ? <div className="load-error" role="alert"><span>暂时无法读取研究服务，请检查服务连接后重试。</span><button type="button" onClick={loadSessions}>重新连接</button><details><summary>技术详情</summary><p className="break-all">{err}</p></details></div>
        : <p role="alert" className="text-xs text-bad">{err}</p>)}
      {mode === 'ai' ? (
        <>
          <div className="chat-options">
          {snap?.strategyTask ? <StrategyScope enabled setEnabled={() => {}} draft={emptyStrategyDraft()}
            setDraft={() => {}} locked fixed={snap.strategyTask.parameters} /> :
            <nav aria-label="研究子智能体" className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-muted">子智能体</span>
              {([['factor-iteration','因子迭代'],['stock-inquiry','问股票']] as const).map(([role,label]) =>
                <button type="button" key={role} aria-pressed={child === role} disabled={sending || readingAttachments || !!running || !!asOf || !!snap?.pit_as_of || strategyMode || attachments.length > 0}
                  onClick={() => {if (role === 'factor-iteration' && role !== child) {const prior=[...(snap?.messages??[])].reverse().find(m=>m.childRole===role && m.factorTurn)?.factorTurn; setFactorOptions({operation:'explain',dataSource:prior?.dataSource??'csmar',universe:prior?.universe??'hs300'})} setDevelopDraft(false); setChild(role); setErr(''); composerRef.current?.focus()}}
                  className={`rounded-full border px-3 py-1 focus-visible:outline-brand disabled:opacity-50 ${child === role ? 'border-brand bg-brand/10 text-brand' : 'border-line text-ink hover:border-brand'}`}>{label}</button>)}
              {child && <>
                <button type="button" disabled={sending || !!running} className="text-muted underline" onClick={() => setChild(null)}>返回普通对话</button>
                <button type="button" disabled={sending || !!running} aria-haspopup="dialog" className="text-muted underline" onClick={() => setAdvancedChild(child)}>更多工具</button>
              </>}
            </nav>}
          {!child && !strategyMode && !asOf && !snap?.pit_as_of && !snap?.strategyTask &&
            (!snap?.workflow || ['explore','plan'].includes(snap.workflow.stage)) &&
            <label className="chat-draft-permission"><input type="checkbox" checked={developDraft} disabled={sending || !!running}
              onChange={e=>setDevelopDraft(e.target.checked)}/> 本轮允许 Co-STEER 开发因子草稿</label>}
          </div>
          <ObservationLinks refs={observations} remove={sending ? undefined : id=>setObservations(xs=>xs.filter(x=>x.taskId!==id))}/>
          {child === 'factor-iteration' && factorOptions.feedbackRunId && <p className="text-xs">本轮引用子实验 {factorOptions.feedbackRunId}</p>}
          {child === 'factor-iteration' && <fieldset disabled={sending || !!running} className="flex flex-wrap gap-3 text-xs">
            <legend>因子迭代 · 本轮操作</legend>
            {(['explain','revise'] as const).map(op=><label key={op}><input type="radio" name="factor-operation" checked={factorOptions.operation===op} onChange={()=>setFactorOptions(v=>({...v,operation:op}))}/> {op==='explain'?'只解释':'修改草稿'}</label>)}
            <label>数据源 <select aria-label="数据源" value={factorOptions.dataSource} onChange={e=>setFactorOptions(v=>({...v,dataSource:e.target.value as FactorTurnOptions['dataSource'],universe:e.target.value==='static'?'hs300':v.universe}))}><option value="csmar">CSMAR</option><option value="static">本地静态</option></select></label>
            <label>股票池 <select aria-label="股票池" value={factorOptions.universe} onChange={e=>setFactorOptions(v=>({...v,universe:e.target.value as FactorTurnOptions['universe']}))}><option value="hs300">{factorOptions.dataSource==='static'?'沪深300静态快照':'沪深300'}</option>{factorOptions.dataSource==='csmar' && <><option value="zz1000">中证1000</option><option value="a500">中证A500</option><option value="all">全市场</option></>}</select></label>
          </fieldset>}
          {child && <p role="status" className="text-xs text-muted">{child === 'factor-iteration' ? '当前由因子迭代回答。只解释不会生成表达式。选择修改草稿后，可创建候选或修订同一股票池和数据源下的上一版。' : '当前由问股票回答。输入股票简称或六位代码，可继续追问走势、风险或基本面。'}</p>}
          {child === 'factor-iteration' && !factorOptions.feedbackRunId && factorOptions.dataSource === 'csmar' && factorOptions.universe === 'hs300' &&
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-muted">{factorOptions.operation === 'explain' ? '研究证据' : '新建可证伪假设'}</span>
              {(factorOptions.operation === 'explain'
                ? ['因子证据', '因子证据 增量', '因子证据 F01', '因子证据 ht08']
                : ['短期反转', '低波动', '成交量收缩', '振幅收缩']).map(item =>
                <button key={item} type="button" className="rounded-full border border-line px-3 py-1 hover:border-brand disabled:opacity-50"
                  disabled={sending || !!running || !!input.trim()}
                  onClick={() => {setInput(factorOptions.operation === 'explain' ? item : '约束生成 ' + item); composerRef.current?.focus()}}>
                  {item === '因子证据' ? '全部公式' : item === '因子证据 增量' ? '研报增量' : item === '短期反转' ? '短期反转（5、10 日）' : item.replace('因子证据 ', '')}
                </button>)}
            </div>}
          <textarea
            ref={composerRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (shouldSendOnEnter(e.key, e.shiftKey, e.nativeEvent.isComposing, e.keyCode)) { e.preventDefault(); send() }
            }}
            rows={2}
            disabled={sending}
            placeholder={attachments.length ? "输入问题，或直接发送让助手概括附件…" : child === "factor-iteration" ? "例如：把上一版反转因子的观察窗口缩短到 10 天" : child === "stock-inquiry" ? "例如：分析贵州茅台最近的走势和回撤" : "向 AI 研究助手提问…"}
            title="Enter 发送，Shift + Enter 换行"
            className="w-full resize-none rounded-lg border border-line bg-bg px-3 py-2 text-sm focus:border-brand"
            aria-label="对话输入框"
          />
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {attachments.map((a, i) => (
                <span key={i} className="inline-flex max-w-full items-center gap-1 rounded border border-line bg-panel2 px-2 py-0.5 text-xs text-muted">
                  <Paperclip size={13} aria-hidden /> <span className="truncate" title={a.name}>{a.name}</span>{a.truncated && <span className="text-warn" title={`原文 ${a.originalChars.toLocaleString()} 字符，仅发送 ${characterCount(a.text).toLocaleString()} 字符`}>（已截断）</span>}
                  <button type="button" disabled={readingAttachments} onClick={() => {reqRidRef.current = null; setAttachments((p) => p.filter((_, j) => j !== i)); setErr('')}}
                    className="text-muted hover:text-bad" aria-label={`移除附件 ${a.name}`}>
                    <X size={10} />
                  </button>
                </span>
              ))}
            </div>
          )}
          <div className="chat-composer-actions flex items-center gap-2 text-xs text-muted">
            <label htmlFor="chat-as-of" className="inline-flex items-center gap-1.5">
              历史时点<span className="chat-zone">（北京时间零点）</span>
              <input id="chat-as-of" type="date" value={asOf}
                onChange={(e) => { setAsOf(e.target.value); setErr('') }}
                disabled={sending || readingAttachments || attachments.length > 0 || !!child}
                title={attachments.length
                  ? '已添加附件时不能切换到历史时点模式；请先移除附件'
                  : '指定后仅检索该时点已可获得的资料；附件与粘贴文本均不作为该时点证据'}
                className="rounded border border-line bg-bg px-2 py-1 text-xs disabled:opacity-50"
                aria-label="历史时点(日期)" />
            </label>
            {asOf && (
              <>
                <span role="status" className="text-warn">
                  仅检索截至 {asOf} 北京时间 00:00 已可获得的资料。不接受附件，粘贴文本不构成该时点证据。
                </span>
                <button type="button" onClick={() => { setAsOf(''); setErr('') }}
                  className="rounded px-1 text-muted hover:text-bad">清除时点</button>
              </>
            )}
            <button type="button" onClick={() => fileRef.current?.click()}
              disabled={attachmentsFull || readingAttachments || sending || Boolean(asOf || snap?.pit_as_of) || !!child || strategyMode}
              aria-describedby="attachment-capacity"
              className="disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand"
              title={child || strategyMode ? '请在普通研究对话添加附件' : asOf || snap?.pit_as_of ? '历史时点模式下不接受附件' : '添加 PDF 或文本附件'} aria-label="添加附件">
              <Paperclip size={14} aria-hidden /> 附件
            </button>
            <details id="attachment-capacity">
              <summary><span role="status">{readingAttachments ? readProgress || '正在读取附件…' : attachments.length
                ? `附件 ${attachments.length}/${MAX_ATTACH} · ${attachmentChars.toLocaleString()}/${MAX_ATTACHMENT_CHARS.toLocaleString()} 字符${attachmentsFull ? '（已达上限）' : ''}`
                : <><Info className="hidden" size={15} aria-hidden /><span className="attachment-help-label">附件说明</span></>}</span></summary>
              <p>每条消息最多 {MAX_ATTACH} 个附件，共享 {MAX_ATTACHMENT_CHARS.toLocaleString()} 字符。单个附件可用满额度，超出部分按添加顺序截断。
                支持 PDF、TXT、MD、CSV、JSON、LOG。PDF 最大 64 MB，在浏览器本地提取文字，仅将提取的文字和文件名发送给本轮模型。扫描件请先做 OCR。</p>
            </details>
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
              disabled={running || sending || workflowBusy || readingAttachments}>
              <FlaskConical size={14} /> 制定预筛计划
            </Btn>
          </div>
        </>
      )}
    </div>
  )

  return (
    <div className={`chat-workspace ${showSessions ? 'sessions-open' : ''}`}>
      <div className="chat-tools">
        <button type="button" className="chat-history-toggle" aria-expanded={showSessions} aria-controls="chat-sessions" onClick={() => { setShowSessions(v => !v); setBatchMode(false); setCheckedChats(new Set()); setBatchResult('') }}><BookOpenText size={15} />{showSessions ? '收起历史对话' : '历史对话'}</button>
        <button type="button" className="chat-history-toggle ml-auto" disabled={sending} onClick={newChat}><Pencil size={14} />新建对话</button>
        {sessionId && <button type="button" className="chat-history-toggle" onClick={() => setMemoryOpen(true)}
          aria-haspopup="dialog" title="记忆与上下文">记忆与上下文</button>}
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
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
            <button type="button" aria-pressed={batchMode} className="rounded border border-line px-2 py-1"
              onClick={() => { setBatchMode(!batchMode); setDeleteScopes({summaries:true,memory:true}); setCheckedChats(new Set()); setBatchResult(''); setRenamingId('') }}>
              {batchMode ? '退出多选' : '批量删除'}
            </button>
            {batchMode && <>
              <button type="button" disabled={!eligibleChats.length} className="text-brand disabled:opacity-40"
                onClick={() => setCheckedChats(selectedChats.length === eligibleChats.length ? new Set() : new Set(eligibleChats.map(s => s.id)))}>
                {eligibleChats.length && selectedChats.length === eligibleChats.length ? '取消全选' : '全选可见对话'}
              </button>
              <button type="button" disabled={!selectedChats.length} className="rounded border border-line px-2 py-1 text-bad disabled:opacity-40"
                onClick={() => { setBatchProgress(0); setDeleteTarget({ kind:'batch',
                  rows:selectedChats.map(s => ({id:s.id, label:s.title || s.preview || '(空会话)'})) }) }}>
                删除所选（{selectedChats.length}）
              </button>
            </>}
          </div>
          {batchResult && <p role="status" className="mt-1 break-words text-xs text-muted">{batchResult}</p>}
          <label htmlFor="chat-search" className="mt-3 block text-xs text-muted">搜索历史对话</label>
          <div className="mt-1 flex gap-1">
            <input id="chat-search" type="search" value={sessionQuery} maxLength={200}
              onChange={e => { setSessionQuery(e.target.value); setCheckedChats(new Set()); setSearchError('') }}
              placeholder="标题、分组或消息内容"
              className="min-w-0 flex-1 rounded border border-line bg-bg px-2 py-1.5 text-xs" />
            {sessionQuery && <button type="button" aria-label="清除历史搜索" onClick={() => { setSessionQuery(''); setCheckedChats(new Set()) }} className="rounded px-1 text-muted"><X size={14} aria-hidden /></button>}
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
                  {batchMode ? (
                    <label className="flex min-w-0 items-center gap-2 text-xs font-medium">
                      <input type="checkbox" disabled={s.status === 'running' || (s.id === sessionId && (running || sending))}
                        checked={checkedChats.has(s.id) && s.status !== 'running' && !(s.id === sessionId && (running || sending))}
                        onChange={() => toggleChat(s.id)} />
                      <span className="truncate">{s.title || s.preview || '(空会话)'}</span>
                    </label>
                  ) : renamingId === s.id ? (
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
                          onClick={() => {
                            setDeleteScopes({ summaries: true, memory: true })
                            setDeleteTarget({ kind: 'session', id: s.id, label: s.title || s.preview || '(空会话)' })
                          }}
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
      <div className="chat-content-column">
      {sessionId && <ChatInspection key={sessionId+'|'+asOf} sessionId={sessionId} asOf={asOf}/>}
      {sessionId && !snap ? (
        <div className="chat-session-gate">
          {snapshotState === 'error' ? <div className="load-error" role="alert"><span>无法读取这条对话，历史内容尚未加载。</span><button type="button" onClick={() => { setSnapshotState('loading'); setSnapshotRetry(v => v + 1) }}>重新读取对话</button></div> : <LoadingBlock label="正在读取对话内容" />}
        </div>
      ) : !hasConversation ? (
        <div className="chat-welcome flex min-w-0 flex-col items-center justify-center gap-5 py-6 px-6">
          <div className="chat-introduction w-full max-w-3xl">
            <h1 className="text-2xl font-semibold text-ink">{sessionId ? '这条对话还没有消息' : '开始一项因子研究'}</h1>
            <p className="mt-2 text-sm text-muted">输入研究问题，或从下方选择一个起点。</p>
          </div>
          <div className="research-composer w-full max-w-3xl rounded-xl border border-line bg-panel p-5">
            <div className="chat-composer-header">
              {ModeTabs}
              <button type="button" onClick={() => setSettingsOpen(true)}
                className="rounded border border-line bg-panel2 px-2 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
                title="API 设置" aria-label="打开 API 设置">
                <Settings2 size={13} />
              </button>
            {mode === 'ai' && (
              <details className="chat-model-settings text-xs text-muted"><summary className="cursor-pointer py-1">模型设置 · {selectedModel || models.current || '配置默认模型'}</summary><div className="mt-2 flex flex-wrap items-center gap-2">
                <span>模型</span>
                <select value={explicitModel} disabled={modelBusy}
                  onChange={e => void switchModel(e.target.value)}
                  className="max-w-full rounded border border-line bg-bg px-2 py-1 font-mono text-xs"
                  aria-label="选择模型">
                  <option value="">跟随默认{models.current && ' · ' + models.current}</option>
                  {[...new Set([models.current, selectedModel, ...models.models].filter(Boolean))].map(m =>
                    <option key={m} value={m}>{m}{m === models.current ? '（默认）' : ''}</option>)}
                </select>
                <span>{new Set([models.current, ...models.models].filter(Boolean)).size} 个模型</span>
                <input maxLength={200} disabled={modelBusy} value={customModel} onChange={e => setCustomModel(e.target.value)}
                  placeholder="自定义模型 id" aria-label="自定义模型"
                  className="min-w-0 w-32 rounded border border-line bg-bg px-2 py-1 font-mono text-xs" />
                <button type="button" disabled={modelBusy || !customModel.trim()} onClick={() => {
                  void switchModel(customModel.trim()); setCustomModel('')
                }}>使用</button>
                {pendingModel && <span className="text-brand">将在下次发送时生效</span>}
              </div></details>
            )}
            </div>
            <div className="mt-2">
              {InputArea}
            </div>
          </div>
          <section className="research-shortcuts" aria-label="快捷动作">
          <div className="research-prompts" aria-label="研究起点">
            <button type="button" onClick={() => fillPrompt('请帮助我提出一个可证伪的因子研究假设，并说明所需数据与验证方法。')}><MessageSquare size={17} aria-hidden />提出经济假设<ArrowUpRight size={15} aria-hidden /><small>梳理经济机制与验证方法</small></button>
            <button type="button" onClick={() => fillPrompt('请帮助我检查以下因子公式的数据时点、方向和潜在失效场景：')}><FlaskConical size={17} aria-hidden />检查因子公式<ArrowUpRight size={15} aria-hidden /><small>核对数据时点和失效场景</small></button>
            <button type="button" onClick={() => fillPrompt('请分析我将提供的文献，区分原文证据、研究假设和需要进一步验证的结论。')}><BookOpenText size={17} aria-hidden />分析研究文献<ArrowUpRight size={15} aria-hidden /><small>区分原文证据与研究假设</small></button>
          </div>
          </section>
          <details className="w-full max-w-3xl text-xs leading-relaxed text-muted"><summary className="cursor-pointer">模型切换与知识库说明</summary><p className="mt-2">
            切换模型会保留对话记录，下一轮使用所选模型。生成过程中和任务重试时模型保持不变。
            精读概要自动落盘知识库，供因子生成检索线索；不会直接升级证据等级。
          </p></details>
          <details className="w-full max-w-3xl text-xs text-muted"><summary className="cursor-pointer">研究假设的七项要求</summary><div className="mt-3"><HypothesisContractCard compact onStart={() => setInput('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} /></div></details>
        </div>
      ) : (
        <Panel className="chat-thread flex min-h-0 min-w-0 flex-1 flex-col">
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
              <button type="button" disabled={modelBusy} onClick={() => setPickerOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 font-mono text-xs text-brand transition-colors hover:bg-brand/20"
                aria-haspopup="listbox" aria-expanded={pickerOpen}>
                <Bot size={12} /> {selectedModel || '选择模型'} ▾
              </button>
              {pickerOpen && !modelBusy && (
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
                    <button type="button" role="option" aria-selected={!explicitModel} onClick={() => void switchModel('')}
                      className="flex w-full items-center justify-between rounded px-3 py-2 text-left text-xs text-ink hover:bg-brand/10">
                      <span>跟随默认{models.current && ' · ' + models.current}</span>
                      {!explicitModel && <Check size={13} className="text-ok" />}
                    </button>
                    {models.models.length === 0 && (
                      <p className="px-3 py-3 text-xs text-muted">暂无发现的模型 — 可在下方直接输入任意模型 id</p>
                    )}
                    {[...new Set([models.current, explicitModel, ...models.models].filter(Boolean))].map((m) => (
                      <button key={m} type="button" role="option" aria-selected={m === explicitModel}
                        onClick={() => switchModel(m)}
                        className="flex w-full items-center justify-between rounded px-3 py-2 text-left font-mono text-xs text-ink transition-colors hover:bg-brand/10">
                        <span>{m}</span>
                        {m === explicitModel && <Check size={13} className="text-ok" />}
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

          <div ref={transcriptRef} className="chat-transcript min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-4">
            {!strategyMode && <ChatWorkflow state={snap?.workflow} busy={running || sending} actionBusy={workflowBusy}
              onAction={action => { void workflowAction(action) }}
              onContinue={() => { void send('继续当前已批准计划中的未完成步骤，不重复任何已尝试步骤。', true) }} />}
            {!strategyMode && <details className="chat-research-guide"><summary>研究假设要求与证据口径</summary><HypothesisContractCard onStart={() => composeDraft('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} /></details>}
            {lifecycle && <FactorLifecycleCard lifecycle={lifecycle} />}
            {items.map((it, i) =>
              it.kind === 'msg'
                ? <div key={`${sessionId}:${it.m.id || i}`} id={it.m.id ? `msg-${it.m.id}` : undefined} data-mid={it.m.id || undefined}>
                    <MessageBubble m={it.m} latest={it.m.id===snap?.messages.at(-1)?.id} sid={snap?.id || ''} readOnly={!!snap?.pit_as_of} onNote={note => {
                      setSnap(current => !current || current.id !== snap?.id ? current : {...current,
                        messages: current.messages.map(msg => msg.id !== it.m.id ? msg : {...msg,
                          notes: [...(msg.notes ?? []).filter(n => n.id !== note.id), note]})})
                    }} pending={sending && it.m.role === 'user' && it.m.ts === pendingMessageTs}
                      context={contexts.get(it.m) ?? {question: '', sources: []}}
                      latestExpression={candidateExpression}
                      latestGrade={lifecycle?.evidence_grade}
                      onSendToLab={expression => sendToLab(expression)}
                      onGenCode={genCodeFromExpr} />
                    {it.m.role === 'user' && it.m.childRole === 'factor-iteration' && it.m.id &&
                      <div className="mt-1 flex justify-end gap-3 pr-6 text-xs text-muted">
                        <button disabled={running || sending || readingAttachments || workflowBusy || !it.m.factorMaterials}
                          title={it.m.factorMaterials ? '使用当时保存的材料' : '此轮没有保存原始材料'}
                          onClick={() => {void send(it.m.text,true,false,{message:it.m,latest:false})}}>用原材料重试</button>
                        <button disabled={running || sending || readingAttachments || workflowBusy}
                          onClick={() => {void send(it.m.text,true,false,{message:it.m,latest:true})}}>按最新材料重新分析</button>
                      </div>}
                  </div>
                : it.kind === 'progress' ? <ChatProgress key={it.p.id} record={it.p} />
                : <EventLine key={`e${i}-${it.e.type}`} ev={it.e} model={snap?.model} />,
            )}
            {running && !sending && sessionId === snap?.id && snap.streamTurnId &&
              <LiveChatReply key={sessionId + '/' + snap.streamTurnId}
                session={sessionId} turn={snap.streamTurnId} onFinished={finishTurn} />}
            {running && !sending && !snap?.streamTurnId && items.length > 0 && (snap?.events.length ?? 0) === 0 && (
              <p className="flex items-center gap-2 pl-1 text-xs text-muted" role="status">
                <Loader2 size={12} className="animate-spin" /> 模型思考中…
              </p>
            )}
            <ChatActions key={sessionId} messages={snap?.messages ?? []} running={running}
              busy={sending || switching || readingAttachments || workflowBusy} stopping={stopping} onStop={stop}
              onRegenerate={() => { const question = lastQuestion(snap?.messages ?? []); if (question) void send(question, true) }} />
          </div>

          <div className={`chat-reply border-t border-line px-5 ${composerOpen ? 'py-3' : 'py-1'}`}>
            <div className="flex flex-wrap items-center justify-between gap-1">
              {composerOpen && ModeTabs}
              <button type="button" aria-expanded={composerOpen} aria-controls="chat-input-controls"
                onClick={() => setComposerOpen(open => !open)}
                className="ml-auto inline-flex items-center gap-1 rounded px-2 py-1 text-xs text-muted hover:bg-panel2 hover:text-ink">
                <ChevronRight size={14} aria-hidden className={composerOpen ? 'rotate-90' : '-rotate-90'} />
                {composerOpen ? '收起输入区' : '展开输入区'}
                {!composerOpen && err && <span className="text-warn">有提示</span>}
              </button>
            </div>
            <div id="chat-input-controls" hidden={!composerOpen} className="mt-2">
              {InputArea}
            </div>
          </div>
        </Panel>
      )}
      </div>

      {prescreen && <PrescreenDialog initial={prescreen.form} review={prescreen.review}
        busy={workflowBusy || running || sending} error={planError}
        close={() => setPrescreen(null)} submit={preparePrescreen}
        edit={() => { setPlanError(''); setPrescreen({...prescreen,review:undefined}) }}
        approve={() => {void workflowAction('approve',prescreen.review)}} />}
      <ResearchSubagents key={sessionId || draftRef} parentRef={sessionId || draftRef} active={advancedChild} observations={asOf || snap?.pit_as_of || strategyMode || snap?.strategyTask ? [] : observations}
        close={() => setAdvancedChild(null)} settings={() => { setAdvancedChild(null); setSettingsOpen(true) }}
        onReturn={asOf || snap?.pit_as_of || strategyMode || snap?.strategyTask || sending ? undefined : (text,ref) => {
          if(ref && !observations.some(r=>r.taskId===ref.taskId) && observations.length>=8){setErr("每条消息最多八次观察");setAdvancedChild(null);return}
          if(ref) setObservations(xs=>xs.some(x=>x.taskId===ref.taskId)?xs:[...xs,ref])
          setInput(previous => [previous, text].filter(Boolean).join('\n\n'))
          setComposerOpen(true)
          setChild(null)
          setDevelopDraft(false)
          setFactorOptions({operation:'explain',dataSource:'csmar',universe:'hs300'})
          setAdvancedChild(null)
        }} />
      {memoryOpen && sessionId && (
        <ChatMemoryPanel sessionId={sessionId} onClose={() => setMemoryOpen(false)}
          onJump={jumpToMessage} />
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
                  {deleteTarget.kind === 'batch' ? `永久删除所选的 ${deleteTarget.rows.length} 条对话？` : deleteTarget.kind === 'session' ? '永久删除这条对话？' : '删除这个分组？'}
                </h2>
                <p className="mt-1 break-words text-xs leading-relaxed text-muted">
                  {deleteTarget.kind === 'session'
                    ? `“${deleteTarget.label}”的消息历史将从本机删除，无法在工作台中恢复；因子运行记录和 RAG 文档不会被删除。`
                    : deleteTarget.kind === 'batch' ? '所列对话的原文将从本机删除，无法在工作台中恢复。其他对话、因子运行记录和 RAG 文档不受影响。'
                    : `分组“${deleteTarget.name}”将被删除，其中 ${deleteTarget.count} 条对话会移回“未分组”，对话内容不会删除。`}
                </p>
                {deleteTarget.kind === 'batch' && <ul aria-label="待删除对话" className="mt-2 max-h-28 overflow-y-auto rounded border border-line p-2 text-xs">
                  {deleteTarget.rows.map(row => <li key={row.id} className="break-words">{row.label}</li>)}
                </ul>}
                {deleteTarget.kind !== 'group' && (
                  <div className="mt-3 space-y-1.5 rounded-lg border border-line bg-bg/60 p-2.5 text-xs text-muted">
                    <p className="font-medium text-ink">派生数据</p>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" disabled={deleting} checked={deleteScopes.summaries}
                        onChange={(e) => setDeleteScopes({ ...deleteScopes, summaries: e.target.checked })} />
                      删除由该对话生成的摘要
                    </label>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" disabled={deleting} checked={deleteScopes.memory}
                        onChange={(e) => setDeleteScopes({ ...deleteScopes, memory: e.target.checked })} />
                      删除由该对话产生的长期记忆
                    </label>
                    <p className="text-[11px]">取消勾选会保留这些派生数据；原文删后，摘要将失去原文依据。</p>
                  </div>
                )}
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" autoFocus disabled={deleting} onClick={() => setDeleteTarget(null)}
                className="rounded-lg border border-line px-3 py-1.5 text-xs text-muted hover:text-ink disabled:opacity-50">取消</button>
              <button type="button" disabled={deleting} onClick={confirmDelete}
                className="inline-flex items-center gap-1.5 rounded-lg bg-bad px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50">
                {deleting ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />}
                {deleteTarget.kind === 'batch' && deleting ? `删除中 ${batchProgress}/${deleteTarget.rows.length}` : deleteTarget.kind === 'group' ? '删除分组' : '删除对话'}
              </button>
            </div>
          </div>
        </div>
      )}

      <input ref={fileRef} type="file" multiple className="hidden" accept={ATTACHMENT_ACCEPT}
        onChange={(e) => addFiles(e.target.files)} aria-hidden />
      <ApiSettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  )
}

function MessageBubble({ m, sid, latest, readOnly, onNote, pending = false, context, latestExpression, latestGrade, onSendToLab, onGenCode }: {
  m: ChatMessage
  latest: boolean
  sid: string
  readOnly: boolean
  onNote: (note: ChatNote) => void
  pending?: boolean
  context: { question: string; sources: AnswerSource[] }
  latestExpression?: string
  latestGrade?: FactorEvidenceGrade
  onSendToLab: (expression: string) => void
  onGenCode: (expression: string) => void
}) {
  const expressions = useMemo(() => extractExpressions(m.text), [m.text])
  const annotate = (body: React.ReactNode, view: NoteAnchor['view']) => m.id && sid && !pending
    ? <AnnotatedMessage key={view} message={m} sid={sid} view={view} onNote={onNote} readOnly={readOnly}>{body}</AnnotatedMessage> : body
  const [choice, setChoice] = useState('')
  const expression = expressions.includes(choice) ? choice : expressions[0]
  const normalized = (value?: string) => (value ?? '').replace(/\s+/g, '')
  const expressionGrade = normalized(expression) === normalized(latestExpression) ? latestGrade : undefined
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[78%] items-start gap-2">
          <div className={`whitespace-pre-wrap rounded-lg rounded-tr-sm border px-3.5 py-2 text-sm leading-relaxed ${pending ? 'chat-pending-message' : 'border-brand-dim/50 bg-brand/10 text-ink'}`}>
            {m.factorTurn && <details className="mb-1 text-xs"><summary>{m.factorTurn.operation==='revise'?'修改草稿':'只解释'} · {m.factorTurn.dataSource.toUpperCase()} · {m.factorTurn.universe.toUpperCase()}</summary>上一版公式：<code>{m.factorTurn.previousExpression || '无'}</code></details>}
            {m.childRole && <div className="mb-1 text-xs font-medium text-brand">发给{m.childRole === 'factor-iteration' ? '因子迭代' : '问股票'}</div>}
            {annotate(m.text, 'plain')}
            <ObservationLinks refs={m.observationRefs??[]} />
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
      <div className="chat-answer-row flex items-start gap-2">
        <Bot size={18} className="mt-1 shrink-0 text-brand" aria-hidden />
        <div className="chat-answer-content space-y-2">
          <div className={`chat-answer-surface rounded-lg border px-3.5 py-2 text-sm leading-relaxed ${
            isErr ? 'border-bad/30 bg-bad/5 text-bad/90' : 'border-line bg-panel2 text-ink/90'
          }`}>
            {m.childRole && <div className="mb-2 text-xs font-medium text-brand">{m.childRole === 'factor-iteration' ? '因子迭代' : '问股票'}</div>}
            {m.childRole === 'stock-inquiry' && <ObservationLinks refs={m.observationRefs??[]} />}
            {m.factorEvidence?.map(e => <details key={e.id} className="my-2 text-xs">
              <summary>查看实验 {e.number} 的依据 · {e.row.name || e.row.run_id}</summary>
              <p>{e.universe} · {e.row.metric_start || '起始日待补全'} 至 {e.row.metric_end || '结束日待补全'}</p>
              <p>实验编号 {e.row.run_id} · 材料截至 {e.asOf}</p>
              <p>RankIC {e.row.rankic ?? '待补全'} · ICIR {e.row.icir ?? '待补全'}</p>
              <code>{e.row.expression}</code>
              <details><summary>冻结记录与校验值</summary><pre className="whitespace-pre-wrap break-all">{JSON.stringify(e,null,2)}</pre></details>
            </details>)}
            {m.costeer && <details className="my-2"><summary>Co-STEER 表达式开发记录</summary><pre className="whitespace-pre-wrap text-xs">{JSON.stringify(m.costeer,null,2)}</pre></details>}
            {isErr ? annotate(<div className="whitespace-pre-wrap">{m.text}</div>, 'plain') : <AssistantAnswer annotate={annotate} text={m.text} question={context.question} sources={context.sources} model={m.model} repliedAt={m.ts} />}
            {m.charts?.length ? <ChatChart sid={sid} message={m} initialOpen={latest}/> : null}
            {m.model && !isErr && (
              <div className="mt-1.5 border-t border-line/60 pt-1 font-mono text-xs text-muted">
                {m.model === 'tool_result' ? '系统工具记录' : m.model}
              </div>
            )}
          </div>
          {!readOnly && !hasExpr && /计划缺少\s+(validation|deliverables)/.test(m.text) && <button type="button"
            onClick={() => onSendToLab(latestExpression ?? '')}
            className="mt-2 inline-flex items-center gap-2 rounded-md border border-brand-dim px-3 py-2 text-sm text-brand">
            <FlaskConical size={14}/> 补全并制定预筛计划
          </button>}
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
  const [open, setOpen] = useState(false)
  if (ev.type === 'pit_evidence') {
    const statusColors: Record<string, string> = {
      pending: 'text-warn',
      found: 'text-ok',
      rejected: 'text-bad',
      error: 'text-bad',
    }
    const statusLabels: Record<string, string> = {
      pending: '检索中…',
      found: '已找到',
      rejected: '已拒绝',
      error: '错误',
    }
    return (
      <div className="rounded-lg border border-line/60 bg-panel2/30 px-3 py-2 space-y-1.5">
        <div className="flex items-center gap-2 text-xs">
          <span className="font-medium text-warn">📅 PIT 时点约束</span>
          <span className="font-mono text-muted">{ev.as_of}</span>
          <span className={`${statusColors[ev.status] || 'text-muted'} font-medium`}>
            {statusLabels[ev.status] || ev.status}
          </span>
        </div>
        {ev.error && <p className="text-xs text-bad">{ev.error}</p>}
        {ev.reason && <p className="text-xs text-muted">原因: {ev.reason}</p>}
        {ev.zero_reason && <p className="text-xs text-muted">{ev.zero_reason}</p>}
        {ev.summary && <p className="text-xs text-muted">{ev.summary}</p>}
        {ev.n_entries != null && <p className="text-xs text-muted">命中 {ev.n_entries} 条证据块</p>}
        {ev.docs && ev.docs.length > 0 && (
          <div className="text-xs text-muted">
            <span className="font-medium">涉及文档: </span>
            {ev.docs.join(', ')}
          </div>
        )}
        {ev.entries && ev.entries.length > 0 && (
          <div className="space-y-1 pt-1">
            <p className="text-xs font-medium text-muted">证据条目（时点 / 版本 / 摘录）</p>
            {ev.entries.map((item) => (
              <details key={item.evidence_id + item.chunk_id} className="rounded border border-line/50 bg-bg/40 px-2 py-1">
                <summary className="cursor-pointer text-xs text-muted">
                  <span className="font-mono text-brand">[{item.evidence_id}]</span>{' '}
                  {item.doc}{item.heading ? ` :: ${item.heading}` : ''}
                </summary>
                <div className="mt-1 space-y-0.5 text-xs text-muted">
                  <p>可获得时间: <span className="font-mono">{item.available_at || 'UNKNOWN'}</span>；发布时间: <span className="font-mono">{item.published_at || 'UNKNOWN'}</span></p>
                  <p>版本 SHA256: <span className="font-mono break-all">{item.document_sha256 ? item.document_sha256.slice(0, 16) + '…' : 'UNKNOWN'}</span></p>
                  <p>范围：{item.scope_status || '未标注'}{item.char_start != null && item.char_end != null ? `；文本块 [${item.char_start}, ${item.char_end})` : ''}</p>
                  {item.fragments?.map(f => <div key={f.char_start}>
                    <p>引文 [{f.char_start}, {f.char_end}) · {f.page_number ? `第 ${f.page_number} 页（${f.page_verified ? '已核验' : '分页文本定位，未核验'}）` : f.page_locator === 'ambiguous' ? '页码不唯一' : '未定位页码'}</p>
                    <p className="whitespace-pre-wrap break-words text-ink/80">{f.text}</p>
                  </div>)}
                  {!item.fragments?.length && item.excerpt && (
                    <p className="whitespace-pre-wrap break-words text-ink/80">{item.excerpt}{item.excerpt_truncated ? '…' : ''}</p>
                  )}
                </div>
              </details>
            ))}
            {ev.entries_truncated && <p className="text-xs text-muted">仅展示前 10 条，其余未列出。</p>}
          </div>
        )}
      </div>
    )
  }
  if (ev.type === 'strategy_observation') return <StrategyEvidence result={ev.result} />
  if (ev.type === 'model') return <p className="text-xs text-muted">{ev.detail || '模型已返回'} · {formatDuration(ev.dur_ms)}</p>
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
              {s.web_read && s.web_url && <p className="mt-1">
                <a className="text-brand underline" href={s.web_url} target="_blank" rel="noreferrer">打开在线正文</a>
                {s.web_text_chars ? ' · 已提取 ' + s.web_text_chars + ' 字符' : ''}
              </p>}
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
        <div className="mt-1 rounded border border-line bg-bg p-2 text-xs text-muted">
          <ToolReceiptDetails event={ev} />
        </div>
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
