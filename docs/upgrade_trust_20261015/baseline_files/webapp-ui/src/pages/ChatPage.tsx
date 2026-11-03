// AI 对话页(主页面) — ZCode/Hermes 式首页: 时间问好 + 附件 + 居中大输入框 + 快捷chips
// 双因子模式: 「AI 生成因子」(对话产出候选→送实验室) / 「我自己写因子」(三字段直送)
// 实时: 轮询会话快照(1.2s); 事件流仅做展示不入历史(与 Hermes stream_events 同纪律)
import { BookOpenText, Bot, Check, ChevronRight, CircleUser, FileCode2, FlaskConical, Loader2, Send, Settings2, ShieldCheck, Square, Wrench, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChatEvent, ChatMessage, ChatSnapshot, ChatSessionRow, FactorLifecycle } from '../lib/api'
import { api } from '../lib/api'
import { useWorkspace } from '../state'
import { ApiSettingsModal } from '../components/ApiSettingsModal'
import { AssistantAnswer } from '../components/AssistantAnswer'
import { Btn, Panel } from '../components/ui'

const SID_KEY = 'certalpha_chat_sid'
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

/** 按小时生成中文问候(ZCode 式) */
function greeting(): string {
  const h = new Date().getHours()
  if (h >= 5 && h < 9) return '早上好，新的一天从因子开始'
  if (h >= 9 && h < 12) return '上午好，盘前研究正当时'
  if (h >= 12 && h < 14) return '中午好，午后轻松挖个因子'
  if (h >= 14 && h < 18) return '下午好，收盘后的证据时间'
  return '晚上好呀，今天辛苦啦'
}

/** 从助手回复文本中提取因子表达式(反引号代码块/含 DSL 算子的行) */
function extractExpression(text: string): string | null {
  const fence = text.match(/`([^`]+)`/)
  const candidates: string[] = []
  if (fence) candidates.push(fence[1].trim())
  for (const line of text.split('\n')) {
    const l = line.replace(/^[#>*\-\s`]+|`+$/g, '').trim()
    if (/\b(rank|ts_mean|ts_std|ts_delta|corr|slp|delay)\s*\(/.test(l)
        && l.length < 200 && !l.includes('//')) {
      candidates.push(l)
    }
  }
  for (const c of candidates) {
    if (/\b(rank|ts_mean|ts_std|ts_delta|corr|slp|delay)\s*\(/.test(c)) return c
  }
  return null
}

export function ChatPage() {
  const { goto, setPendingFactor, setPendingCode, pendingChatPrompt, setPendingChatPrompt } = useWorkspace()
  const [sessionId, setSessionId] = useState(() =>
    localStorage.getItem(SID_KEY) ?? '')
  const [snap, setSnap] = useState<ChatSnapshot | null>(null)
  const [sessions, setSessions] = useState<ChatSessionRow[]>([])
  const [pickerOpen, setPickerOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [models, setModels] = useState<{ models: string[]; source: string }>(
    { models: [], source: '' })
  const [mode, setMode] = useState<ChatMode>('ai')
  const [manual, setManual] = useState({ name: '', expression: '', family: 'reversal', mechanism: '' })
  const [input, setInput] = useState('')
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [sending, setSending] = useState(false)
  const [err, setErr] = useState('')
  const [pendingModel, setPendingModel] = useState('')
  const [lifecycle, setLifecycle] = useState<FactorLifecycle | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  const running = snap?.status === 'running'
  const activeModel = snap?.override || snap?.model || ''
  const hasConversation = (snap?.messages.length ?? 0) > 0
  const candidateExpression = useMemo(() => {
    for (const message of [...(snap?.messages ?? [])].reverse()) {
      const expression = extractExpression(message.text)
      if (expression) return expression
    }
    return ''
  }, [snap?.messages])

  const loadSessions = () => {
    api.chatSessions().then((d) => setSessions(d.sessions)).catch(() => {})
  }

  useEffect(() => {
    let alive = true
    const tick = async () => {
      if (!sessionId) return
      try {
        const s = await api.chatSnapshot(sessionId)
        if (alive) setSnap(s)
      } catch { /* 会话可能过期(服务器重启) */ }
    }
    tick()
    loadSessions()
    api.chatModels().then((m) => alive && setModels(m)).catch(() => {})
    if (running) {
      const t = window.setInterval(tick, 1200)
      return () => { alive = false; window.clearInterval(t) }
    }
    return () => { alive = false }
  }, [sessionId, running]) // eslint-disable-line react-hooks/exhaustive-deps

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
    if (!files?.length) return
    const next: Attachment[] = []
    let usedChars = attachments.reduce((n, a) => n + a.text.length, 0)
    const availableSlots = Math.max(0, MAX_ATTACH - attachments.length)
    const selected = Array.from(files).slice(0, availableSlots)
    if (selected.length < files.length) {
      setErr(`最多添加 ${MAX_ATTACH} 个附件`)
    }
    for (const f of selected) {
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
      } catch { /* 二进制/读取失败跳过 */ }
    }
    setAttachments((prev) => [...prev, ...next].slice(0, MAX_ATTACH))
    if (fileRef.current) fileRef.current.value = ''
  }

  const send = async (text?: string) => {
    const msg = (text ?? input).trim()
    if ((!msg && attachments.length === 0) || sending) return
    setSending(true)
    setErr('')
    const attached = attachments.length
      ? '\n\n' + attachments.map((a) => {
          const note = a.truncated
            ? `\n[附件提示：原文 ${a.originalChars.toLocaleString()} 字符，仅发送前 ${a.text.length.toLocaleString()} 字符]`
            : ''
          return `【附件: ${a.name}】${note}\n${a.text}`
        }).join('\n\n')
      : ''
    setInput('')
    setAttachments([])
    setSnap((prev) => ({
      id: prev?.id ?? 'pending', status: 'running', created: prev?.created ?? '',
      model: prev?.model ?? '', override: prev?.override ?? '',
      messages: [...(prev?.messages ?? []),
        { role: 'user', text: msg + (attached ? `\n\n📎 已附加 ${attachments.length} 个附件` : ''), ts: nowTs() }],
      events: [],
    }))
    try {
      // 发送模型与选择器显示一致: pendingModel 为空时取模型列表第一个(用户看到的默认值)
      const effective = pendingModel || (models.models.length ? models.models[0] : undefined)
      const s = await api.chatSend(sessionId, msg + attached, effective)
      setSessionId(s.id)
      localStorage.setItem(SID_KEY, s.id)
      setSnap(s)
      setPendingModel('')
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally {
      setSending(false)
    }
  }

  // 中断当前轮(2026-10-06): 只停"本轮", 不清历史 —— 中断前的对话内容留在面板上。
  // 服务端置闸后掐断在途 LLM 连接, worker 收口时把状态写成 stopped。
  const stop = async () => {
    if (!sessionId) return
    setErr('')
    try {
      const s = await api.chatCancel(sessionId)
      setSnap(s)
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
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
    if (!sessionId) { setErr('请先发起一次对话再切换模型'); return }
    try {
      const s = await api.chatSetModel(sessionId, model)
      setSnap(s)
      loadSessions()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    }
  }

  const newChat = () => {
    localStorage.removeItem(SID_KEY)
    setSessionId('')
    setSnap(null)
    setErr('')
    setInput('')
    setAttachments([])
    setPendingModel('')
  }

  const openSession = (sid: string) => {
    setSessionId(sid)
    localStorage.setItem(SID_KEY, sid)
  }

  const sendToLab = (expression: string, name: string, mechanism = '', family = 'reversal') => {
    setPendingFactor({
      name: name || '对话因子', expression, family, mechanism,
      hypothesis: `来自 AI 对话: ${expression}`, source: mode === 'manual' ? 'chat_manual' : 'chat_ai',
    })
    goto('lab')
  }

  // 对话生成完整回测代码: 用户命名 → 生成 → 存入策略库 → 回测进程页完整显示
  const genCodeFromExpr = async (expression: string) => {
    const sname = window.prompt('给这个策略起个名字(将存入策略库):', '对话策略_' + new Date().toISOString().slice(5, 10))
    if (!sname || !sname.trim()) { setErr('未命名 — 策略必须由用户命名'); return }
    try {
      const d = await api.genCode(expression, sname.trim())
      if (d.ok && d.code) {
        setPendingCode({ name: sname.trim(), code: d.code, source: 'chat' })
        goto('runs')
      } else setErr(`代码生成失败: ${d.error ?? '未知原因'}`)
    } catch (e) { setErr(`代码生成失败: ${String((e as Error).message ?? e)}`) }
  }

  const sendLastReplyToLab = () => {
    const last = [...(snap?.messages ?? [])].reverse().find((m) => m.role === 'assistant')
    if (!last) { setErr('还没有 AI 回复可提取'); return }
    const expr = extractExpression(last.text)
    if (!expr) { setErr('未能从回复中识别表达式 — 请让 AI 用反引号给出表达式, 或切到「我自己写因子」模式'); return }
    sendToLab(expr, 'AI 对话因子')
  }

  const genCodeFromLastReply = () => {
    const last = [...(snap?.messages ?? [])].reverse().find((m) => m.role === 'assistant')
    if (!last) { setErr('还没有 AI 回复可提取'); return }
    const expr = extractExpression(last.text)
    if (!expr) { setErr('未能从回复中识别表达式 — 请让 AI 用反引号给出表达式'); return }
    void genCodeFromExpr(expr)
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
    ...(snap?.events ?? []).map((e): Item => ({ kind: 'ev', ts: e.ts, e })),
  ].sort((a, b) => {
    const c = sortKey(a.ts).localeCompare(sortKey(b.ts))
    if (c !== 0) return c
    if (a.kind === 'ev' && b.kind === 'msg') return -1
    if (a.kind === 'msg' && b.kind === 'ev') return 1
    return 0
  })

  // 模式 Tab + 附件(输入区复用)
  const ModeTabs = (
    <div className="flex items-center gap-1.5 text-xs">
      {([['ai', 'AI 生成因子'], ['manual', '我自己写因子']] as const).map(([k, label]) => (
        <button key={k} type="button" onClick={() => { setMode(k); setErr('') }}
          className={`rounded-full px-3 py-1 transition-colors ${
            mode === k ? 'bg-brand/15 text-brand' : 'text-muted hover:bg-panel2'
          }`} aria-pressed={mode === k}>
          {label}
        </button>
      ))}
    </div>
  )

  const InputArea = (
    <div className="space-y-2">
      {err && <p className="text-xs text-bad">{err}</p>}
      {mode === 'ai' ? (
        <>
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() }
            }}
            rows={2}
            placeholder="向 AI 研究助手提问… (Enter 发送, Shift+Enter 换行)"
            className="w-full resize-none rounded-lg border border-line bg-bg px-3 py-2 text-sm focus:border-brand"
            aria-label="对话输入框"
          />
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {attachments.map((a, i) => (
                <span key={i} className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-0.5 text-[11px] text-muted">
                  📎 {a.name}{a.truncated && <span className="text-warn" title={`原文 ${a.originalChars.toLocaleString()} 字符，仅发送 ${a.text.length.toLocaleString()} 字符`}>（已截断）</span>}
                  <button type="button" onClick={() => setAttachments((p) => p.filter((_, j) => j !== i))}
                    className="text-muted hover:text-bad" aria-label={`移除附件 ${a.name}`}>
                    <X size={10} />
                  </button>
                </span>
              ))}
            </div>
          )}
          <div className="flex items-center gap-2">
            <button type="button" onClick={() => fileRef.current?.click()}
              className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand"
              title="添加附件(文本文件: 论文摘录/研报笔记/CSV 摘要)" aria-label="添加附件">
              + 附件
            </button>
            <span className="text-[11px] text-muted">附件将作为上下文随消息发送（≤4 个，每个最多 16k 字符，总计最多 48k）</span>
            {running ? (
              <Btn variant="primary" className="ml-auto" onClick={() => stop()}>
                <Square size={14} /> 停止
              </Btn>
            ) : (
              <Btn variant="primary" className="ml-auto" onClick={() => send()}
                disabled={sending || (!input.trim() && attachments.length === 0)}>
                <Send size={14} /> 发送
              </Btn>
            )}
          </div>
        </>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-2 lg:grid-cols-[1fr_2fr]">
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
    <div className="flex h-[calc(100vh-8.5rem)] gap-4">
      {/* 会话侧栏 */}
      <aside className="hidden w-56 shrink-0 flex-col rounded-lg border border-line bg-panel/60 md:flex">
        <div className="border-b border-line p-3">
          <Btn variant="primary" className="w-full" onClick={newChat}>
            新建对话
          </Btn>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-2">
          {sessions.length === 0 && (
            <p className="px-2 py-4 text-center text-xs text-muted">暂无历史会话</p>
          )}
          {sessions.map((s) => (
            <button key={s.id} type="button" onClick={() => openSession(s.id)}
              className={`mb-1 w-full rounded-md px-2.5 py-2 text-left transition-colors ${
                s.id === sessionId ? 'bg-brand/12 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'
              }`}>
              <div className="truncate text-xs font-medium" title={s.preview}>
                {s.preview || '(空会话)'}
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px]">
                <span>{s.n_msgs} 条</span>
                {s.override && <span className="text-warn">⇄ {s.override}</span>}
                {s.status === 'running' && <span className="text-brand">运行中</span>}
              </div>
            </button>
          ))}
        </div>
        <div className="border-t border-line px-3 py-2.5 text-[11px] leading-relaxed text-muted">
          会话保存在服务器本地磁盘, 重启后自动恢复; API Key 不进入会话历史。
        </div>
      </aside>

      {/* 主区: 空状态 = 居中问好+大输入框; 有对话 = 时间线+底部输入 */}
      {!hasConversation ? (
        <div className="flex min-w-0 flex-1 flex-col items-center justify-center gap-6 rounded-lg border border-line bg-gradient-to-b from-panel to-bg px-6 py-10">
          <div className="pointer-events-none select-none text-center">
            <div className="bg-gradient-to-b from-brand/25 to-transparent bg-clip-text text-7xl font-bold text-transparent" aria-hidden>
              ✦
            </div>
            <h1 className="mt-3 text-3xl font-semibold tracking-wide text-ink">{greeting()}</h1>
            <p className="mt-2 text-sm text-muted">CertAlpha · 把 AI 的想法，变成可验证的研究证据</p>
          </div>
          <div className="w-full max-w-2xl rounded-2xl border border-line bg-panel p-4 shadow-[0_0_40px_rgba(125,114,235,0.08)]">
            <div className="flex items-center justify-between">
              {ModeTabs}
              <button type="button" onClick={() => setSettingsOpen(true)}
                className="rounded border border-line bg-panel2 px-2 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
                title="API 设置" aria-label="打开 API 设置">
                <Settings2 size={13} />
              </button>
            </div>
            {mode === 'ai' && models.models.length > 0 && (
              <div className="mt-2 flex items-center gap-2 text-xs text-muted">
                <span>模型</span>
                <select
                  value={pendingModel || activeModel || models.models[0]}
                  onChange={(e) => setPendingModel(e.target.value)}
                  className="rounded border border-line bg-bg px-2 py-1 font-mono text-xs"
                  aria-label="选择模型">
                  {models.models.map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
                {pendingModel && <span className="text-brand">将在下次发送时生效</span>}
              </div>
            )}
            <div className="mt-2">
              {InputArea}
            </div>
          </div>
          <p className="max-w-xl text-center text-[11px] leading-relaxed text-muted">
            模型自动切换: ⚙ API 设置里配置模型链, 当前模型失败按序回退; 对话页头部可随时手动切换模型。
            精读概要自动落盘知识库, 供因子生成引用。
          </p>
          <HypothesisContractCard compact onStart={() => setInput('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} />
          {/* 隐藏附件输入 */}
          <input ref={fileRef} type="file" multiple className="hidden" accept=".txt,.md,.csv,.json,.log"
            onChange={(e) => addFiles(e.target.files)} aria-hidden />
        </div>
      ) : (
        <Panel className="flex min-w-0 flex-1 flex-col">
          <header className="relative flex items-center justify-between border-b border-line px-5 py-3">
            <div className="flex items-center gap-2">
              <Bot size={16} className="text-brand" aria-hidden />
              <span className="text-sm font-semibold">AI 因子研究台</span>
            </div>
            <div className="flex items-center gap-2 text-xs">
              {running ? (
                <span className="inline-flex items-center gap-1.5 text-brand" role="status">
                  <Loader2 size={13} className="animate-spin" /> 对话中…（可点「停止」中断）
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
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 font-mono text-[11px] text-brand transition-colors hover:bg-brand/20"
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
                      <p className="px-3 py-3 text-xs text-muted">暂无可选模型 — 请点 ⚙ 配置 API Key</p>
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
                  <p className="border-t border-line px-3 py-2 text-[10px] leading-relaxed text-muted">
                    {models.source || '模型列表'} · 手动指定的模型失败时自动回退模型链
                  </p>
                </div>
              )}
            </div>
          </header>

          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-4">
            <HypothesisContractCard onStart={() => setInput('请围绕以下主题生成带可信经济理论与来源证据的因子假设：')} />
            {lifecycle && <FactorLifecycleCard lifecycle={lifecycle} />}
            {items.map((it, i) =>
              it.kind === 'msg'
                ? <MessageBubble key={`m${i}`} m={it.m} onSendToLab={sendLastReplyToLab} onGenCode={genCodeFromLastReply} />
                : <EventLine key={`e${i}`} ev={it.e} />,
            )}
            {running && items.length > 0 && (snap?.events.length ?? 0) === 0 && (
              <p className="flex items-center gap-2 pl-1 text-xs text-muted" role="status">
                <Loader2 size={12} className="animate-spin" /> 模型思考中…
              </p>
            )}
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

      <ApiSettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  )
}

function MessageBubble({ m, onSendToLab, onGenCode }: { m: ChatMessage; onSendToLab: () => void; onGenCode: () => void }) {
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[78%] items-start gap-2">
          <div className="whitespace-pre-wrap rounded-lg rounded-tr-sm border border-brand-dim/50 bg-brand/10 px-3.5 py-2 text-sm leading-relaxed text-ink">
            {m.text}
          </div>
          <CircleUser size={18} className="mt-1 shrink-0 text-muted" aria-hidden />
        </div>
      </div>
    )
  }
  const isErr = m.model === 'error' || m.model === '(离线)'
  const hasExpr = !isErr && extractExpression(m.text) != null
  return (
    <div className="flex justify-start">
      <div className="flex max-w-[82%] items-start gap-2">
        <Bot size={18} className="mt-1 shrink-0 text-brand" aria-hidden />
        <div className="space-y-2">
          <div className={`rounded-lg rounded-tl-sm border px-3.5 py-2 text-sm leading-relaxed ${
            isErr ? 'border-bad/30 bg-bad/5 text-bad/90' : 'border-line bg-panel2 text-ink/90'
          }`}>
            {isErr ? m.text : <AssistantAnswer text={m.text} />}
            {m.model && !isErr && (
              <div className="mt-1.5 border-t border-line/60 pt-1 font-mono text-[10px] text-muted">
                {m.model}
              </div>
            )}
          </div>
          {hasExpr && (
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={onSendToLab}
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 text-xs text-brand transition-colors hover:bg-brand/20">
                <FlaskConical size={12} /> 送入因子实验室验证
              </button>
              <button type="button" onClick={onGenCode}
                className="inline-flex items-center gap-1.5 rounded border border-ok/40 bg-ok/10 px-2.5 py-1 text-xs text-ok transition-colors hover:bg-ok/20">
                <FileCode2 size={12} /> 生成回测代码(需命名)
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function EventLine({ ev }: { ev: ChatEvent }) {
  const [open, setOpen] = useState(false)
  if (ev.type === 'switch') {
    return (
      <div className="flex items-center gap-2 text-[11px] text-warn">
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
        <p className="text-[11px] font-medium text-muted">📎 证据来源卡片</p>
        <ul className="space-y-2">
          {ev.items.map((s) => (
            <li key={s.n} className="rounded-lg border border-line bg-panel2/45 px-3 py-2 text-xs">
              <a href={s.url} target="_blank" rel="noreferrer"
                className="font-medium text-brand underline-offset-2 hover:underline" title={s.url}>
                [{s.n}] {s.title || s.url}
              </a>
              <p className="mt-1 break-all text-[10px] text-muted">来源链接：{s.url}</p>
              <p className="mt-1 text-[11px] leading-relaxed text-ink/80">
                摘录：{s.excerpt || '检索结果未返回可核验摘录；请打开原链接核验。'}
              </p>
              <span className="mt-1 inline-flex rounded border border-warn/35 bg-warn/8 px-1.5 py-0.5 text-[10px] text-warn">
                {s.evidence_level || '来源链接（待核验）'}
              </span>
            </li>
          ))}
        </ul>
      </div>
    )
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
        <span className="font-mono text-[10px] text-muted" title={ev.ts}>
          {formatEventTime(ev.ts)}
        </span>
        <ChevronRight size={12} className={`shrink-0 transition-transform ${open ? 'rotate-90' : ''}`} aria-hidden />
        <Wrench size={11} className={ev.ok ? 'shrink-0 text-brand' : 'shrink-0 text-bad'} aria-hidden />
        <span className="font-mono">{ev.action}</span>
        <span className="text-[10px] text-muted">({formatDuration(ev.dur_ms)})</span>
        {ev.action === 'mine_factor' && ev.mine_budget_limit != null && (
          <span className="text-[10px] text-muted" title="每个用户回合最多一次真实预筛">
            · 预筛额度 {ev.mine_budget_used ?? 0}/{ev.mine_budget_limit}
          </span>
        )}
        {!ev.ok && <span>· 失败</span>}
      </button>
      {open && (
        <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded border border-line bg-bg p-2 font-mono text-[11px] text-muted">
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
          <p className="mt-0.5 text-[11px] leading-relaxed text-muted">
            AI 先检索来源，再按七步生成可证伪假设；摘要检索只算研究线索，不能当作因果证明。
          </p>
          <ol className="mt-2 grid grid-cols-1 gap-1 text-[11px] text-ink/85 sm:grid-cols-2 lg:grid-cols-4">
            {steps.map((step, index) => <li key={step} className="flex gap-1.5"><span className="font-mono text-brand">{index + 1}.</span>{step}</li>)}
          </ol>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {!compact && <p className="text-[10px] text-muted">来源卡将显示标题、链接、摘录与证据等级；没有直接证据时必须明确标出。</p>}
            {onStart && <button type="button" onClick={onStart}
              className="rounded border border-brand-dim bg-brand/10 px-2 py-1 text-[11px] text-brand transition-colors hover:bg-brand/20">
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
            <p className="mt-0.5 text-[11px] text-muted">来自历史台账和报告快照；页面不会自动预筛、确认或接入组合。</p>
          </div>
        </div>
        {lifecycle.ast_hash && <span className="font-mono text-[10px] text-muted">canonical hash · {lifecycle.ast_hash}</span>}
      </div>
      {lifecycle.error && <p className="mt-2 text-[11px] text-bad">{lifecycle.error}</p>}
      <pre className="mt-3 max-h-20 overflow-auto whitespace-pre-wrap break-all rounded border border-line bg-bg px-3 py-2 font-mono text-[11px] text-ink/85">
        {lifecycle.canonical || lifecycle.expression}
      </pre>
      <div className="mt-3 grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-4">
        {lifecycle.stages.map((stage) => (
          <div key={stage.label} className={`rounded-lg border px-3 py-2 ${tone(stage.state)}`}>
            <div className="flex items-center justify-between gap-2"><span className="text-[11px] font-medium">{stage.label}</span><span className="text-[10px]">{label(stage.state)}</span></div>
            <p className="mt-1 line-clamp-3 text-[10px] leading-relaxed text-muted">{stage.detail}</p>
            {stage.runId && <p className="mt-1 font-mono text-[10px] text-muted">{stage.runId}</p>}
          </div>
        ))}
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-bg/40 p-3">
          <div className="text-[11px] font-medium text-ink">相同 canonical 的历史运行</div>
          {lifecycle.matches.length === 0 ? <p className="mt-1 text-[11px] text-muted">尚无相同规范化表达式的运行记录。</p> : (
            <ul className="mt-1 space-y-1 text-[11px] text-muted">{lifecycle.matches.map((row) => <li key={row.runId}><span className="font-mono text-brand">{row.kind}</span> · {row.status} · {row.reason || row.finishedAt}</li>)}</ul>
          )}
        </div>
        <div className="rounded-lg border border-line bg-bg/40 p-3">
          <div className="text-[11px] font-medium text-ink">相似公式提示（算子 Jaccard）</div>
          {lifecycle.similar.length === 0 ? <p className="mt-1 text-[11px] text-muted">未发现相似度 ≥ 0.35 的其他历史公式。</p> : (
            <ul className="mt-1 space-y-1 text-[11px] text-muted">{lifecycle.similar.map((row) => <li key={row.runId}><span className="font-mono text-brand">{(row.similarity * 100).toFixed(0)}%</span> · {row.name || row.runId} · {row.status}</li>)}</ul>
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
function formatDuration(ms: number): string {
  if (ms == null || Number.isNaN(ms)) return ''
  if (ms < 1000) return `${Math.round(ms)}ms`
  const total = ms / 1000
  if (total < 60) return `${total.toFixed(2)}s`                 // 1.67s
  const m = Math.floor(total / 60)
  const s = total - m * 60
  if (m < 60) return `${m}分${s.toFixed(1)}秒`                  // 2分30.4秒
  const h = Math.floor(m / 60)
  const mm = m % 60
  return `${h}时${mm}分${s.toFixed(0)}秒`                        // 1时5分0秒
}

/** 归一化时间用于排序: 去掉毫秒, 统一为 "YYYY-MM-DD HH:MM:SS"。 */
function sortKey(ts: string): string {
  return String(ts ?? '').split('.')[0].replace('T', ' ')
}
