import type { ChatEvent, ChatMessage, ChatProgressRecord } from './api'

export type AnswerSource = Extract<ChatEvent, { type: 'sources' }>['items'][number]
export function safeSourceUrl(value: string): string | undefined {
  try { const url = new URL(value); return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : undefined } catch { return undefined }
}

export function citationSource(n: number, sources: AnswerSource[]): AnswerSource | undefined {
  const candidates = sources.filter(s => s.n === n && Number.isInteger(n) && n > 0 && safeSourceUrl(s.url))
  if (!candidates.length) return undefined
  const first = candidates[0]
  return candidates.every(s => s.url === first.url && s.excerpt === first.excerpt && s.title === first.title
    && s.pdf_sha256 === first.pdf_sha256 && s.paper_id === first.paper_id && s.pdf_verified === first.pdf_verified) ? first : undefined
}

export function filterSources(sources: AnswerSource[], query: string): AnswerSource[] {
  const term = query.trim().toLocaleLowerCase()
  return sources.filter(s => `${s.n} ${s.title} ${s.url} ${s.excerpt || ''} ${s.evidence_level || ''}`.toLocaleLowerCase().includes(term))
}

// Presentation labels describe the question, never certify an answer.
export function answerKind(question: string): string {
  if (/为什么|为何|失败|报错|未通过|没.*通过|缺失|阻塞/.test(question)) return '问题诊断'
  if (/进展|进度|当前状态|完成.*多少|验收.*结果/.test(question)) return '进展说明'
  if (/什么意思|是什么|解释|定义/.test(question)) return '概念解释'
  if (/效果|收益|表现|对比|比较|评估/.test(question)) return '结果分析'
  if (/生成|提出|构造|挖掘/.test(question) && /因子|假设|信号/.test(question)) return '因子假设'
  return '回答'
}

export function replyContext(message: ChatMessage, messages: ChatMessage[], events: ChatEvent[]) {
  const index = messages.indexOf(message)
  const user = messages.slice(0, index).findLast(m => m.role === 'user')
  if (index < 0 || !user || message.role !== 'assistant') return { question: '', sources: [] as AnswerSource[] }
  const start = Date.parse(user.ts), end = Date.parse(message.ts)
  // Legacy snapshots have no turn id. Bind conservatively to the current
  // request's time window; absent/ambiguous records never inherit later sources.
  const snapshots = events.filter((e): e is Extract<ChatEvent, { type: 'sources' }> =>
    e.type === 'sources' && Date.parse(e.ts) > start && Date.parse(e.ts) <= end)
    .sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts))
  const latest = snapshots.at(-1)
  const sources = (latest?.items ?? []).filter(s => Number.isInteger(s.n) && safeSourceUrl(s.url))
  return { question: user.text, sources }
}

/** The live stream only belongs to the current turn and is cleared on restart.
 * Reuse the public receipt for the corresponding question, never a global list. */
export function replyContexts(messages: ChatMessage[], events: ChatEvent[], progress: ChatProgressRecord[] = []) {
  const saved = new Map<number, ChatEvent[] | null>()
  for (const record of progress) {
    const i = record.question_index
    if (!Number.isInteger(i) || messages[i]?.role !== 'user' || messages[i].ts !== record.question_ts) continue
    // A duplicate receipt cannot disambiguate two sources with the same number.
    saved.set(i, saved.has(i) || !Array.isArray(record.events) ? null : record.events)
  }
  const contexts = new Map<ChatMessage, ReturnType<typeof replyContext>>()
  const latest = messages.findLastIndex(m => m.role === 'user')
  let question = -1
  for (const [i, message] of messages.entries()) {
    if (message.role === 'user') question = i
    if (question < 0 || message.role !== 'assistant') continue
    const history = saved.get(question)
    // Keep the richer live record on equal timestamps, including an explicit
    // empty snapshot. replyContext still enforces the per-answer time window.
    const live = question === latest || !progress.length ? events : []
    const records = history === null ? [] : history ? [...history, ...live] : live
    contexts.set(message, replyContext(message, [messages[question], message], records))
  }
  return contexts
}
