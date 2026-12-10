import { Check, Copy, Loader2, RotateCcw, Square } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { ChatMessage } from '../lib/api'
import { answerText } from '../lib/answerText'

export function conversationText(messages: ChatMessage[]): string {
  return messages.filter(m => m.role === 'user' || m.role === 'assistant')
    .map(m => `${m.role === 'user' ? '我' : 'AI'}：\n${m.role === 'assistant' ? answerText(m.text).text : m.text}`).join('\n\n')
}

export function lastQuestion(messages: ChatMessage[]): string {
  return [...messages].reverse().find(m => m.role === 'user')?.text ?? ''
}

export function ChatActions({ messages, running, busy, stopping, onStop, onRegenerate }: {
  messages: ChatMessage[]
  running: boolean
  busy: boolean
  stopping: boolean
  onStop: () => void
  onRegenerate: () => void
}) {
  const [copyState, setCopyState] = useState<'idle' | 'copying' | 'copied' | 'failed'>('idle')
  useEffect(() => {
    if (copyState !== 'copied') return
    const timer = window.setTimeout(() => setCopyState('idle'), 2000)
    return () => window.clearTimeout(timer)
  }, [copyState])
  const copy = async () => {
    if (copyState === 'copying') return
    setCopyState('copying')
    try {
      await navigator.clipboard.writeText(conversationText(messages))
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
  }
  const style = 'inline-flex min-h-9 items-center gap-1.5 rounded px-2 py-1 text-xs text-muted transition-colors hover:bg-panel2 hover:text-ink disabled:cursor-not-allowed disabled:opacity-50'
  return <div className="flex flex-wrap items-center justify-start gap-x-2 gap-y-1 pl-7" role="group" aria-label="对话操作">
    {running ? <button type="button" className={style} onClick={onStop} disabled={busy || stopping}>
      {stopping ? <Loader2 size={14} className="animate-spin" aria-hidden /> : <Square size={14} aria-hidden />}
      {stopping ? '正在中断…' : '中断生成'}
    </button> : <button type="button" className={style} onClick={onRegenerate}
      disabled={busy || !lastQuestion(messages).trim()} title="重新发送上一条问题，保留原有对话记录">
      <RotateCcw size={14} aria-hidden />重新生成
    </button>}
    <button type="button" className={style} onClick={copy}
      disabled={copyState === 'copying' || !messages.length} title="复制当前会话的全部用户消息和 AI 回复">
      {copyState === 'copied' ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />}
      {copyState === 'copied' ? '已复制' : copyState === 'copying' ? '正在复制…' : '复制对话'}
    </button>
    <span role="status" className="text-xs text-muted">{copyState === 'copied' ? '对话已复制到剪贴板' : ''}</span>
    {copyState === 'failed' && <p role="alert" className="w-full text-xs text-bad">复制失败，请允许浏览器访问剪贴板后重试，或手动选择对话文字复制。</p>}
  </div>
}
