import { Loader2 } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { subscribeChatTurn, type LiveReply } from '../lib/chatStream'

type Props = {
  session: string
  turn: string
  onFinished: () => void
}

const empty: LiveReply = { text: '', reconnecting: false, complete: false }

/** The transcript and its Markdown, charts and citations stay idle while text arrives. */
export function LiveChatReply({ session, turn, onFinished }: Props) {
  const [reply, setReply] = useState(empty)
  const box = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  useEffect(() => {
    let frame = 0
    let pending = empty
    const close = subscribeChatTurn(session, turn, state => {
      pending = state
      if (frame) return
      frame = requestAnimationFrame(() => {
        frame = 0
        const list = box.current?.parentElement
        if (list) follow.current = list.scrollHeight - list.scrollTop - list.clientHeight < 96
        setReply(pending)
      })
    }, onFinished)
    return () => { close(); cancelAnimationFrame(frame) }
  }, [session, turn, onFinished])

  useLayoutEffect(() => {
    const list = box.current?.parentElement
    if (list && follow.current && reply.text) list.scrollTop = list.scrollHeight
  }, [reply.text])

  const label = reply.reconnecting ? '连接已中断，正在恢复本轮输出…'
    : reply.complete ? '正在同步已保存的回答…'
    : reply.text ? '正在生成正文' : ''
  return <div ref={box} hidden={!label} className="min-w-0 pl-7" data-chat-stream={turn}>
    <p role="status" className="flex items-center gap-2 text-xs text-muted">
      <Loader2 size={12} className="animate-spin" aria-hidden />{label}
    </p>
    {reply.text && <div className="mt-2 whitespace-pre-wrap break-words text-sm leading-7 text-ink"
      style={{overflowWrap:'anywhere'}} aria-label="生成中的回答" aria-busy="true">
      {reply.text}
    </div>}
  </div>
}
