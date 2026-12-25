import { GenerationModelSelect } from './GenerationModelSelect'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { api, type ChatMessage, type ChatNote, type NoteAnchor } from '../lib/api'
import './chatNotes.css'

// Offsets count UTF-16 units in the rendered body, matching DOM Range offsets.
function restore(root: HTMLElement, anchor: NoteAnchor) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const range = document.createRange()
  let offset = 0
  let started = false
  const end = anchor.start + anchor.quote.length
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const limit = offset + (node.textContent?.length ?? 0)
    if (!started && anchor.start < limit) {
      range.setStart(node, anchor.start - offset)
      started = true
    }
    if (started && end <= limit) {
      range.setEnd(node, end - offset)
      return range.toString() === anchor.quote ? range : null
    }
    offset = limit
  }
  return null
}

type Popup = { anchor: NoteAnchor; rect: DOMRect; mode: 'action' | 'ask' | 'read'; id: string; note?: ChatNote }

export function AnnotatedMessage({ message, sid, view, readOnly, onNote, children }: {
  message: ChatMessage; sid: string; view: NoteAnchor['view']; readOnly: boolean
  onNote: (note: ChatNote) => void; children: ReactNode
}) {
  const body = useRef<HTMLDivElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const ranges = useRef(new Map<ChatNote, Range>())
  const [popup, setPopup] = useState<Popup | null>(null)
  const [model, setModel] = useState('')
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const pending = useRef(false)
  useLayoutEffect(() => {
    const group = typeof Highlight === 'undefined' ? null : CSS.highlights.get('chat-note') ?? new Highlight()
    const active = new Map<ChatNote, Range>()
    for (const note of message.notes ?? []) {
      const range = note.view === view && body.current && restore(body.current, note)
      if (range) { active.set(note, range); group?.add(range) }
    }
    if (group) CSS.highlights.set('chat-note', group)
    ranges.current = active
    return () => { for (const range of active.values()) group?.delete(range) }
  }, [message.notes, view, children])

  useEffect(() => {
    if (!popup) return
    function outside(e: PointerEvent) {
      if (!pending.current && !panel.current?.contains(e.target as Node)) setPopup(null)
    }
    function escape(e: KeyboardEvent) {
      if (e.key === 'Escape' && !pending.current) setPopup(null)
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [popup])

  function select() {
    const sel = window.getSelection()
    if (!body.current || !sel?.rangeCount || sel.isCollapsed || pending.current || readOnly) return
    const range = sel.getRangeAt(0)
    if (!body.current.contains(range.commonAncestorContainer)) return
    const quote = range.toString()
    if (!quote.trim()) return
    const prefix = range.cloneRange()
    prefix.selectNodeContents(body.current)
    prefix.setEnd(range.startContainer, range.startOffset)
    const start = prefix.toString().length
    const text = body.current.textContent ?? ''
    const end = start + quote.length
    setQuestion('')
    setError('')
    setPopup({mode:'action', id:crypto.randomUUID(), rect:range.getBoundingClientRect(),
      anchor:{view, start, quote, before:Array.from(text.slice(Math.max(0,start - 121),start)).slice(-60).join(''),
        after:Array.from(text.slice(end,end + 121)).slice(0,60).join('')}})
  }
  function open(note: ChatNote, rect: DOMRect) {
    if (!pending.current) setPopup({mode:'read', anchor:note, note, id:note.id, rect})
  }
  function hit(x: number, y: number) {
    for (const [note, range] of ranges.current) {
      for (const rect of Array.from(range.getClientRects())) {
        if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) return {note, rect}
      }
    }
  }
  async function save() {
    if (!popup || pending.current || !question.trim() || !message.id) return
    pending.current = true
    setBusy(true)
    setError('')
    try {
      const note = await api.askNote(sid, message.id, {...popup.anchor, id:popup.id, question:question.trim()}, model || undefined)
      onNote(note)
      setPopup({...popup, mode:'read', note})
    } catch (e) {
      setError(e instanceof Error ? e.message : '笔记生成失败，请重试')
    } finally { pending.current = false; setBusy(false) }
  }
  return <>
    <div ref={body} onMouseUp={select} onKeyUp={e => { if (e.shiftKey) select() }}
      onMouseMove={e => { e.currentTarget.style.cursor = hit(e.clientX,e.clientY) ? 'pointer' : '' }}
      onClickCapture={e => {
        if (!window.getSelection()?.isCollapsed) return
        const match = hit(e.clientX,e.clientY)
        if (match) { e.preventDefault(); e.stopPropagation(); open(match.note, match.rect) }
      }}>{children}</div>
    {!!message.notes?.length && <details className="chat-note-index">
      <summary>划词笔记（{message.notes.length}）</summary>
      {message.notes.map(note => <button key={note.id} type="button" onClick={e => open(note, e.currentTarget.getBoundingClientRect())}>
        {note.quote} · {note.question}</button>)}
    </details>}
    {popup && createPortal(<div ref={panel} role={popup.mode === 'action' ? undefined : 'dialog'} aria-label="划词笔记"
      className={'chat-note-popup ' + (popup.mode === 'action' ? 'chat-note-action' : '')}
      style={{left:Math.max(8, Math.min(popup.rect.left, innerWidth - (popup.mode === 'action' ? 110 : 360) - 8)),
        ...(popup.rect.bottom < innerHeight / 2 ? {top:Math.max(8,popup.rect.bottom + 6)} : {bottom:Math.max(8,innerHeight - popup.rect.top + 6)})}}>
      {popup.mode === 'action' ? <button type="button" onClick={() => {
        window.getSelection()?.removeAllRanges()
        setPopup({...popup, mode:'ask'})
      }}>向 AI 提问</button> : <>
        <header><strong>划词笔记</strong><button type="button" disabled={busy} onClick={() => setPopup(null)}>关闭</button></header>
        <blockquote>{popup.anchor.quote}</blockquote>
        {popup.note ? <><strong>{popup.note.question}</strong>{popup.note.model && <small className="block text-muted">{popup.note.model}</small>}<p>{popup.note.answer}</p></> :
          <form onSubmit={e => { e.preventDefault(); void save() }}>
            <GenerationModelSelect label="笔记模型" defaultLabel="跟随对话模型" value={model} onChange={setModel} disabled={busy}/>
            <textarea aria-label="关于选中文字的问题" autoFocus required maxLength={2000} value={question}
              disabled={busy} onChange={e => setQuestion(e.target.value)} placeholder="你想了解这段话的什么？" />
            {error && <p role="alert">{error}</p>}
            <button disabled={busy || !question.trim()}>{busy ? '正在生成…' : error ? '重试' : '提问并保存'}</button>
          </form>}
      </>}
    </div>, document.body)}
  </>
}
