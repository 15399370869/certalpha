// 摄入笔记阅读器 — 把 Markdown 笔记按“输出合同”呈现:
// 分层标题 / 要点列表 / 表格 / 原文定位 / 事实-观点-推断标签 / 字数与覆盖自检。
// 只做呈现: 不补全、不改写笔记内容, 缺失项如实标为“缺”。
import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { Check, CheckCircle2, CircleDashed, Copy, FileText, ListTree } from 'lucide-react'
import { TexText } from './TexText'
import { TAG_NAMES, summarizeNote } from '../lib/noteMarkdown'

// 【原文】【作者观点】【数据】【AI概括】【待核实】 → 语义标签色
const TAG_CLASS: Record<string, string> = {
  '原文': 'border-brand-dim/60 bg-brand/10 text-brand',
  '作者观点': 'border-line bg-panel2 text-ink',
  '数据': 'border-ok/40 bg-ok/10 text-ok',
  'AI概括': 'border-line bg-panel2 text-muted',
  '待核实': 'border-warn/50 bg-warn/10 text-warn',
}

const INLINE_RE = /\$\$[^$]+\$\$|\$[^$\n]+\$|\\\(.+?\\\)|\\\[.+?\\\]|\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[([^\]\n]+)\]\(([^)\s]+)\)|【([^】\n]{1,10})】|\*([^*\n]+)\*/g

function Inline({ text }: { text: string }) {
  const nodes: ReactNode[] = []
  let last = 0
  let m: RegExpExecArray | null
  const inline = new RegExp(INLINE_RE)
  let k = 0
  while ((m = inline.exec(text)) !== null) {
    if (m.index > last) nodes.push(<TexText key={`t${k++}`} text={text.slice(last, m.index)} />)
    if (m[0].startsWith('$') || m[0].startsWith('\\')) {
      nodes.push(<TexText key={k++} text={m[0]} />)
    } else if (m[1] != null) {
      nodes.push(<strong key={`b${k++}`} className="font-semibold text-ink"><TexText text={m[1]} /></strong>)
    } else if (m[2] != null) {
      nodes.push(<code key={`c${k++}`} className="rounded bg-panel2 px-1 py-px font-mono text-[11px] text-ink">{m[2]}</code>)
    } else if (m[3] != null && m[4] != null) {
      nodes.push(
        <a key={`a${k++}`} href={m[4]} target="_blank" rel="noreferrer"
          className="text-brand underline decoration-brand/40 underline-offset-2 hover:decoration-brand">
          {m[3]}
        </a>,
      )
    } else if (m[5] != null) {
      const key = m[5].replace(/\s+/g, '')
      nodes.push(
        <span key={`g${k++}`}
          className={`mx-0.5 inline-block whitespace-nowrap rounded border px-1 align-baseline text-[10px] leading-4 ${TAG_CLASS[key] ?? 'border-line bg-panel2 text-muted'}`}>
          {m[5]}
        </span>,
      )
    } else if (m[6] != null) {
      nodes.push(<em key={`i${k++}`} className="italic"><TexText text={m[6]} /></em>)
    }
    last = m.index + m[0].length
  }
  if (last < text.length) nodes.push(<TexText key={`t${k++}`} text={text.slice(last)} />)
  return <>{nodes}</>
}

export function NoteView({ text, doc, role }: { text: string; doc: string; role?: string }) {
  const noteLike = role === 'MACHINE_DRAFT' || /^(reading_notes_|learning_|kb_)/.test(doc)
  const { blocks, coverage, covered, chars, tags, tagTotal, locators, toc } = useMemo(() => summarizeNote(text), [text])
  const [mode, setMode] = useState<'note' | 'raw'>(noteLike ? 'note' : 'raw')
  const [copied, setCopied] = useState(false)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch { setCopied(false) }
  }

  const headings = blocks.filter(b => b.t === 'h' && b.level === 2)
  return (
    <div className="space-y-3">
      {/* 状态条: 长度可控 + 呈现切换 */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[10px] text-muted">
        <span className="inline-flex items-center gap-1"><FileText size={11} />{chars.toLocaleString()} 字 · 约 {Math.max(1, Math.round(chars / 400))} 分钟</span>
        <span>可定位标记 {locators} 处</span>
        <span>标签 {tagTotal}</span>
        <span className="ml-auto" />
        <div className="inline-flex overflow-hidden rounded border border-line">
          {([['note', '结构化'], ['raw', 'Markdown 源码']] as const).map(([k, label]) => (
            <button key={k} type="button" onClick={() => setMode(k)} aria-pressed={mode === k}
              className={`px-2 py-0.5 text-[10px] transition-colors ${mode === k ? 'bg-brand/12 text-brand' : 'text-muted hover:text-ink'}`}>
              {label}
            </button>
          ))}
        </div>
        <button type="button" onClick={() => void copy()}
          className="inline-flex items-center gap-1 rounded border border-line px-1.5 py-0.5 text-[10px] text-muted transition-colors hover:text-ink">
          {copied ? <Check size={10} /> : <Copy size={10} />}{copied ? '已复制' : '复制 Markdown'}
        </button>
      </div>

      {/* 笔记合同自检: 八项内容是否齐全, 缺什么直接说 */}
      {noteLike && (
        <div className="rounded-md border border-line bg-panel/60 px-2.5 py-2">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="text-[10px] font-medium text-ink">笔记合同 · 覆盖 {covered}/8</span>
            {covered < 8 && (
              <span className="text-[10px] text-warn">
                缺 {coverage.filter((c) => c.state === 'missing').map((c) => c.label).join('、') || '—'}
              </span>
            )}
            <span className="ml-auto text-[10px] text-muted">
              {tags['待核实'] > 0 ? `待核实 ${tags['待核实']}` : '未标【待核实】'}
            </span>
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1">
            {coverage.map((c) => (
              <span key={c.id} title={`${c.hint}（${c.state === 'ok' ? '有独立小节' : c.state === 'weak' ? '仅在正文出现' : '未检出'}）`}
                className={`inline-flex items-center gap-1 rounded border px-1.5 py-px text-[10px] ${
                  c.state === 'ok'
                    ? 'border-ok/40 bg-ok/5 text-ok'
                    : c.state === 'weak'
                      ? 'border-line bg-panel2 text-muted'
                      : 'border-warn/40 bg-warn/5 text-warn'
                }`}>
                {c.state === 'missing' ? <CircleDashed size={9} /> : <CheckCircle2 size={9} />}
                {c.label}
                {c.state === 'weak' && <span className="opacity-70">·正文</span>}
              </span>
            ))}
          </div>
          {tagTotal > 0 && (
            <div className="mt-1.5 flex flex-wrap gap-x-2 gap-y-1 border-t border-line/60 pt-1.5 text-[10px] text-muted">
              {TAG_NAMES.filter((n) => tags[n] > 0).map((n) => (
                <span key={n} className={`rounded border px-1 ${TAG_CLASS[n]}`}>{n} {tags[n]}</span>
              ))}
              {locators === 0 && <span className="text-warn">关键观点未标原文位置（页/段/引文）</span>}
            </div>
          )}
        </div>
      )}

      {mode === 'raw' ? (
        <pre className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-ink/80">{text}</pre>
      ) : (
        <>
          {toc.length >= 3 && (
            <div className="flex flex-wrap items-center gap-1 border-b border-line/60 pb-2">
              <ListTree size={11} className="text-muted" />
              {toc.map((h, idx) => (
                <button key={`${h.text}-${idx}`} type="button"
                  onClick={() => document.getElementById(`note-h2-${idx}`)?.scrollIntoView({ block: 'start', behavior: 'smooth' })}
                  className="max-w-full truncate rounded border border-line px-1.5 py-px text-[10px] text-muted transition-colors hover:border-brand-dim hover:text-brand">
                  {h.text.replace(/^\d+[.、)]\s*/, '').slice(0, 22)}
                </button>
              ))}
            </div>
          )}
          <article className="space-y-2 break-words text-xs leading-relaxed text-ink/90">
            {blocks.map((b, i) => {
              if (b.t === 'h') {
                if (b.level === 1) {
                  return <h2 key={i} className="mt-4 first:mt-0 text-[15px] font-semibold leading-snug text-ink"><Inline text={b.text} /></h2>
                }
                if (b.level === 2) {
                  const idx = headings.indexOf(b)
                  return (
                    <h3 key={i} id={`note-h2-${idx}`}
                      className="mt-4 flex scroll-mt-2 items-baseline gap-1.5 border-l-2 border-brand/60 pl-2 text-[13px] font-semibold leading-snug text-ink">
                      <span className="min-w-0"><Inline text={b.text} /></span>
                    </h3>
                  )
                }
                return <h4 key={i} className={`mt-2.5 font-semibold text-ink ${b.level === 3 ? 'text-[12.5px]' : 'text-xs'}`}><Inline text={b.text} /></h4>
              }
              if (b.t === 'p') return <p key={i} className="text-ink/90"><Inline text={b.text} /></p>
              if (b.t === 'quote') {
                return (
                  <blockquote key={i} className="rounded border-l-2 border-line bg-panel/60 px-2.5 py-1.5 text-[11px] text-muted">
                    {b.lines.map((l, j) => <p key={j} className="whitespace-pre-wrap">{l ? <Inline text={l} /> : '\u00a0'}</p>)}
                  </blockquote>
                )
              }
              if (b.t === 'ul' || b.t === 'ol') {
                const Tag = b.t === 'ul' ? 'ul' : 'ol'
                return (
                  <Tag key={i} className={`space-y-0.5 pl-4 ${b.t === 'ul' ? 'list-disc' : 'list-decimal'} marker:text-muted`}>
                    {b.items.map((it, j) => (
                      <li key={j} style={{ marginLeft: it.level * 10 }} className="pl-0.5">
                        <Inline text={it.text} />
                      </li>
                    ))}
                  </Tag>
                )
              }
              if (b.t === 'table') {
                return (
                  <div key={i} className="-mx-1 overflow-x-auto">
                    <table className="w-full border-collapse text-[11px]">
                      <thead>
                        <tr className="border-b border-line">
                          {b.head.map((h, j) => (
                            <th key={j} className={`whitespace-nowrap px-2 py-1 text-left font-medium text-muted ${b.align[j] === 'right' ? 'text-right' : b.align[j] === 'center' ? 'text-center' : ''}`}>
                              <Inline text={h} />
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {b.rows.map((r, j) => (
                          <tr key={j} className="border-b border-line/50 align-top last:border-0">
                            {r.map((c, k2) => (
                              <td key={k2} className={`px-2 py-1 text-ink/90 ${b.align[k2] === 'right' ? 'text-right tabular-nums' : b.align[k2] === 'center' ? 'text-center' : ''}`}>
                                <Inline text={c} />
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )
              }
              if (b.t === 'code') return <pre key={i} className="overflow-x-auto rounded border border-line bg-panel2/60 px-2 py-1.5 font-mono text-[10.5px] text-ink/85">{b.lines.join('\n')}</pre>
              return <hr key={i} className="border-line/70" />
            })}
          </article>
        </>
      )}
    </div>
  )
}
