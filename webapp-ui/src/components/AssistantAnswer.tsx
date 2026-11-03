// AI 回复的研究化展示层。
// 模型返回的是 Markdown/半 LaTeX 混合文本。这里先做一个小而确定的
// Markdown 解析，再把标题、结论、公式、表格、代码和风险拆成可读的卡片。
// 不改写原文，不改变对话、送入实验室或回测链路。
import {
  AlertTriangle, BookOpenText, Code2, Route,
} from 'lucide-react'
import { TexText } from './TexText'
import { createContext, useContext, useState } from 'react'
import { answerKind, safeSourceUrl } from '../lib/answerPresentation'
import type { AnswerSource } from '../lib/answerPresentation'
const SourcesContext = createContext<AnswerSource[]>([])

type Block =
  | { kind: 'heading'; level: number; text: string }
  | { kind: 'paragraph'; text: string }
  | { kind: 'list'; ordered: boolean; items: string[] }
  | { kind: 'table'; headers: string[]; rows: string[][] }
  | { kind: 'code'; lang: string; text: string }
  | { kind: 'formula'; text: string }

function splitCells(line: string): string[] {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((x) => x.trim())
}
function isTableDivider(line: string): boolean {
  const cells = splitCells(line)
  return cells.length >= 2 && cells.every((x) => /^:?-{2,}:?$/.test(x))
}

function parseMarkdown(source: string): Block[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n'); const blocks: Block[] = []; let i = 0
  while (i < lines.length) {
    const raw = lines[i]; const line = raw.trim()
    if (!line || /^---+$/.test(line)) { i += 1; continue }
    const fence = line.match(/^```\s*([\w+-]*)\s*$/)
    if (fence) {
      const code: string[] = []; i += 1
      while (i < lines.length && !/^```\s*$/.test(lines[i].trim())) { code.push(lines[i]); i += 1 }
      if (i < lines.length) i += 1
      blocks.push({ kind: 'code', lang: fence[1] || 'text', text: code.join('\n').trim() }); continue
    }
    const heading = line.match(/^(#{1,6})\s+(.+?)\s*#*$/)
    if (heading) { blocks.push({ kind: 'heading', level: heading[1].length, text: heading[2].trim() }); i += 1; continue }
    if (line.startsWith('$$')) {
      const formula: string[] = []; const first = line.slice(2)
      if (first.endsWith('$$')) { blocks.push({ kind: 'formula', text: first.slice(0, -2).trim() }); i += 1; continue }
      if (first) formula.push(first); i += 1
      while (i < lines.length && !lines[i].trim().endsWith('$$')) { formula.push(lines[i]); i += 1 }
      if (i < lines.length) { formula.push(lines[i].trim().replace(/\$\$$/, '')); i += 1 }
      blocks.push({ kind: 'formula', text: formula.join('\n').trim() }); continue
    }
    if (line.startsWith('\\[') && line.endsWith('\\]')) { blocks.push({ kind: 'formula', text: line.slice(2, -2).trim() }); i += 1; continue }
    if (line.includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1].trim())) {
      const headers = splitCells(line); const rows: string[][] = []; i += 2
      while (i < lines.length && lines[i].trim().includes('|') && lines[i].trim()) { rows.push(splitCells(lines[i])); i += 1 }
      blocks.push({ kind: 'table', headers, rows }); continue
    }
    const listMatch = line.match(/^([-*+]\s+|\d+[.)]\s+)/)
    if (listMatch) {
      const ordered = /^\d/.test(listMatch[1]); const items: string[] = []
      while (i < lines.length) {
        const m = lines[i].trim().match(/^([-*+]\s+|\d+[.)]\s+)(.*)$/)
        if (!m || (/^\d/.test(m[1]) !== ordered)) break
        items.push(m[2].trim()); i += 1
      }
      blocks.push({ kind: 'list', ordered, items }); continue
    }
    const paragraph: string[] = [raw.trim()]; i += 1
    while (i < lines.length) {
      const next = lines[i].trim()
      if (!next || /^#{1,6}\s+/.test(next) || /^```/.test(next) || next.startsWith('$$') || next.startsWith('\\[')
          || /^([-*+]\s+|\d+[.)]\s+)/.test(next) || (next.includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1].trim()))) break
      paragraph.push(next); i += 1
    }
    blocks.push({ kind: 'paragraph', text: paragraph.join('\n') })
  }
  return blocks
}

function headingKind(text: string): 'conclusion' | 'risk' | 'evidence' | 'mechanism' | 'suggestion' | 'plain' {
  if (/结论|摘要|核心结果|先看结论/.test(text)) return 'conclusion'
  if (/风险|局限|注意|失败|不确定/.test(text)) return 'risk'
  if (/证据|验证|样本外|回测|历史|数据|胜率/.test(text)) return 'evidence'
  if (/机制|原理|为什么|解释/.test(text)) return 'mechanism'
  if (/建议|下一步|改进|行动|路径/.test(text)) return 'suggestion'
  return 'plain'
}
function headingIcon(kind: ReturnType<typeof headingKind>) {
  if (kind === 'risk') return <AlertTriangle size={14} className="text-warn" aria-hidden />
  if (kind === 'evidence') return <BookOpenText size={14} className="text-muted" aria-hidden />
  if (kind === 'mechanism') return <span className="font-serif text-base text-brand">Σ</span>
  if (kind === 'suggestion') return <Route size={14} className="text-brand" aria-hidden />
  return <BookOpenText size={14} className="text-brand" aria-hidden />
}
function headingTone(kind: ReturnType<typeof headingKind>): string {
  if (kind === 'risk') return 'border-warn/30 bg-warn/5'
  if (kind === 'evidence') return 'border-line bg-panel2/35'
  if (kind === 'mechanism') return 'border-brand-dim/50 bg-brand/5'
  if (kind === 'suggestion') return 'border-brand-dim/50 bg-brand/8'
  return 'border-line bg-panel2/35'
}

function SourceRecord({ source }: { source: AnswerSource }) {
  const href = safeSourceUrl(source.url)
  return <div className="space-y-2 py-2 text-xs leading-6">
    {href ? <a href={href} target="_blank" rel="noopener noreferrer" className="text-brand underline">{source.title || href}</a> : <span>{source.title}</span>}
    <p>{source.excerpt || '没有可核验摘录，请查看原始来源。'}</p>
    <p className="text-muted">{source.pdf_verified ? '原始 PDF 已校验；不代表其支持当前主张。' : '来源记录待核验。'}</p>
    <details><summary className="cursor-pointer text-muted">查看来源记录详情</summary>
      <dl className="break-all"><dt>来源链接</dt><dd>{source.url}</dd>
        {source.evidence_level && <><dt>记录等级</dt><dd>{source.evidence_level}</dd></>}
        {source.pdf_sha256 && <><dt>PDF SHA256</dt><dd>{source.pdf_sha256}</dd></>}
        {source.paper_id && <><dt>论文 ID</dt><dd>{source.paper_id}</dd></>}
        {source.page_store_name && <><dt>页级引文文件</dt><dd>{source.page_store_name}</dd></>}
      </dl>
    </details>
  </div>
}

function InlineText({ text }: { text: string }) {
  const sources = useContext(SourcesContext)
  const parts = text.split(/(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\[[^\]\n]+\]\([^\s)]+\)|\[\d+\])/g).filter(Boolean)
  return <>{parts.map((part, i) => {
    if (/^\*\*[^*]+\*\*$/.test(part) || /^__[^_]+__$/.test(part)) return <strong key={i} className="font-semibold text-ink"><InlineText text={part.slice(2, -2)} /></strong>
    if (/^`[^`]+`$/.test(part)) return <code key={i} className="answer-inline-code">{part.slice(1, -1)}</code>
    const citation = part.match(/^\[(\d+)\]$/)
    const record = citation && sources.find(s => s.n === Number(citation[1]))
    if (record) return <details key={i} className="my-1 rounded border border-line px-2"><summary className="cursor-pointer text-brand">[{record.n}] 查看引用来源</summary><SourceRecord source={record} /></details>
    const link = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/)
    const href = link && safeSourceUrl(link[2])
    if (link && href) return <a key={i} href={href} target="_blank" rel="noopener noreferrer" className="text-brand underline" title="打开链接；链接本身不代表证据已核验">{link[1]}</a>
    return <TexText key={i} text={part} />
  })}</>
}

function renderBlock(block: Block, key: string) {
  if (block.kind === 'heading') {
    const kind = headingKind(block.text)
    return <div key={key} className={`answer-section-heading ${headingTone(kind)}`}><span className="flex items-center gap-1.5">{headingIcon(kind)}<span>{block.text}</span></span></div>
  }
  if (block.kind === 'paragraph') return <div key={key} className="answer-paragraph"><InlineText text={block.text} /></div>
  if (block.kind === 'list') {
    const Tag = block.ordered ? 'ol' : 'ul'
    return <Tag key={key} className={`${block.ordered ? 'list-decimal' : 'list-disc'} answer-list`}>{block.items.map((item, i) => <li key={`${key}-${i}`}><InlineText text={item} /></li>)}</Tag>
  }
  if (block.kind === 'table') return <div key={key} className="answer-table" role="region" tabIndex={0} aria-label="对比表，可横向滚动"><table><thead><tr>{block.headers.map((h, i) => <th key={`${key}-h-${i}`}><InlineText text={h} /></th>)}</tr></thead><tbody>{block.rows.map((row, r) => <tr key={`${key}-r-${r}`}>{block.headers.map((_, c) => <td key={`${key}-${r}-${c}`}><InlineText text={row[c] ?? ''} /></td>)}</tr>)}</tbody></table></div>
  if (block.kind === 'formula') return <div key={key} className="answer-formula-block"><div className="mb-1 flex items-center gap-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-brand"><span className="font-serif text-base">Σ</span>公式</div><TexText text={`$$${block.text}$$`} /></div>
  return <div key={key} className="answer-code"><div className="mb-1 flex items-center gap-1 text-[10px] uppercase tracking-[0.12em] text-muted"><Code2 size={12} />{block.lang || 'code'}</div><pre><code>{block.text}</code></pre></div>
}

export function AssistantAnswer({ text, question = '', sources = [] }: { text: string; question?: string; sources?: AnswerSource[] }) {
  const [showOriginal, setShowOriginal] = useState(false)
  const source = String(text ?? '').trim(); if (!source) return null
  const blocks = parseMarkdown(source)
  const kind = answerKind(question)
  // Keep every block, including long opening paragraphs and qualification text.
  // Numerical prose is never promoted to measured-result cards.
  return <SourcesContext.Provider value={sources}><div className="assistant-answer space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2 text-xs text-muted">
      <span>{kind}{sources.length > 0 ? ` · ${sources.length} 条来源记录，支持关系待核验` : ''}</span>
      <button type="button" aria-pressed={showOriginal} onClick={() => setShowOriginal(v => !v)} className="rounded px-2 py-1 text-brand hover:bg-panel2 focus-visible:outline-2 focus-visible:outline-brand">{showOriginal ? '返回排版阅读' : '查看完整原文'}</button>
    </div>
    {showOriginal ? <pre className="whitespace-pre-wrap break-words text-sm leading-7">{source}</pre> : <div className="answer-body">{blocks.map((block, i) => renderBlock(block, `${block.kind}-${i}`))}</div>}
    {sources.length > 0 && <details className="border-t border-line pt-2"><summary className="cursor-pointer text-xs text-brand">查看本轮来源记录（{sources.length}）</summary>
      <p className="mt-2 text-xs text-muted">引用编号可展开对应记录。记录来自本轮可用来源快照；文件校验不等于主张或策略效果通过验证。</p>
      {sources.map((s, i) => <section key={`${s.n}-${i}`} className="border-b border-line py-2"><div className="text-xs text-muted">[{s.n}]</div><SourceRecord source={s} /></section>)}
    </details>}
  </div></SourcesContext.Provider>
}
