import '../styles/research-reading.css'
// AI 回复的研究化展示层。
// 模型返回的是 Markdown/半 LaTeX 混合文本。这里先做一个小而确定的
// Markdown 解析，再把标题、结论、公式、表格、代码和风险拆成可读的卡片。
// 不改写原文，不改变对话、送入实验室或回测链路。
import {
  AlertTriangle, BookOpenText, Code2, Route,
} from 'lucide-react'
import { TexText } from './TexText'
import { parseMarkdown } from '../lib/answerMarkdown'
import type { Block } from '../lib/answerMarkdown'
import { answerText } from '../lib/answerText'
import { createContext, useContext, useState, useId, useMemo } from 'react'
import { answerKind, safeSourceUrl, citationSource, filterSources } from '../lib/answerPresentation'
import { answerReport, answerReportMarkdown, unresolvedCitations } from '../lib/answerReport'
import type { AnswerSource } from '../lib/answerPresentation'
const SourcesContext = createContext<AnswerSource[]>([])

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
  const href = safeSourceUrl(source.web_url || source.url)
  return <div className="answer-source-record space-y-2 py-2 text-xs leading-6">
    {href ? <a href={href} target="_blank" rel="noopener noreferrer" className="text-brand underline">{source.title || href}</a> : <span>{source.title}</span>}
    <p>{source.excerpt || '没有可核验摘录，请查看原始来源。'}</p>
    <p className="answer-source-status text-muted">{source.pdf_verified ? 'PDF 已校验。原件可核对，不代表其支持当前主张。' : source.web_read ? '已在线读取正文节选。' : source.abstract_only ? '仅取得摘要。' : '来源记录待核验。'}</p>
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
  const parts = text.split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^$\n]+?\$|\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\[[^\]\n]+\]\([^\s)]+\)|\[\d+\])/g).filter(Boolean)
  return <>{parts.map((part, i) => {
    if (/^(?:\$|\\\[|\\\()/.test(part)) return <TexText key={i} text={part} />
    if (/^\*\*[^*]+\*\*$/.test(part) || /^__[^_]+__$/.test(part)) return <strong key={i} className="font-semibold text-ink"><InlineText text={part.slice(2, -2)} /></strong>
    if (/^`[^`]+`$/.test(part)) return <code key={i} className="answer-inline-code">{part.slice(1, -1)}</code>
    const citation = part.match(/^\[(\d+)\]$/)
    const record = citation && citationSource(Number(citation[1]), sources)
    if (record) return <details key={i} className="my-1 rounded border border-line px-2"><summary className="cursor-pointer text-brand">[{record.n}] 查看引用来源</summary><SourceRecord source={record} /></details>
    if (citation && sources.length) return <span key={i} className="text-warn" title="此编号未匹配到本轮唯一来源，支持关系待核对">{part}（来源待匹配）</span>
    const link = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/)
    const href = link && safeSourceUrl(link[2])
    if (link && href) return <a key={i} href={href} target="_blank" rel="noopener noreferrer" className="text-brand underline" title="打开链接；链接本身不代表证据已核验">{link[1]}</a>
    return <TexText key={i} text={part} />
  })}</>
}

function renderBlock(block: Block, key: string, headingId?: string) {
  if (block.kind === 'quote') return <blockquote key={key} className="answer-quote">{block.blocks.map((b, i) => renderBlock(b, `${key}-${i}`))}</blockquote>
  if (block.kind === 'heading') {
    const kind = headingKind(block.text)
    const Heading = `h${Math.min(Math.max(block.level + 1, 3), 6)}` as 'h3' | 'h4' | 'h5' | 'h6'
    return <Heading key={key} id={headingId} tabIndex={-1} className={`answer-section-heading ${headingTone(kind)}`}><span className="flex items-center gap-1.5">{headingIcon(kind)}<span>{block.text}</span></span></Heading>
  }
  if (block.kind === 'paragraph') return <div key={key} className="answer-paragraph"><InlineText text={block.text} /></div>
  if (block.kind === 'list') {
    const Tag = block.ordered ? 'ol' : 'ul'
    return <Tag key={key} className={`${block.ordered ? 'list-decimal' : 'list-disc'} answer-list`}>{block.items.map((item, i) => <li key={`${key}-${i}`}><InlineText text={item} /></li>)}</Tag>
  }
  if (block.kind === 'table') return <div key={key} className="answer-table" role="region" tabIndex={0} aria-label="对比表，可横向滚动"><table><thead><tr>{block.headers.map((h, i) => <th key={`${key}-h-${i}`}><InlineText text={h} /></th>)}</tr></thead><tbody>{block.rows.map((row, r) => <tr key={`${key}-r-${r}`}>{block.headers.map((_, c) => <td key={`${key}-${r}-${c}`}><InlineText text={row[c] ?? ''} /></td>)}</tr>)}</tbody></table></div>
  if (block.kind === 'formula') return <div key={key} className="answer-formula-block" role="region" tabIndex={0} aria-label="公式，可横向滚动"><div className="mb-1 flex items-center gap-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-brand"><span className="font-serif text-base">Σ</span>公式</div><TexText text={`$$${block.text}$$`} /></div>
  return <div key={key} className="answer-code" role="region" tabIndex={0} aria-label="代码，可横向滚动"><div className="mb-1 flex items-center gap-1 text-[10px] uppercase tracking-[0.12em] text-muted"><Code2 size={12} />{block.lang || 'code'}</div><pre><code>{block.text}</code></pre></div>
}

export function ResearchText({ text }: { text: string }) {
  return <div className="min-w-0 space-y-2 break-words">{parseMarkdown(text).map((block, i) => renderBlock(block, String(i)))}</div>
}

export function AssistantAnswer({ text, question = '', sources = [], model = '', repliedAt = '', annotate }: { text: string; question?: string; sources?: AnswerSource[]; model?: string; repliedAt?: string; annotate?: (body: React.ReactNode, view: 'plain' | 'formatted') => React.ReactNode }) {
  const answerId = useId()
  const [showOriginal, setShowOriginal] = useState(false)
  const [sourceQuery, setSourceQuery] = useState('')
  const [exportError, setExportError] = useState('')
  const original = String(text ?? '').trim()
  const { text: source, notice } = useMemo(() => answerText(original), [original])
  const blocks = useMemo(() => parseMarkdown(source), [source])
  const headings = blocks.flatMap((block, i) => block.kind === 'heading' ? [{text:block.text, id:`${answerId}-section-${i}`}] : [])
  const kind = answerKind(question)
  const missing = useMemo(() => unresolvedCitations(source, sources), [source, sources])
  const visibleSources = useMemo(() => filterSources(sources, sourceQuery), [sources, sourceQuery])
  function exportAnswer(format: 'md' | 'json') {
    try {
      setExportError('')
      const requestedAt = new Date()
      const report = answerReport(original, question, sources, requestedAt.toISOString(), { model, replied_at: repliedAt })
      const data = format === 'md' ? answerReportMarkdown(report) : JSON.stringify(report, null, 2)
      const url = URL.createObjectURL(new Blob([data], { type: format === 'md' ? 'text/markdown;charset=utf-8' : 'application/json;charset=utf-8' }))
      const link = document.createElement('a')
      link.href = url; link.download = `chat-answer-${requestedAt.getTime()}.${format}`
      link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch { setExportError('导出未完成，可查看完整原文后复制保存。') }
  }
  // Keep every block, including long opening paragraphs and qualification text.
  // Numerical prose is never promoted to measured-result cards.
  const body = useMemo(() => showOriginal ? <pre className="whitespace-pre-wrap break-words text-sm leading-7">{original}</pre> : <div className="answer-body">{blocks.map((block, i) => renderBlock(block, `${block.kind}-${i}`, `${answerId}-section-${i}`))}</div>,
    [showOriginal, original, blocks, answerId])
  if (!original) return null
  return <SourcesContext.Provider value={sources}><div className="assistant-answer space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2 text-xs text-muted">
      <span>{kind}{sources.length > 0 ? ` · ${sources.length} 条来源记录，支持关系待核验` : ''}</span>
      <button type="button" aria-pressed={showOriginal} onClick={() => setShowOriginal(v => !v)} className="rounded px-2 py-1 text-brand hover:bg-panel2 focus-visible:outline-2 focus-visible:outline-brand">{showOriginal ? '返回排版阅读' : '查看完整原文'}</button>
    </div>
    {notice && <p className="text-xs text-muted">{notice}</p>}
    {sources.length === 0 && ['因子假设', '结果分析'].includes(kind) && <p role="note" className="text-sm text-muted">本条回答未绑定可回读的来源记录，正文中的证据或效果主张仍待核对。</p>}
    {missing.length > 0 && <p role="note" className="text-sm text-warn">引用 {missing.map(n => `[${n}]`).join('、')} 未匹配到本轮唯一来源，相关支持关系待核对。</p>}
    {!showOriginal && headings.length >= 3 && <details className="answer-outline"><summary>本条回答目录 · {headings.length} 个章节</summary><nav aria-label="本条回答章节"><ol>{headings.map(h=><li key={h.id}><a href={`#${h.id}`} onClick={e=>{e.preventDefault(); const target=document.getElementById(h.id); target?.scrollIntoView({block:'start'}); target?.focus({preventScroll:true})}}>{h.text}</a></li>)}</ol></nav></details>}
    {annotate ? annotate(body, showOriginal ? 'plain' : 'formatted') : body}
    {sources.length > 0 && <details className="border-t border-line pt-2"><summary className="cursor-pointer text-xs text-brand">查看本轮来源记录（{sources.length}）</summary>
      <p className="mt-2 text-xs text-muted">引用编号可展开对应记录。记录来自本轮可用来源快照；文件校验不等于主张或策略效果通过验证。</p>
      <label className="my-3 block text-sm">查找本轮来源<input type="search" value={sourceQuery} onChange={e => setSourceQuery(e.target.value)} placeholder="输入标题、链接或摘录关键词" className="mt-2 block w-full rounded border border-line bg-panel px-3 py-2 text-ink" /></label>
      <p className="text-xs text-muted">显示 {visibleSources.length} / {sources.length} 条来源</p>
      {!visibleSources.length && <p className="py-3 text-sm text-muted">没有匹配的来源，可清空关键词后重试。</p>}
      {visibleSources.map((s, i) => <section key={`${s.n}-${i}`} className="border-b border-line py-2"><div className="text-xs text-muted">[{s.n}]</div><SourceRecord source={s} /></section>)}
    </details>}
    <div className="flex flex-wrap gap-3 border-t border-line pt-3 text-xs">
      <button type="button" onClick={() => exportAnswer('md')} className="rounded px-2 py-2 text-brand hover:bg-panel2">导出回答与来源</button>
      <button type="button" onClick={() => exportAnswer('json')} className="rounded px-2 py-2 text-muted hover:bg-panel2">导出结构化记录</button>
    </div>
    {exportError && <p role="alert" className="text-sm text-warn">{exportError}</p>}
  </div></SourcesContext.Provider>
}
