import { ChevronRight } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import type { ChatEvent, ChatPaperQuote, ChatProgressRecord, ChatToolStep } from '../lib/api'
import { StrategyEvidence } from './StrategyScope'

const actions: Record<string, string> = {
  search_papers: '检索论文', random_paper: '寻找相关论文', fetch_url: '读取网页',
  download_paper_pdf: '获取或复用论文 PDF', read_paper_section: '阅读论文段落',
  locate_paper_quotes: '定位原文证据', assess_financial_entailment: '核验论文与研究假设的关联',
  list_factor_history: '查阅因子研究历史', list_skills: '查看可用研究方法',
  read_skill: '读取研究方法', read_skill_resource: '读取方法资料',
  save_digest: '保存知识摘要', validate_formula: '校验因子表达式',
  mine_factor: '执行因子验证', gen_strategy_code: '生成策略代码',
  run_truncation_demo: '检查时间截断', reply: '整理回答',
  search_runs: '查询研究台账', get_run_detail: '读取实验详情',
  get_run_evaluation: '读取实验评价', find_factors: '查找因子',
  get_factor: '读取因子定义', get_data_manifest: '读取数据清单',
  search_project: '检索项目源码', read_project_source: '读取项目源码',
  get_runtime_evidence: '核对运行态版本',
}
import { secondsDuration } from '../lib/duration'

type ToolReceipt = Extract<ChatEvent, { type: 'tool' }>
type Source = Extract<ChatEvent, { type: 'sources' }>['items'][number]

export function sourceReadStatus(source: Source): string {
  if (source.pdf_verified) return 'PDF 已校验'
  if (source.web_read) return '已在线读取正文'
  if (source.abstract_only) return '仅取得摘要'
  return '来源待核验'
}

function toolDuration(ms: number): string {
  return ms < 1000 ? ms + ' 毫秒' : (ms / 1000).toFixed(1) + ' 秒'
}

function stepDetails(step: ChatToolStep): string[] {
  const details: string[] = []
  if (step.source != null) details.push('来源 ' + step.source)
  if (step.query) details.push('检索词 ' + step.query)
  if (step.candidates != null) details.push('候选 ' + step.candidates)
  if (step.accepted != null) details.push('匹配 ' + step.accepted)
  if (step.displayed != null) details.push('返回 ' + step.displayed)
  if (step.duplicates != null) details.push('重复 ' + step.duplicates)
  if (step.mismatches != null) details.push('不匹配 ' + step.mismatches)
  if (step.page != null) details.push('PDF 第 ' + step.page + ' 页')
  if (step.start != null && step.end != null) {
    details.push('字符范围 [' + step.start + ', ' + step.end + ')' + (step.total != null ? ' / ' + step.total : ''))
  } else if (step.characters != null) {
    details.push(step.characters + ' 字符')
  }
  return details
}

type Excerpt = { quote: ChatPaperQuote; relocated: boolean }

function QuotePassage({ item }: { item: Excerpt }) {
  const { quote, relocated } = item
  return <figure className="my-2 min-w-0 rounded-lg border border-line bg-panel px-3 py-2 text-sm">
    <figcaption className="mb-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
      <span className="rounded bg-warn/10 px-1.5 py-0.5 font-medium text-warn">未复核</span>
      <span className="font-medium text-ink">PDF 第 {quote.page_number} 页</span>
      {relocated && <span className="text-muted">从本地原文重新定位</span>}
    </figcaption>
    <blockquote className="select-text whitespace-pre-wrap break-words leading-6 text-ink"
      style={{overflowWrap:'anywhere'}}>{quote.quote}</blockquote>
    <details className="mt-1 text-xs text-muted">
      <summary className="cursor-pointer py-1">定位详情</summary>
      <p>引文由程序选取。页码和字符位置用于回查，是否支持相关结论仍需人工复核。</p>
      <pre className="my-1 max-w-full select-text whitespace-pre-wrap break-all font-mono"
        dir="ltr">{JSON.stringify(quote, null, 2)}</pre>
    </details>
  </figure>
}

function QuotePassages({ items }: { items: Excerpt[] }) {
  if (!items.length) return null
  return <div className="min-w-0" role="group" aria-label="未复核的原文节选">
    <QuotePassage key={quoteKey(items[0].quote)} item={items[0]} />
    {items.length > 1 && <details>
      <summary className="cursor-pointer py-1 text-xs text-brand">查看其余 {items.length - 1} 段原文</summary>
      {items.slice(1).map(item => <QuotePassage key={quoteKey(item.quote)} item={item} />)}
    </details>}
  </div>
}

function quoteKey(quote: ChatPaperQuote) {
  return [quote.pdf_sha256,quote.page_number,...quote.quote_offsets].join('-')
}

function readingExcerpts(receipts: ChatEvent[]): Excerpt[] {
  const hits = new Map<string,Excerpt>()
  for (let i=receipts.length-1; i>=0; i--) {
    const e = receipts[i]
    if (e.type !== 'tool' || e.action !== 'locate_paper_quotes' || !e.ok || !Array.isArray(e.quotes)) continue
    for (const quote of e.quotes) {
      if (!quote?.quote || !Array.isArray(quote.quote_offsets) || !Number.isInteger(quote.page_number)) continue
      const key = quoteKey(quote)
      if (!hits.has(key)) hits.set(key, { quote, relocated: !!e.quote_relocated })
    }
  }
  return [...hits.values()]
}

export function ToolReceiptDetails({ event }: { event: ToolReceipt }) {
  return <div className="space-y-1.5 break-words pl-3">
    {event.detail && <p>请求 {event.detail}</p>}
    {event.quotes?.length ? <QuotePassages items={readingExcerpts([event])} />
      : event.preview && <p className="whitespace-pre-wrap">{event.preview.startsWith('[页级引文候选')
        ? '未复核 · 这条旧记录没有保留完整原文。' : event.preview}</p>}
    {!!event.steps?.length && <ol className="space-y-2" aria-label="各来源和处理步骤">
      {event.steps.map((step, index) => <li key={index} className="border-l border-line pl-2">
        <p className="font-medium text-ink/90">
          {[step.phase, step.provider, step.status, step.dur_ms != null ? toolDuration(step.dur_ms) : ''].filter(Boolean).join(' · ')}
        </p>
        {stepDetails(step).length > 0 && <p>{stepDetails(step).join(' · ')}</p>}
        {step.reason && <p>原因 {step.reason}</p>}
        {step.next && <p>后续 {step.next}</p>}
      </li>)}
    </ol>}
  </div>
}

export function ChatProgress({ record }: { record: ChatProgressRecord }) {
  const [open, setOpen] = useState(false)
  const [elapsed, setElapsed] = useState({key:'', ms:0})
  const key = JSON.stringify([record.id, record.elapsed_ms, record.status])
  const extra = elapsed.key === key ? elapsed.ms : 0
  const running = record.status === 'running'
  useEffect(() => {
    if (!running) return
    const start = performance.now()
    const timer = window.setInterval(() => setElapsed({key, ms: performance.now() - start}), 1000)
    return () => window.clearInterval(timer)
  }, [key, running])
  const events = record.events
  const excerpts = useMemo(() => readingExcerpts(events), [events])
  const latest = [...events].reverse().find(e => e.type === 'tool_start' || e.type === 'tool')
  const latestEvent = events.at(-1)
  const recovering = latestEvent?.type === 'model' && ['retry','resume'].includes(latestEvent.status)
  const phase = running
    ? recovering ? latestEvent.detail : latest?.type === 'tool_start' ? `正在${actions[latest.action] || '执行研究工具'}` : '正在整理信息与生成回答'
    : record.status === 'stopped' ? '已中断' : record.status === 'error' ? '调用失败' : '处理完成'
  const modelEvents = events.filter(e => e.type === 'model')
  const receipts = events.filter(e => e.type === 'tool')
  const sources = [...events].reverse().find(e => e.type === 'sources')
  const documents = sources?.type === 'sources' ? [...new Set(sources.items.map(s => s.rag_doc).filter(Boolean))] : []
  return <section className="pl-7 text-sm text-muted" aria-label="本轮处理过程">
    {events.filter(e => e.type === 'strategy_observation').map((e, i) => e.type === 'strategy_observation' && <StrategyEvidence key={i} result={e.result} />)}
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
      className="inline-flex min-h-9 flex-wrap items-center gap-2 rounded py-1 pr-2 text-left hover:text-ink">
      <span>{phase} · 用时 {secondsDuration(record.elapsed_ms + (running ? extra : 0))}</span>
      <ChevronRight size={16} aria-hidden className={`shrink-0 transition-transform ${open ? 'rotate-90' : ''}`} />
    </button>
    <QuotePassages items={excerpts} />
    {open && <div className="mt-1 space-y-3 border-l border-line pl-3 pb-2 text-xs leading-6">
      <p>用时包含模型响应、检索和工具执行。{record.first_text_ms != null && '首段正文耗时 ' + toolDuration(record.first_text_ms) + '。'}</p>
      {!!modelEvents.length && <ol className="space-y-1" aria-label="模型请求与恢复记录">
        {modelEvents.map((event, index) => <li key={index}>
          {event.ts?.split(' ').at(-1)} · {event.detail || '模型已返回'} · {toolDuration(event.dur_ms)}
          {event.first_text_ms != null && ' · 首段正文 ' + toolDuration(event.first_text_ms)}
          {!!event.wait_ms && ' · 重试前等待 ' + toolDuration(event.wait_ms)}
        </li>)}
      </ol>}
      {latest?.type === 'tool_start' && running && <p role="status">正在{actions[latest.action] || latest.action}{latest.detail ? `：${latest.detail}` : ''}</p>}
      {receipts.length ? <ol className="space-y-1.5" aria-label="工具执行顺序">
        {receipts.map((event, index) => <li key={index}>
          <details className="rounded border border-line bg-panel p-2">
            <summary className="cursor-pointer">
              {actions[event.action] || event.action} · {event.cached ? '复用结果' : event.ok ? '已返回' : '失败或无结果'} · {toolDuration(event.dur_ms)}
            </summary>
            <ToolReceiptDetails event={event} />
          </details>
        </li>)}
      </ol> : <p>尚无工具返回记录。</p>}
      <div><p className="font-medium text-ink">论文与网页来源（含历史复用）</p>
        {sources?.type === 'sources' && sources.items.length ? <ul>{sources.items.map((s, i) => <li key={`${s.url}-${i}`}>
          {/^(https?):\/\//i.test(s.web_url || s.url) ? <a href={s.web_url || s.url} target="_blank" rel="noreferrer" className="text-brand underline underline-offset-2">{s.title || s.url}</a> : <span>{s.title || '未命名来源'}</span>}
          <span> · {sourceReadStatus(s)}{s.web_read && s.web_text_chars ? ' · 提取 ' + s.web_text_chars + ' 字符' : ''}</span>
        </li>)}</ul> : <p>本轮未记录论文或网页检索结果。</p>}
      </div>
      <div><p className="font-medium text-ink">关联知识文档</p>
        {documents.length ? <ul>{documents.map(d => <li className="break-all" key={d}>{d}</li>)}</ul> : <p>本轮未记录知识卡片或知识文档。</p>}
      </div>
    </div>}
  </section>
}
