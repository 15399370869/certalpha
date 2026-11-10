import { ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { ChatProgressRecord } from '../lib/api'
import { StrategyEvidence } from './StrategyScope'

const actions: Record<string, string> = {
  search_papers: '检索论文', random_paper: '寻找相关论文', fetch_url: '读取网页',
  download_paper_pdf: '下载并校验论文', read_paper_section: '阅读论文段落',
  locate_paper_quotes: '定位原文证据', assess_financial_entailment: '核验论文与研究假设的关联',
  list_factor_history: '查阅因子研究历史', list_skills: '查看可用研究方法',
  read_skill: '读取研究方法', read_skill_resource: '读取方法资料',
  save_digest: '保存知识摘要', validate_formula: '校验因子表达式',
  mine_factor: '执行因子验证', gen_strategy_code: '生成策略代码',
  run_truncation_demo: '检查时间截断', reply: '整理回答',
}
export function secondsDuration(ms: number): string {
  const s = Math.max(0, Math.ceil(Number.isFinite(ms) ? ms / 1000 : 0))
  return `${s >= 3600 ? `${Math.floor(s / 3600)}小时 ` : ''}${s >= 60 ? `${Math.floor(s / 60) % 60}分 ` : ''}${s % 60}秒`
}

export function ChatProgress({ record }: { record: ChatProgressRecord }) {
  const [open, setOpen] = useState(false)
  const [extra, setExtra] = useState(0)
  const running = record.status === 'running'
  useEffect(() => {
    setExtra(0)
    if (!running) return
    const start = performance.now()
    const timer = window.setInterval(() => setExtra(performance.now() - start), 1000)
    return () => window.clearInterval(timer)
  }, [record.id, record.elapsed_ms, running])
  const events = record.events
  const latest = [...events].reverse().find(e => e.type === 'tool_start' || e.type === 'tool')
  const phase = running
    ? latest?.type === 'tool_start' ? `正在${actions[latest.action] || '执行研究工具'}` : '正在整理信息与生成回答'
    : record.status === 'stopped' ? '已中断' : record.status === 'error' ? '调用失败' : '处理完成'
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
    {open && <div className="mt-1 space-y-3 border-l border-line pl-3 pb-2 text-xs leading-6">
      <p>处理摘要来自实际工具记录；用时包含模型响应、检索和工具执行。</p>
      {latest?.type === 'tool_start' && running && <p role="status">正在{actions[latest.action] || latest.action}{latest.detail ? `：${latest.detail}` : ''}</p>}
      {receipts.length ? <ol className="space-y-1">{receipts.map((e, i) => e.type === 'tool' && <li key={i}>
        <details><summary className="cursor-pointer">{actions[e.action] || e.action} · {e.ok ? '已返回' : '失败或无结果'} · {secondsDuration(e.dur_ms)}</summary>
          <p className="whitespace-pre-wrap break-words pl-3">{e.preview || '未记录结果摘要'}</p>
        </details>
      </li>)}</ol> : <p>尚无工具返回记录。</p>}
      <div><p className="font-medium text-ink">论文与网页来源（含历史复用）</p>
        {sources?.type === 'sources' && sources.items.length ? <ul>{sources.items.map((s, i) => <li key={`${s.url}-${i}`}>
          {/^(https?):\/\//i.test(s.url) ? <a href={s.url} target="_blank" rel="noreferrer" className="text-brand underline underline-offset-2">{s.title || s.url}</a> : <span>{s.title || '未命名来源'}</span>}
          <span> · {s.pdf_verified ? 'PDF 已校验' : '待核验'}</span>
        </li>)}</ul> : <p>本轮未记录论文或网页检索结果。</p>}
      </div>
      <div><p className="font-medium text-ink">关联知识文档</p>
        {documents.length ? <ul>{documents.map(d => <li className="break-all" key={d}>{d}</li>)}</ul> : <p>本轮未记录知识卡片或知识文档。</p>}
      </div>
    </div>}
  </section>
}
