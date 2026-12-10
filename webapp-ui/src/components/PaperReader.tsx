import { ResearchText } from './AssistantAnswer'
import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { PaperReading, PaperReadingFinding, PaperReadingJob } from '../lib/api'

const button = 'rounded border border-line px-3 py-1.5 text-xs hover:border-brand-dim hover:text-brand disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-brand'

export function PaperReader({ doc, pdf, mode, comparison = false, onComparisonChange }: {
  doc: string; pdf: string; mode: 'reader' | 'summary' | 'outline' | 'method'
  comparison?: boolean; onComparisonChange?: (value: boolean) => void
}) {
  const [reader, setReader] = useState<PaperReading | null>(null)
  const [job, setJob] = useState<PaperReadingJob>({})
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const [requestId, setRequestId] = useState(0)
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState('')
  const [page, setPage] = useState(1)
  const [query, setQuery] = useState('')
  const [zoom, setZoom] = useState(100)

  useEffect(() => {
    let alive = true
    api.chatModels().then(s => {
      if (alive) { setModels([...new Set([s.current, ...(s.models || [])])]); setModel(s.current) }
    }).catch(() => {})
    return () => { alive = false }
  }, [doc])

  useEffect(() => {
    if (reader?.model && models.includes(reader.model)) setModel(reader.model)
  }, [reader?.model, models])

  useEffect(() => {
    let alive = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const refresh = async () => {
      try {
        const result = await api.ragReader(doc)
        if (!alive) return
        if (result.error) setError(result.error)
        else {
          setReader(result.reader ?? null); setJob(result.job ?? {}); setError('')
        }
        if (result.job?.running) timer = setTimeout(refresh, 5000)
      } catch { if (alive) setError('读取失败，请检查工作台连接后刷新。') }
      finally { if (alive) setLoading(false) }
    }
    void refresh()
    return () => { alive = false; clearTimeout(timer) }
  }, [doc, requestId])

  const start = async (singlePage = false) => {
    setStarting(true); setError('')
    try {
      const result = await api.ragReaderStart(doc, singlePage ? page : undefined, model || undefined)
      if (result.error) setError(result.error)
      else { setJob(result.job ?? {}); setRequestId(v => v + 1) }
    } catch { setError('任务提交失败，请检查工作台连接后重试。') }
    finally { setStarting(false) }
  }
  const sourceLink = (id: string) => {
    const block = reader?.blocks.find(b => b.id === id)
    return block ? <a key={id} className="mr-3 inline-block text-brand underline underline-offset-2"
      href={`${api.ragPdfUrl(pdf)}#page=${block.page}`} target="_blank" rel="noreferrer"
      title={block.original}>p.{block.page} · {id}</a> : null
  }
  const findings = (items: PaperReadingFinding[]) => <div className="space-y-5">
    {items.map((item, i) => <section key={i} className="border-b border-line/60 pb-4">
      <div className="mb-1 flex flex-wrap items-center gap-2"><h3 className="font-semibold">{item.topic}</h3>
        <span className="text-[11px] text-muted">{item.kind} · 待核对</span></div>
      <p className="whitespace-pre-wrap text-sm leading-7">{item.text === 'NOT_STATED' ? '已读取材料未报告，待补全' : item.text}</p>
      <div className="mt-2 text-[11px]">{item.refs.map(sourceLink)}</div>
    </section>)}
  </div>
  const exportFile = (format: 'md' | 'json') => {
    if (!reader) return
    const text = format === 'json' ? JSON.stringify(reader, null, 2) : [
      `# ${reader.title}`, `PDF SHA256: ${reader.pdf_sha256}`, `状态: ${reader.status} · ${reader.model}`,
      ...reader.notes, `无文本页面: ${reader.empty_pages.join(', ') || '无'}`,
      ...reader.blocks.map(b => `\n<a id="${b.id}"></a>\n**Source:** p.${b.page} · ${b.id}\n\n**Original:** ${b.original}\n\n**译文 / Translation:** ${b.translation || '[待翻译]'}\n\n${b.notes || ''}\n${(b.checks || []).join('\n')}`),
      '\n## 术语表', ...reader.glossary.map(g => `- ${g.term}: ${g.translation}`),
    ].join('\n\n')
    const url = URL.createObjectURL(new Blob([text], { type: format === 'json' ? 'application/json;charset=utf-8' : 'text/markdown;charset=utf-8' }))
    const a = document.createElement('a'); a.href = url; a.download = `paper-${reader.pdf_sha256.slice(0, 12)}.${format}`; a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  if (loading) return <p className="py-6 text-muted" role="status">正在核对 PDF 与页级原文…</p>
  const done = reader?.blocks.filter(b => b.translation).length ?? 0
  const total = reader?.blocks.length ?? 0
  const busy = starting || job.running
  const blocks = reader?.blocks.filter(b => b.page === page && (!query || (b.translation || '').toLowerCase().includes(query.toLowerCase()))) ?? []
  return <div className="min-w-0 space-y-4 break-words">
    {(mode !== 'reader' || comparison) && <div className="flex flex-wrap items-center gap-2">
      {models.length > 0 && <label className="text-xs">本次阅读模型 <select aria-label="本次阅读模型" disabled={busy}
        value={model} onChange={e => setModel(e.target.value)} className="max-w-full rounded border border-line bg-bg p-1.5">
        {models.map(m => <option key={m} value={m}>{m}</option>)}
      </select></label>}
      <button className={button} disabled={busy || !reader} onClick={() => void start()}>
        {busy ? '正在处理…' : done ? '继续全文翻译与解读' : '生成全文对照与解读'}
      </button>
      {mode === 'reader' && <button className={button} disabled={busy || !reader} onClick={() => void start(true)}>仅翻译当前页</button>}
      {reader && <span className="text-xs text-muted">已译 {done}/{total} 块 · 共 {reader.page_count} 页 · {reader.model}</span>}
    </div>}
    {job.running && <p role="status" className="text-xs text-brand">{job.phase}{job.page ? ` · 第 ${job.page} 页` : ''}。逐批保存，离开页面后继续运行。</p>}
    {(error || job.error) && <p role="alert" className="rounded border border-warn/40 px-3 py-2 text-xs text-warn">{error || job.error}</p>}
    {!reader && mode === 'reader' && pdf && <object data={api.ragPdfUrl(pdf)} type="application/pdf" className="h-[75vh] w-full"><a href={api.ragPdfUrl(pdf)}>打开 PDF 原件</a></object>}
    {reader && <>
      <p className="text-xs leading-6 text-muted">机器翻译与解读，尚未人工复核。页码链接可打开 PDF 核对；图表、公式与抽取顺序以原 PDF 为准。
        {reader.empty_pages.length > 0 && ` 第 ${reader.empty_pages.join('、')} 页无可抽取文本，需 OCR 或人工核对。`}</p>
      {mode === 'reader' && <>
        <div className="flex flex-wrap items-center gap-2 border-y border-line py-3">
          <button className={button} disabled={page <= 1} onClick={() => setPage(page - 1)}>上一页</button>
          <label className="text-xs">页码 <select aria-label="论文页码" className="rounded border border-line bg-bg p-1.5" value={page} onChange={e => setPage(Number(e.target.value))}>
            {Array.from({ length: reader.page_count }, (_, i) => <option key={i} value={i + 1}>{i + 1}</option>)}
          </select></label>
          <button className={button} disabled={page >= reader.page_count} onClick={() => setPage(page + 1)}>下一页</button>
          <label className="text-xs">阅读方式 <select aria-label="PDF 阅读方式" value={comparison ? 'both' : 'original'} onChange={e => onComparisonChange?.(e.target.value === 'both')} className="rounded border border-line bg-bg p-1.5 text-xs">
            <option value="original">仅 PDF 原件</option><option value="both">中英文对照</option>
          </select></label>
          <label className="text-xs">缩放 <select aria-label="PDF 缩放" value={zoom} onChange={e => setZoom(Number(e.target.value))} className="rounded border border-line bg-bg p-1.5">
            {[100, 125, 150, 200].map(n => <option key={n} value={n}>{n}%</option>)}
          </select></label>
          <a className={button} href={`${api.ragPdfUrl(pdf)}#page=${page}`} target="_blank" rel="noreferrer">打开原 PDF</a>
          {comparison && <input aria-label="搜索当前页译文" placeholder="搜索当前页译文" className="min-w-0 rounded border border-line bg-bg px-2 py-1.5 text-xs" value={query} onChange={e => setQuery(e.target.value)} />}
          <button className={button} onClick={() => exportFile('md')}>下载阅读稿</button>
          <button className={button} onClick={() => exportFile('json')}>下载来源映射</button>
        </div>
        <div className={`grid min-w-0 gap-4 ${comparison ? 'grid-cols-2' : ''}`}>
          <section className="min-w-0" aria-label="PDF 原件阅读区">
            <h3 className="mb-2 text-sm font-medium">PDF 原件 · 第 {page} / {reader.page_count} 页</h3>
            <div className="h-[70vh] overflow-auto rounded border border-line bg-panel2">
              <PdfOriginalPage key={`${reader.pdf_sha256}-${page}`} url={api.ragPdfPageUrl(doc, reader.pdf_sha256, page)} page={page} zoom={zoom} />
            </div>
          </section>
          {comparison && <section className="min-w-0" aria-label="同页译文">
            <h3 className="mb-2 text-sm font-medium">中英文对照 · 第 {page} 页译文</h3>
            <div key={page} className="h-[70vh] space-y-5 overflow-auto rounded border border-line px-4 py-3">
              {blocks.map(b => <section key={b.id} className="border-b border-line/60 pb-4">
                <div className="text-sm leading-7"><ResearchText text={b.translation || '本页尚未翻译，请点击“仅翻译当前页”。'} /></div>
                {b.notes && <p className="mt-3 text-xs text-warn">待核对：{b.notes}</p>}
                {b.checks?.map(check => <p key={check} className="mt-2 text-xs text-warn">{check}</p>)}
              </section>)}
              {!blocks.length && <p className="text-sm text-muted">{query ? '当前页没有匹配的译文，请清空搜索。' : '本页没有可抽取文本，请结合左侧 PDF 核对图表或扫描内容。'}</p>}
            </div>
          </section>}
        </div>
        {reader.glossary.length > 0 && <details><summary className="cursor-pointer text-sm text-brand">术语对照（{reader.glossary.length}）</summary>
          <dl className="mt-3 grid grid-cols-2 gap-3 text-xs">{reader.glossary.map(g => <div key={g.term}><dt className="font-medium">{g.term}</dt><dd>{g.translation}</dd></div>)}</dl>
        </details>}
      </>}
      {mode !== 'reader' && (reader[mode === 'method' ? 'methods' : mode].length
        ? findings(reader[mode === 'method' ? 'methods' : mode])
        : <p className="py-5 text-muted">完成全文处理后生成带原文位置的{mode === 'method' ? '方法解读草稿' : mode === 'summary' ? '摘要' : '分解要点'}。</p>)}
    </>}
  </div>
}

function PdfOriginalPage({ url, page, zoom }: { url: string; page: number; zoom: number }) {
  const [loaded, setLoaded] = useState(false)
  const [failed, setFailed] = useState(false)
  return <div style={{ width: `${zoom}%` }} className="mx-auto max-w-none">
    {!loaded && !failed && <p role="status" className="p-4 text-sm text-muted">正在加载第 {page} 页 PDF 原版…</p>}
    {failed && <p role="alert" className="p-4 text-sm text-warn">PDF 页面加载失败，请刷新或点击“打开原 PDF”。</p>}
    <img src={url} alt={`PDF 原件第 ${page} 页，保留原始图表、公式及版式`} className={`block w-full max-w-none ${failed ? 'hidden' : ''}`}
      onLoad={() => setLoaded(true)} onError={() => setFailed(true)} />
  </div>
}
