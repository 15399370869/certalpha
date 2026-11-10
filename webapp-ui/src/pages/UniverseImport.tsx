import { useEffect, useId, useRef, useState } from 'react'
import { Download, FileUp, Search } from 'lucide-react'
import { DataFieldImport } from '../components/DataFieldImport'

type Security = { canonical: string; code: string; name: string; exchange: string; asof: string; match?: string }
type Catalog = { sha256: string; count: number; asof: string; boundary: string }
type Row = { id: string; line: number; code: string; name: string; status: string; selected: string | null; candidates: Security[] }
type Preview = { id: string; filename: string; input_sha256: string; catalog: Catalog; rows: Row[] }
type Pool = { id: string; name: string; securities: string[]; created_at: string; catalog: Catalog }
const labels: Record<string, string> = {
  READY: '匹配一致', REVIEW: '请选择候选', IMAGE_REVIEW: '图片识别，请确认', AMBIGUOUS: '名称有歧义',
  NAME_CONFLICT: '代码与名称冲突', MARKET_CONFLICT: '市场标识冲突', UNKNOWN_CODE: '名录中无此代码',
  INVALID_CODE: '代码格式有误', UNRESOLVED: '未找到候选', DUPLICATE: '重复记录',
}
const control = 'rounded-md border border-line bg-panel px-3 py-2 text-sm text-ink focus-visible:outline-2 focus-visible:outline-brand disabled:opacity-50'

async function request<T>(action: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/api/workspace/universe-import/' + action, {
    ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }), signal,
  })
  const data = await response.json()
  if (!response.ok) throw new Error(data.error || '请求失败，请重试')
  return data as T
}

function download(value: unknown, filename: string, plain = false) {
  const url = URL.createObjectURL(new Blob([plain ? String(value) : JSON.stringify(value, null, 2)], { type: plain ? 'text/plain;charset=utf-8' : 'application/json' }))
  const link = document.createElement('a'); link.href = url; link.download = filename; link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function UniverseImportPage() {
  const [mode, setMode] = useState('stocks')
  return <div id="universe-import-page" className="mx-auto max-w-6xl space-y-5">
    <nav aria-label="导入类型" className="flex flex-wrap gap-2 border-b border-line pb-3">
      {[['stocks', '股票池清单'], ['fields', '数据字段映射']].map(([value, label]) => <button key={value} type="button" aria-pressed={mode === value} className={control + (mode === value ? ' border-brand text-brand' : '')} onClick={() => setMode(value)}>{label}</button>)}
    </nav>
    <div hidden={mode !== 'stocks'}><StockListImportPage /></div>
    <div hidden={mode !== 'fields'}><DataFieldImport /></div>
  </div>
}

function StockListImportPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null), [catalogLoaded, setCatalogLoaded] = useState(false)
  const [text, setText] = useState(''), [query, setQuery] = useState(''), [suggestions, setSuggestions] = useState<Security[]>([])
  const [active, setActive] = useState(-1), [composing, setComposing] = useState(false)
  const [preview, setPreview] = useState<Preview | null>(null), [choices, setChoices] = useState<Record<string, string>>({})
  const [name, setName] = useState(''), [pools, setPools] = useState<Pool[]>([]), [busy, setBusy] = useState(false)
  const [error, setError] = useState(''), [notice, setNotice] = useState('')
  const [listError, setListError] = useState('')
  const fileRef = useRef<HTMLInputElement>(null), listId = useId(), generation = useRef(0)
  useEffect(() => {
    const abort = new AbortController()
    request<{ catalog: Catalog | null; message?: string }>('catalog', undefined, abort.signal).then(data => {
      setCatalog(data.catalog); if (data.message) setNotice(data.message)
    }).catch(e => { if (!abort.signal.aborted) setError(String(e)) }).finally(() => { if (!abort.signal.aborted) setCatalogLoaded(true) })
    request<{ pools: Pool[] }>('list', undefined, abort.signal).then(data => setPools(data.pools)).catch(e => { if (!abort.signal.aborted) setListError('保存版本读取失败，请刷新重试：' + String(e)) })
    return () => abort.abort()
  }, [])
  useEffect(() => {
    if (!query.trim() || composing || !catalog) { setSuggestions([]); return }
    const abort = new AbortController()
    const timer = setTimeout(() => {
      request<{ suggestions: Security[] }>('catalog?q=' + encodeURIComponent(query), undefined, abort.signal)
        .then(data => { setSuggestions(data.suggestions); setActive(-1) })
        .catch(e => { if (!abort.signal.aborted) setError('证券搜索失败：' + String(e)) })
    }, 180)
    return () => { clearTimeout(timer); abort.abort() }
  }, [query, composing, catalog])
  function updateText(value: string) { setText(value); setPreview(null); setChoices({}); setNotice('') }
  function choose(item: Security) {
    updateText((text.trim() ? text.trim() + '\n' : '') + item.canonical + '\t' + item.name)
    setQuery(''); setSuggestions([]); setNotice('已加入粘贴区，请预检清单。')
  }
  async function parse(body: unknown) {
    const current = ++generation.current
    setBusy(true); setError(''); setNotice(''); setPreview(null); setChoices({})
    try {
      const data = await request<Preview>('preview', body)
      if (current !== generation.current) return
      setPreview(data)
      setChoices(Object.fromEntries(data.rows.filter(row => row.selected).map(row => [row.id, row.selected!])))
    } catch (e) { setError(String(e)) } finally { if (current === generation.current) setBusy(false) }
  }
  async function upload(file?: File) {
    if (!file) return
    if (file.size > 2 * 1024 * 1024) { setError('文件超过 2 MiB，请拆分后重试'); return }
    const bytes = new Uint8Array(await file.arrayBuffer())
    let binary = ''; for (let offset = 0; offset < bytes.length; offset += 8192) binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192))
    await parse({ filename: file.name, base64: btoa(binary) })
  }
  async function save() {
    if (!preview) return
    setBusy(true); setError('')
    try {
      const pool = await request<Pool>('save', { preview_id: preview.id, name,
        selections: Object.entries(choices).filter(([, value]) => value).map(([id, canonical]) => ({ id, canonical })) })
      setPools(previous => [pool, ...previous.filter(item => item.id !== pool.id)])
      setNotice('已保存研究股票池版本：' + pool.name + '，共 ' + pool.securities.length + ' 只证券。')
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  const selected = Object.values(choices).filter(Boolean).length
  return <div className="mx-auto max-w-6xl space-y-6">
    <header><h1 className="text-xl font-semibold text-ink">股票池导入</h1>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted">从清单或截图整理研究对象，核对证券身份后保存版本。支持 CSV、XLSX、文本和图片，每次最多 2000 行、2 MiB。</p>
    </header>
    {error && <p role="alert" className="rounded-md border border-warn bg-panel p-3 text-sm text-ink">{error}</p>}
    {notice && <p role="status" className="text-sm text-ink">{notice}</p>}
    <section aria-labelledby="import-input-heading" className="rounded-xl border border-line bg-panel p-4 sm:p-6">
      <h2 id="import-input-heading" className="font-semibold text-ink">添加证券清单</h2>
      {!catalogLoaded ? <p role="status" className="mt-3 text-sm text-muted">正在读取证券名录…</p> : catalog ?
        <p className="mt-2 text-sm text-muted">名录快照 {catalog.asof} · {catalog.count.toLocaleString()} 条证券 · 当前名称匹配</p> :
        <p className="mt-2 text-sm text-warn">证券名录尚未绑定。请按导入配置文档绑定带来源和日期的名录后重试。</p>}
      <div className="relative mt-5 max-w-xl">
        <label htmlFor="security-search" className="mb-2 block text-sm text-ink">搜索代码、名称、拼音或别名</label>
        <div className="relative"><Search size={16} aria-hidden className="pointer-events-none absolute left-3 top-3 text-muted" />
          <input id="security-search" role="combobox" aria-autocomplete="list" aria-expanded={suggestions.length > 0} aria-controls={listId}
            aria-activedescendant={active >= 0 ? listId + '-' + active : undefined} autoComplete="off"
            className={control + ' w-full pl-9'} placeholder="例如：000001、平安银行、payh" value={query} disabled={!catalog || busy}
            onChange={event => setQuery(event.target.value)} onCompositionStart={() => setComposing(true)} onCompositionEnd={() => setComposing(false)}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing || composing) return
              if (event.key === 'Escape') { setQuery(''); setSuggestions([]) }
              if (event.key === 'ArrowDown' && suggestions.length) { event.preventDefault(); setActive(value => (value + 1) % suggestions.length) }
              if (event.key === 'ArrowUp' && suggestions.length) { event.preventDefault(); setActive(value => (value <= 0 ? suggestions.length : value) - 1) }
              if (event.key === 'Enter' && suggestions[active]) { event.preventDefault(); choose(suggestions[active]) }
            }} />
        </div>
        {suggestions.length > 0 && <ul id={listId} role="listbox" aria-label="证券候选" className="absolute z-20 mt-1 max-h-64 w-full overflow-auto rounded-md border border-line bg-panel shadow-lg">
          {suggestions.map((item, index) => <li key={item.canonical} id={listId + '-' + index} role="option" aria-selected={index === active}
            className={index === active ? 'bg-panel2' : ''}><button type="button" className="flex min-h-11 w-full flex-wrap items-center justify-between gap-2 px-3 py-2 text-left text-sm hover:bg-panel2 focus-visible:outline-2 focus-visible:outline-brand" onClick={() => choose(item)}>
              <span>{item.name} <span className="text-muted">{item.canonical}</span></span><span className="text-xs text-muted">{item.match}</span>
            </button></li>)}
        </ul>}
      </div>
      <label htmlFor="security-paste" className="mb-2 mt-5 block text-sm text-ink">粘贴清单，或用搜索添加</label>
      <textarea id="security-paste" rows={5} className={control + ' w-full resize-y'} value={text} disabled={busy}
        placeholder={'代码\t名称\n000001\t平安银行\n600519.SH\t贵州茅台'} onChange={event => updateText(event.target.value)} />
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button type="button" className="min-h-11 rounded-md bg-brand px-4 py-2 text-sm font-medium text-white disabled:opacity-50" disabled={!catalog || busy || !text.trim()} onClick={() => void parse({ text })}>预检粘贴清单</button>
        <button type="button" className={control + ' inline-flex min-h-11 items-center gap-2'} disabled={!catalog || busy} onClick={() => fileRef.current?.click()}><FileUp size={16} aria-hidden />选择文件或图片</button>
        <input ref={fileRef} type="file" className="hidden" aria-label="上传证券清单" accept=".csv,.txt,.tsv,.xlsx,.png,.jpg,.jpeg,.webp" onChange={event => { void upload(event.target.files?.[0]); event.target.value = '' }} />
        {busy && <span role="status" className="text-sm text-muted">正在处理，请稍候…</span>}
      </div>
      <p className="mt-3 text-xs leading-5 text-muted">表格读取第一个工作表，支持“代码／名称”等表头。图片将发送给已配置的视觉模型，识别后需逐项确认。</p>
    </section>
    {preview && <section aria-labelledby="preview-heading" className="space-y-4">
      <div><h2 id="preview-heading" className="font-semibold text-ink">核对导入结果</h2><p className="mt-1 text-sm text-muted">{preview.filename} · {preview.rows.length} 行 · 已选 {selected} 行。冲突项请核对原文后明确选择，未选择的行不会保存。</p></div>
      <div role="region" aria-label="导入预检表，可横向滚动" tabIndex={0} className="max-h-96 overflow-auto rounded-lg border border-line">
        <table className="w-full min-w-[660px] text-left text-sm"><thead className="sticky top-0 bg-panel2 text-muted"><tr>{['行', '原始代码 / 名称', '核对结果', '确认纳入的证券'].map(label => <th scope="col" className="px-3 py-3 font-medium" key={label}>{label}</th>)}</tr></thead>
          <tbody>{preview.rows.map(row => <tr className="border-t border-line" key={row.id}>
            <td className="px-3 py-3 tabular-nums">{row.line}</td><td className="max-w-56 break-all px-3 py-3">{[row.code, row.name].filter(Boolean).join(' / ')}</td>
            <td className={'px-3 py-3 ' + (row.status === 'READY' ? 'text-ink' : 'text-warn')}>{labels[row.status] || row.status}</td>
            <td className="px-3 py-2"><select className={control + ' w-full'} aria-label={'第 ' + row.line + ' 行证券'} value={choices[row.id] || ''} disabled={busy || row.candidates.length === 0}
              onChange={event => setChoices(previous => ({ ...previous, [row.id]: event.target.value }))}>
              <option value="">不纳入 / 待确认</option>{row.candidates.map(item => <option key={item.canonical} value={item.canonical}>{item.canonical} · {item.name}</option>)}
            </select></td>
          </tr>)}</tbody></table>
      </div>
      <div className="flex flex-wrap items-end gap-3"><label className="grid gap-2 text-sm">股票池名称<input className={control} maxLength={80} value={name} placeholder="为这次研究命名" disabled={busy} onChange={event => setName(event.target.value)} /></label>
        <button type="button" className="min-h-11 rounded-md bg-brand px-4 py-2 text-sm font-medium text-white disabled:opacity-50" disabled={busy || !name.trim() || !selected} onClick={() => void save()}>确认并保存版本</button>
      </div>
      <p className="text-xs text-muted">重复证券合并为一项，保留各行来源和选择记录。保存为研究草稿，不自动变更历史股票池或数据准入。</p>
    </section>}
    <section aria-labelledby="saved-pools-heading" className="border-t border-line pt-5"><h2 id="saved-pools-heading" className="font-semibold text-ink">已保存版本</h2>
      {listError && <p role="alert" className="mt-2 text-sm text-warn">{listError}</p>}
      {!pools.length ? <p className="mt-2 text-sm text-muted">预检并确认后，股票池版本会保存在这里，可导出代码清单或完整记录。</p> :
        <ul className="mt-2 divide-y divide-line">{pools.map(pool => <li className="flex flex-wrap items-center justify-between gap-3 py-4" key={pool.id}>
          <div className="min-w-0"><h3 className="break-all text-sm font-medium">{pool.name}</h3><p className="mt-1 text-xs text-muted">{pool.securities.length} 只 · 名录 {pool.catalog.asof} · {new Date(pool.created_at).toLocaleString()}</p></div>
          <div className="flex flex-wrap gap-2"><button type="button" className={control + ' inline-flex items-center gap-2'} onClick={() => download(pool.securities.join('\n'), pool.id + '.txt', true)}><Download size={14} aria-hidden />代码清单</button><button type="button" className={control} onClick={() => download(pool, pool.id + '.json')}>完整记录</button></div>
        </li>)}</ul>}
    </section>
  </div>
}
