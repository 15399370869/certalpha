import { GenerationModelSelect } from '../components/GenerationModelSelect'
import { afterCommit } from '../lib/afterCommit'
// RAG 文章库 — AI 对话/爬取摄入的量化文章: 列表(筛选+分组+收藏) + 详情双栏
// 详情左栏: 有 PDF 原件 → 浏览器原生渲染(不破坏原结构); 无 PDF → 原文文本 + 原文链接
import { ArrowLeft, BookOpen, Download, FileText, FolderInput, FolderPlus, LayoutList, Link2, Pencil, RefreshCw, Search, Sparkles, Star, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { PaperMethodField, PaperMethodReviewStatus, RagArticle, RagArticleDetail, RagCrawlState, RagGroups } from '../lib/api'
import { api } from '../lib/api'
import { Empty, MetricCard, Panel, PanelHead } from '../components/ui'
import { LoadingBlock } from '../components/LoadingBlock'
import { PaperReader } from '../components/PaperReader'
import { DeleteLibraryButton, LibraryTrashButton } from '../components/RagLibraryActions'
import { NoteView } from '../components/NoteView'
import { FreeResearch } from '../components/FreeResearch'

type KindFilter = 'all' | 'crawled' | 'deep_read' | 'kb_note'

function linkedNote() {
  const sha = new URLSearchParams(window.location.search).get('note') ?? ''
  return /^[a-f0-9]{64}$/.test(sha) ? 'papermine_original_' + sha + '.md' : null
}

const KIND_LABELS: Record<KindFilter, string> = {
  all: '全部', crawled: '爬取摄入', deep_read: '精读笔记', kb_note: '知识卡片',
}

const KIND_BADGE: Record<string, string> = {
  crawled: 'border-ok/40 bg-ok/10 text-ok',
  deep_read: 'border-brand-dim bg-brand/12 text-brand',
  kb_note: 'border-line bg-panel2 text-muted',
}

export function RagPage() {
  const [articles, setArticles] = useState<RagArticle[] | null>(null)
  const [loadError, setLoadError] = useState(false)
  const [crawl, setCrawl] = useState<RagCrawlState>({})
  const [groups, setGroups] = useState<RagGroups>({ groups: [], assign: {} })
  const [kindF, setKindF] = useState<KindFilter>('all')
  const [groupF, setGroupF] = useState<string>('all')   // all | ''(未分组) | 组名
  const [q, setQ] = useState('')
  const [onlyFav, setOnlyFav] = useState(false)
  const [favDocs, setFavDocs] = useState<string[]>([])
  const [openDoc, setOpenDoc] = useState<string | null>(linkedNote)
  const [showCrawl, setShowCrawl] = useState(false)
  const [showGroups, setShowGroups] = useState(false)
  const [showSkills, setShowSkills] = useState(false)

  const pendingLoad = useRef<AbortController | null>(null)
  const [slow, setSlow] = useState(false)
  const [validating, setValidating] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const load = useCallback(() => {
    pendingLoad.current?.abort()
    const controller = new AbortController()
    pendingLoad.current = controller
    setLoadError(false)
    setRefreshing(true)
    setSlow(false)
    const hint = window.setTimeout(() => {
      if (!controller.signal.aborted) setSlow(true)
    }, 5000)
    const timeout = window.setTimeout(() => controller.abort(), 90000)
    const apply = (d: Awaited<ReturnType<typeof api.ragArticles>>) => {
      if (controller.signal.aborted) return
      if (!Array.isArray(d.articles)) throw Error('文档列表缺失')
      setArticles(d.articles)
      setCrawl(d.crawl ?? {})
      setGroups(d.groups ?? { groups: [], assign: {} })
      setValidating(Boolean(d.validationPending))
    }
    void api.ragArticles(controller.signal, true).then(async first => {
      apply(first)
      if (first.validationPending && !controller.signal.aborted) {
        apply(await api.ragArticles(controller.signal))
      }
    }).catch(() => {
      if (pendingLoad.current === controller) setLoadError(true)
    }).finally(() => {
      window.clearTimeout(hint)
      window.clearTimeout(timeout)
      if (pendingLoad.current === controller) {
        pendingLoad.current = null
        setSlow(false)
        setRefreshing(false)
      }
    })
  }, [])
  useEffect(() => afterCommit(() => {
    load()
    api.favorites().then((d) => setFavDocs(d.favorites.articles ?? [])).catch(() => {})
    return () => {
      pendingLoad.current?.abort()
      pendingLoad.current = null
    }
  }), [load])

  useEffect(() => {
    if (!crawl.running) return
    const t = window.setInterval(() => { if (!pendingLoad.current) load() }, 4000)
    return () => window.clearInterval(t)
  }, [crawl.running, load])

  const toggleFav = async (doc: string) => {
    const d = await api.favoriteToggle('article', doc)
    if (d.ok) setFavDocs(d.favorites.articles ?? [])
  }

  const view = useMemo(() => {
    let out = articles ?? []
    if (kindF !== 'all') out = out.filter((a) => a.kind === kindF)
    if (groupF === 'none') out = out.filter((a) => !a.group)
    else if (groupF !== 'all') out = out.filter((a) => a.group === groupF)
    if (onlyFav) out = out.filter((a) => favDocs.includes(a.doc))
    if (q.trim()) {
      const s = q.trim().toLowerCase()
      out = out.filter((a) =>
        a.title.toLowerCase().includes(s) || a.preview.toLowerCase().includes(s)
        || a.tags.some((t) => t.toLowerCase().includes(s))
        || (a.group || '').toLowerCase().includes(s))
    }
    return out
  }, [articles, kindF, groupF, onlyFav, favDocs, q])

  const groupCounts = useMemo(() => {
    const m: Record<string, number> = {}
    for (const a of articles ?? []) {
      const g = a.group || ''
      m[g] = (m[g] ?? 0) + 1
    }
    return m
  }, [articles])

  const ragStats = useMemo(() => {
    const all = articles ?? []
    return {
      total: all.length,
      summary: all.filter((a) => a.hasSummary).length,
      pdf: all.filter((a) => Boolean(a.pdf) && !a.pdfDeleted).length,
      verifiedPdf: all.filter((a) => a.pdfHashMatches && !a.pdfDeleted).length,
      grouped: all.filter((a) => Boolean(a.group)).length,
    }
  }, [articles])

  if (openDoc) {
    const art = (articles ?? []).find((a) => a.doc === openDoc)
    return <RagDetail doc={openDoc} article={art} fav={favDocs.includes(openDoc)}
      groups={groups.groups} onFav={() => toggleFav(openDoc)}
      onAssign={async (g) => { await api.ragGroupAssign(openDoc, g); load() }}
      onBack={() => {
        const url = new URL(window.location.href)
        url.searchParams.delete('note')
        window.history.replaceState(window.history.state, '', url.href)
        setOpenDoc(null)
        load()
      }} />
  }

  return (
    <div className="space-y-4">
      <FreeResearch />
      {loadError && <div className="load-error" role="alert"><span>{articles ? '更新失败，当前显示上次读取的内容。' : '无法读取文章库，统计暂不可用。'}</span><button type="button" onClick={load}>重新读取</button></div>}
      {validating && <p role="status" className="text-sm text-muted">{loadError ? '原文校验未完成，请重新读取。' : '目录已可搜索，正在核验 PDF 和页级引文。'}</p>}
      {slow && !validating && <p role="status" className="text-sm text-muted">文章索引仍在加载，可先设置筛选条件。{articles && '下方保留上次读取的内容。'}</p>}
      {articles === null ? (!loadError && <LoadingBlock label="正在读取文章库统计" />) : <div className="rag-statistics grid gap-3 grid-cols-4">
        <MetricCard label="知识文档" value={articles === null ? '…' : ragStats.total} sub="当前文章与笔记总量" mono />
        <MetricCard label="已生成摘要" value={articles === null ? '…' : ragStats.summary} sub="供 AI 检索线索；不直接升级证据" mono />
        <MetricCard label="PDF 原件" value={articles === null ? '…' : ragStats.pdf}
          sub={`逐字节校验 ${ragStats.verifiedPdf} 篇`} mono />
        <MetricCard label="已分组" value={articles === null ? '…' : ragStats.grouped} sub={`共 ${groups.groups.length} 个主题组`} mono />
      </div>}
      <Panel>
        <PanelHead
          title="RAG 文章库"
          sub={articles === null ? (loadError ? '文章数量暂不可用' : '正在读取文章与笔记') : `共 ${articles.length} 篇 · 供因子假设生成检索线索，不直接升级证据`}
          right={
            <div className="flex flex-wrap items-center gap-2">
              <LibraryTrashButton onChanged={load} />
              <button type="button" onClick={() => setShowSkills(true)}
                className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand"
                title="浏览/加载知识库技能(Hermes skills)">
                <BookOpen size={12} /> 技能库
              </button>
              <button type="button" onClick={() => setShowGroups(true)}
                className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand">
                <LayoutList size={12} /> 分组管理
              </button>
              <button type="button" onClick={() => setShowCrawl(true)}
                className="inline-flex items-center gap-1.5 rounded border border-brand-dim bg-brand/10 px-2.5 py-1 text-xs text-brand transition-colors hover:bg-brand/20">
                <Download size={12} /> 爬取文章
              </button>
              <button type="button" disabled={refreshing} onClick={load}
                className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-xs text-muted transition-colors hover:border-brand-dim hover:text-brand">
                <RefreshCw size={12} /> {refreshing ? '读取中…' : '刷新'}
              </button>
            </div>
          }
        />
        {/* 筛选栏 */}
        <div className="flex flex-wrap items-center gap-2 border-t border-line/60 px-4 py-2.5 text-xs">
          <span className="text-muted">类型</span>
          {(Object.keys(KIND_LABELS) as KindFilter[]).map((k) => (
            <button key={k} type="button" onClick={() => setKindF(k)}
              className={`rounded-full border px-2.5 py-0.5 transition-colors ${
                kindF === k ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
              {KIND_LABELS[k]}
            </button>
          ))}
          <span className="ml-2 text-muted">分组</span>
          <button type="button" onClick={() => setGroupF('all')}
            className={`rounded-full border px-2.5 py-0.5 transition-colors ${
              groupF === 'all' ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
            全部
          </button>
          {groups.groups.map((g) => (
            <button key={g} type="button" onClick={() => setGroupF(g)}
              className={`rounded-full border px-2.5 py-0.5 transition-colors ${
                groupF === g ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
              {g}（{groupCounts[g] ?? 0}）
            </button>
          ))}
          {groups.groups.length > 0 && (
            <button type="button" onClick={() => setGroupF('none')}
              className={`rounded-full border px-2.5 py-0.5 transition-colors ${
                groupF === 'none' ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
              未分组（{groupCounts[''] ?? 0}）
            </button>
          )}
          <button type="button" onClick={() => setOnlyFav((v) => !v)}
            className={`ml-2 inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 transition-colors ${
              onlyFav ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line text-muted hover:text-ink'}`}>
            <Star size={11} className={favDocs.length ? 'fill-current' : ''} /> 仅看收藏（{favDocs.length}）
          </button>
          <label className="ml-auto inline-flex w-full sm:w-auto items-center gap-1.5 rounded border border-line bg-bg px-2 py-1">
            <Search size={12} className="text-muted" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="搜索标题/正文/标签/分组…"
              className="w-full min-w-0 sm:w-44 bg-transparent text-xs outline-none placeholder:text-muted/60" />
          </label>
        </div>
        {crawl.running && (
          <div className="border-t border-line/60 bg-brand/5 px-4 py-2 text-xs text-brand">
            爬取任务运行中（{crawl.source}{crawl.query ? ` · ${crawl.query}` : ''}）… 完成后自动刷新
          </div>
        )}
        {crawl.error && !crawl.running && (
          <div className="border-t border-line/60 bg-warn/5 px-4 py-2 text-xs text-warn">
            上次爬取出错: {crawl.error}
          </div>
        )}
        {articles === null && !loadError && <LoadingBlock label="正在读取文章列表" />}
        {articles !== null && view.length === 0 && (
          <Empty text={articles.length === 0 ? '暂无文章 — 点「爬取文章」摄入 arXiv 或 OpenAlex 论文' : '当前筛选条件下无文章'} />
        )}
        {articles !== null && view.length > 0 && (
          <ul className="rag-articles grid gap-3 p-4">
            {view.map((a) => (
              <li key={a.doc} className="group flex min-w-0 flex-wrap items-center gap-2 rounded-xl border border-line bg-panel2/30 p-4 transition-colors hover:border-brand-dim hover:bg-panel2/60">
                <button type="button" onClick={() => setOpenDoc(a.doc)} className="min-w-0 w-full text-left">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] ${KIND_BADGE[a.kind] ?? KIND_BADGE.kb_note}`}>
                      {KIND_LABELS[a.kind as KindFilter] ?? a.kind}
                    </span>
                    {a.group && (
                      <span className="max-w-full truncate rounded border border-line bg-panel2 px-1.5 py-0.5 text-[10px] text-muted" title={a.group}>
                        {a.group}
                      </span>
                    )}
                    <span className="order-first line-clamp-2 w-full text-sm font-semibold text-ink" title={a.title}>{a.title}</span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted">
                    {a.date && <span>{a.date}</span>}
                    {a.source && <span>来源 {a.source}</span>}
                    {a.authors && <span className="max-w-64 truncate">{a.authors}</span>}
                    <span>{(a.chars / 1000).toFixed(1)}K 字</span>
                    {a.documentRole === 'ORIGINAL_LITERATURE' && <span className="text-brand">原始文献 · 主张待核验</span>}
                    {a.documentRole === 'MACHINE_DRAFT' && <span className="text-warn">机器草稿／待核验</span>}
                    {a.pdfDeleted && <span className="text-warn">PDF 已移入回收站</span>}
                    {a.pdf && !a.pdfDeleted
                      ? validating ? <span>PDF 待核验</span> : a.pdfHashMatches
                        ? <span className="inline-flex items-center gap-0.5 text-ok" title={`SHA256 ${a.pdfSha256}`}><FileText size={10} /> PDF 已校验</span>
                        : <span className="inline-flex items-center gap-0.5 text-warn"><FileText size={10} /> PDF 未核验</span>
                      : a.url
                        ? <span className="inline-flex items-center gap-0.5"><Link2 size={10} /> 在线原文</span>
                        : null}
                    {a.pageStore
                      ? validating ? <span>页级引文待核验</span> : a.pageStoreValid
                        ? <span className="inline-flex items-center gap-0.5 text-ok" title={`侧车 SHA256 ${a.pageStoreSha256}`}><BookOpen size={10} /> 页级引文可核验</span>
                        : <span className="inline-flex items-center gap-0.5 text-warn"><BookOpen size={10} /> 页级引文侧车异常</span>
                      : null}
                    {a.hasSummary
                      ? <span className="inline-flex items-center gap-0.5 text-ok"><Sparkles size={10} /> AI 摘要／待核验</span>
                      : <span className="inline-flex items-center gap-0.5"><Sparkles size={10} /> 未摘要</span>}
                  </div>
                  {a.tags.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {a.tags.map((t) => (
                        <span key={t} className="rounded bg-panel2 px-1.5 py-0.5 text-[10px] text-muted">{t}</span>
                      ))}
                    </div>
                  )}
                  <p className="mt-2 line-clamp-2 text-[11px] leading-relaxed text-muted/90">
                    {a.preview || '暂无摘要预览，点击打开文档查看全文。'}
                  </p>
                </button>
                <DeleteLibraryButton doc={a.doc} onChanged={() => {
                  setArticles(rows => rows?.filter(row => row.doc !== a.doc) ?? null); load()
                }} />
                <button type="button" onClick={() => toggleFav(a.doc)} title="收藏"
                  aria-label={favDocs.includes(a.doc) ? '取消收藏' : '收藏'} aria-pressed={favDocs.includes(a.doc)}
                  className={`ml-auto shrink-0 rounded p-2 transition-colors ${
                    favDocs.includes(a.doc) ? 'text-warn' : 'text-muted hover:text-warn'}`}>
                  <Star size={14} className={favDocs.includes(a.doc) ? 'fill-current' : ''} />
                </button>
              </li>
            ))}
          </ul>
        )}
      </Panel>
      {showCrawl && <CrawlModal onClose={() => setShowCrawl(false)} onDone={() => { setShowCrawl(false); load() }} />}
      {showGroups && <GroupsModal groups={groups} articles={articles ?? []}
        onClose={() => setShowGroups(false)}
        onChanged={() => { setShowGroups(false); load() }} />}
      {showSkills && <SkillsModal onClose={() => setShowSkills(false)} />}
    </div>
  )
}

// ---------------------------------------------------------------------------
// 爬取弹窗
// ---------------------------------------------------------------------------
function CrawlModal({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const [source, setSource] = useState<'arxiv' | 'openalex'>('arxiv')
  const [query, setQuery] = useState('factor momentum machine learning')
  const [maxResults, setMaxResults] = useState(5)
  const [model, setModel] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const submit = async () => {
    setBusy(true); setErr('')
    try {
      const r = await api.ragCrawl(source, query, '', maxResults, model || undefined)
      if (r.error) { setErr(r.error); return }
      onDone()
    } catch (e) {
      setErr(e instanceof Error ? e.message : '导入请求失败，请重试。')
    } finally { setBusy(false) }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40" onClick={onClose}>
      <div className="rag-dialog w-[440px] rounded-lg border border-line bg-panel p-5 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <div className="text-sm font-semibold text-ink">爬取量化文章 → 自动入 RAG</div>
          <button type="button" onClick={onClose} className="text-muted hover:text-ink"><X size={15} /></button>
        </div>
        <div className="space-y-3 text-xs">
          <div className="flex gap-2">
            {(['arxiv', 'openalex'] as const).map((s) => (
              <button key={s} type="button" onClick={() => setSource(s)}
                className={`rounded-full border px-3 py-1 transition-colors ${
                  source === s ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
                {s === 'arxiv' ? 'arXiv 论文' : 'OpenAlex 论文'}
              </button>
            ))}
          </div>
              <label className="block">
                <span className="text-muted">搜索词（英文效果最佳）</span>
                <input value={query} onChange={(e) => setQuery(e.target.value)}
                  className="mt-1 w-full rounded border border-line bg-bg px-2.5 py-1.5 text-xs outline-none focus:border-brand-dim" />
              </label>
              <label className="block">
                <span className="text-muted">最大篇数</span>
                <input type="number" min={1} max={20} value={maxResults}
                  onChange={(e) => setMaxResults(Number(e.target.value) || 5)}
                  className="mt-1 w-24 rounded border border-line bg-bg px-2.5 py-1.5 text-xs outline-none focus:border-brand-dim" />
              </label>
          <GenerationModelSelect label="提取模型" value={model} onChange={setModel} disabled={busy}/>
          <p className="text-[11px] leading-relaxed text-muted">
            仅从 arXiv 和 OpenAlex 获取论文。只有通过 PDF 校验的原文才能入库。缺少可用原文时会跳过，不切换到站外下载。
          </p>
          {err && <div className="rounded border border-warn/40 bg-warn/10 px-2.5 py-1.5 text-warn">{err}</div>}
          <div className="flex justify-end gap-2 pt-1">
            <button type="button" onClick={onClose}
              className="rounded border border-line px-3 py-1.5 text-muted hover:text-ink">取消</button>
            <button type="button" onClick={submit} disabled={busy || !query.trim()}
              className="rounded bg-brand px-3 py-1.5 text-white transition-opacity disabled:opacity-50">
              {busy ? '提交中…' : '开始爬取'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// 分组管理弹窗 — 增/删/重命名/搜索组
// ---------------------------------------------------------------------------
function GroupsModal({ groups, articles, onClose, onChanged }: {
  groups: RagGroups; articles: RagArticle[]
  onClose: () => void; onChanged: () => void
}) {
  const [newName, setNewName] = useState('')
  const [err, setErr] = useState('')
  const [editing, setEditing] = useState<string | null>(null)   // 正在重命名的组
  const [editVal, setEditVal] = useState('')
  const [gq, setGq] = useState('')
  const [autoBusy, setAutoBusy] = useState(false)
  const [autoMsg, setAutoMsg] = useState('')

  const countOf = (g: string) => articles.filter((a) => a.group === g).length

  const autoGroup = async () => {
    setAutoBusy(true); setAutoMsg(''); setErr('')
    const r = await api.ragGroupAuto()
    setAutoBusy(false)
    if (r.error) { setErr(r.error); return }
    setAutoMsg(`自动分组完成: ${r.changed} 篇文章已归类到 ${r.groups.length} 个主题组`)
    onChanged()
  }

  const create = async () => {
    setErr('')
    const r = await api.ragGroupCreate(newName)
    if (r.error) { setErr(r.error); return }
    setNewName(''); onChanged()
  }
  const rename = async (old: string) => {
    setErr('')
    const r = await api.ragGroupRename(old, editVal)
    if (r.error) { setErr(r.error); return }
    setEditing(null); onChanged()
  }
  const remove = async (g: string) => {
    if (!confirm(`删除分组「${g}」？组内 ${countOf(g)} 篇文章将回到未分组(不删文章)。`)) return
    setErr('')
    const r = await api.ragGroupDelete(g)
    if (r.error) { setErr(r.error); return }
    onChanged()
  }

  const shown = groups.groups.filter((g) => !gq.trim() || g.toLowerCase().includes(gq.trim().toLowerCase()))

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40" onClick={onClose}>
      <div className="rag-dialog w-[420px] rounded-lg border border-line bg-panel p-5 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <div className="text-sm font-semibold text-ink">分组管理</div>
          <button type="button" onClick={onClose} className="text-muted hover:text-ink"><X size={15} /></button>
        </div>
        <div className="mb-3 flex gap-2 text-xs">
          <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="新分组名称"
            onKeyDown={(e) => e.key === 'Enter' && create()}
            className="flex-1 rounded border border-line bg-bg px-2.5 py-1.5 outline-none focus:border-brand-dim" />
          <button type="button" onClick={create}
            className="inline-flex items-center gap-1 rounded bg-brand px-3 py-1.5 text-white">
            <FolderPlus size={12} /> 新建
          </button>
        </div>
        <div className="mb-2 flex items-center gap-2 text-xs">
          <button type="button" onClick={autoGroup} disabled={autoBusy}
            className="inline-flex items-center gap-1 rounded border border-brand-dim bg-brand/10 px-3 py-1.5 text-brand hover:bg-brand/20 disabled:opacity-50"
            title="按标题/标签关键词自动为未分组文章归类(已分组的保持不变)">
            <Sparkles size={12} /> {autoBusy ? '分组中…' : '自动分组'}
          </button>
          {autoMsg && <span className="text-brand">{autoMsg}</span>}
        </div>
        <label className="mb-2 flex items-center gap-1.5 rounded border border-line bg-bg px-2 py-1 text-xs">
          <Search size={11} className="text-muted" />
          <input value={gq} onChange={(e) => setGq(e.target.value)} placeholder="搜索分组…"
            className="flex-1 bg-transparent outline-none placeholder:text-muted/60" />
        </label>
        {err && <div className="mb-2 rounded border border-warn/40 bg-warn/10 px-2.5 py-1.5 text-xs text-warn">{err}</div>}
        <ul className="max-h-72 space-y-1 overflow-y-auto text-xs">
          {shown.length === 0 && <li className="py-4 text-center text-muted">无分组</li>}
          {shown.map((g) => (
            <li key={g} className="flex items-center gap-2 rounded border border-line/60 bg-panel2/50 px-2.5 py-1.5">
              {editing === g ? (
                <>
                  <input value={editVal} onChange={(e) => setEditVal(e.target.value)} autoFocus
                    onKeyDown={(e) => e.key === 'Enter' && rename(g)}
                    className="min-w-0 flex-1 rounded border border-brand-dim bg-bg px-2 py-0.5 outline-none" />
                  <button type="button" onClick={() => rename(g)} className="text-brand">保存</button>
                  <button type="button" onClick={() => setEditing(null)} className="text-muted">取消</button>
                </>
              ) : (
                <>
                  <span className="min-w-0 flex-1 truncate text-ink">{g}</span>
                  <span className="text-muted">{countOf(g)} 篇</span>
                  <button type="button" title="重命名" onClick={() => { setEditing(g); setEditVal(g) }}
                    className="text-muted hover:text-brand"><Pencil size={12} /></button>
                  <button type="button" title="删除分组" onClick={() => remove(g)}
                    className="text-muted hover:text-warn"><Trash2 size={12} /></button>
                </>
              )}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// 文章详情 — 双栏: 左 PDF 原件/原文, 右标签页(摘要/要点/原文)
// ---------------------------------------------------------------------------
type Tab = 'reader' | 'summary' | 'outline' | 'method' | 'source'

function RagDetail({ doc, article, fav, groups, onFav, onAssign, onBack }: {
  doc: string; article?: RagArticle; fav: boolean; groups: string[]
  onFav: () => void; onAssign: (g: string) => void; onBack: () => void
}) {
  const [d, setD] = useState<RagArticleDetail | null>(null)
  const [selectedTab, setTab] = useState<Tab | null>(() => linkedNote() === doc ? 'source' : null)
  const [noteModel, setNoteModel] = useState('')
  const [noteBusy, setNoteBusy] = useState(false)
  const [noteError, setNoteError] = useState('')
  const [loadingError, setLoadingError] = useState(false)
  const [pdfComparison, setPdfComparison] = useState(false)

  // doc 切换时的重置放在渲染期(React 官方 adjusting-state-during-render 模式), effect 只发异步请求
  const [prevDoc, setPrevDoc] = useState(doc)
  if (prevDoc !== doc) {
    setPrevDoc(doc)
    setD(null)
    setTab(null)
    setPdfComparison(false)
  }
  useEffect(() => {
    let active = true
    api.ragArticle(doc).then(detail => { if (active) setD(detail) }).catch(() => { if (active) setLoadingError(true) })
    return () => { active = false }
  }, [doc])

  useEffect(() => {
    if (!d?.ingestionNote?.running || noteError) return
    let active = true
    const timer = window.setTimeout(() => {
      api.ragArticle(doc).then(next => { if (active) setD(next) })
        .catch(() => { if (active) setNoteError('读取笔记失败，请重试。') })
    }, 3500)
    return () => { active = false; window.clearTimeout(timer) }
  }, [d, doc, noteError])

  async function generateNote() {
    if (noteBusy) return
    setNoteBusy(true)
    setNoteError('')
    try {
      const job = await api.ragIngestionNote(doc, noteModel || undefined)
      if (job.error) setNoteError(job.error)
      else setD(await api.ragArticle(doc))
    } catch (e) { setNoteError(e instanceof Error ? e.message : '笔记服务暂不可用，请重试。') }
    finally { setNoteBusy(false) }
  }

  if (loadingError) return <button onClick={onBack}>文献不可用，返回文章库</button>
  if (!d) return <div className="py-10 text-center text-sm text-muted">加载中…</div>

  const pdf = d.meta?.pdfDeleted || !d.meta?.pdfHashMatches ? '' : (d.meta.pdf || article?.pdf || '')
  const url = article?.url || d.meta?.url || ''
  const group = article?.group ?? d.meta?.group ?? ''
  const pdfOk = Boolean(d.meta?.pdfHashMatches)
  // 笔记类文档的正文就是笔记本身: 左栏会与右侧重复, 改为单栏整宽阅读。
  const noteDoc = !pdf || d.meta?.documentRole === 'MACHINE_DRAFT'
    || /^(reading_notes_|learning_|kb_)/.test(doc)
  const readerReady = pdfOk && !d.meta.pdfDeleted && d.meta.pageStoreValid
  const tab = selectedTab ?? (noteDoc || !readerReady ? 'source' : 'reader')
  const effectiveMethodReview: PaperMethodReviewStatus = d.meta?.methodSpecReviewStatus
    ?? (d.meta?.methodSpecReviewed ? 'HUMAN_APPROVED' : 'PENDING')
  const methodApproved = effectiveMethodReview === 'HUMAN_APPROVED'
  const methodNeedsRevision = effectiveMethodReview === 'HUMAN_REJECTED' || effectiveMethodReview === 'NEEDS_REVISION'
  const TABS: [Tab, string][] = [['reader', 'PDF 原件'], ['summary', '文章摘要'], ['outline', '分节要点'], ['method', '方法规格'], ['source', '摄入笔记']]

  return (
    <div className="min-w-0 space-y-3 break-words">
      {/* 顶栏 */}
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" onClick={onBack}
          className="rounded border border-line bg-panel2 p-1.5 text-muted transition-colors hover:text-ink">
          <ArrowLeft size={14} />
        </button>
        <div className="min-w-0 order-none w-auto flex-1">
          <div className="break-words text-sm font-semibold text-ink truncate">{d.meta.title || article?.title}</div>
          <div className="mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted">
            {(d.meta.date || article?.date) && <span>{d.meta.date || article?.date}</span>}
            {(d.meta.source || article?.source) && <span>来源 {d.meta.source || article?.source}</span>}
            <span>{((d.meta.chars || article?.chars || 0) / 1000).toFixed(1)}K 字</span>
            {url && (
              <a href={url} target="_blank" rel="noreferrer"
                className="inline-flex items-center gap-1 text-brand hover:underline">
                <Link2 size={10} /> 原文链接
              </a>
            )}
          </div>
        </div>
        <DeleteLibraryButton doc={doc} onChanged={onBack} />
        {pdf && <DeleteLibraryButton doc={doc} scope="pdf" onChanged={onBack} />}
        {/* 分组归属 */}
        <label className="inline-flex items-center gap-1.5 text-[11px] text-muted">
          <FolderInput size={12} />
          <select value={group} onChange={(e) => onAssign(e.target.value)}
            className="rounded border border-line bg-bg px-2 py-1 text-xs outline-none" aria-label="移动到分组">
            <option value="">未分组</option>
            {groups.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
        </label>
        <button type="button" onClick={onFav} title="收藏"
          className={`rounded border p-1.5 transition-colors ${
            fav ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line bg-panel2 text-muted hover:text-warn'}`}>
          <Star size={14} className={fav ? 'fill-current' : ''} />
        </button>
      </div>

      {d.meta.documentRole === 'MACHINE_DRAFT' && <p className="rounded border border-line bg-panel px-3 py-2 text-sm text-warn">机器草稿／待核验。以下是 AI 生成的解读，不是论文原文，也未获得理论或实证认证。</p>}
      {d.meta.pdfDeleted && <p className="text-sm text-warn">PDF 已移入回收站。返回文章库后可恢复；本卡片暂不参与文献检索。</p>}
      {pdf && (
        <div className={`rounded-lg border px-3 py-2 text-xs ${
          pdfOk ? 'border-ok/40 bg-ok/5 text-ok' : 'border-warn/40 bg-warn/5 text-warn'}`}>
          <div className="font-medium">
            {pdfOk ? '[OK] 本地 PDF 已逐字节校验' : '⚠ 本地 PDF 完整性未通过当前校验'}
          </div>
          <div className="mt-1 flex flex-wrap gap-x-5 gap-y-1 break-all font-mono text-[10px] opacity-90">
            <span>文件 {pdf}</span>
            <span>大小 {((d.meta?.pdfActualBytes || d.meta?.pdfBytes || 0) / 1024 / 1024).toFixed(2)} MB</span>
            <span>文本 {d.meta?.pdfTextChars || 0} 字符</span>
            <span title={d.meta?.pdfSha256 || ''}>SHA256 {(d.meta?.pdfSha256 || '未记录').slice(0, 16)}{d.meta?.pdfSha256 ? '…' : ''}</span>
          </div>
        </div>
      )}

      <div className={`rounded-lg border px-3 py-2 text-xs ${
        d.meta?.methodSpecValid
          ? methodApproved
            ? 'border-ok/40 bg-ok/5 text-ok'
            : methodNeedsRevision
              ? 'border-warn/40 bg-warn/5 text-warn'
              : 'border-brand-dim/50 bg-brand/5 text-brand'
          : 'border-warn/40 bg-warn/5 text-warn'}`}>
        <div className="font-medium">
          {d.meta?.methodSpecValid
            ? methodApproved
              ? '[OK] 论文方法规格已人工复核'
              : methodNeedsRevision
                ? `论文方法规格需处理 · ${effectiveMethodReview}`
                : '结构化方法规格已生成 · 等待人工复核'
            : '方法规格缺失或完整性校验未通过'}
        </div>
        <div className="mt-1 break-all font-mono text-[10px] opacity-90">
          {d.meta?.methodSpec || '未生成'} · {d.meta?.methodSpecStatus || 'missing'}
          {d.meta?.methodSpecSha256 ? ` · SHA256 ${d.meta.methodSpecSha256.slice(0, 16)}…` : ''}
        </div>
        {!methodApproved && d.meta?.methodSpecValid && (
          <div className="mt-1 text-[11px]">机器抽取不代表 AI 已完整理解论文；未经复核的规格不能把因子提升到 E4/E5。</div>
        )}
      </div>

      <div className={`grid gap-4 ${tab === 'reader' || noteDoc ? '' : 'xl:grid-cols-2'}`}>
        {/* 左栏: PDF 原件(保版式) 或 原文文本; 笔记类文档左栏与右栏同源, 不重复渲染 */}
        <Panel className={`min-h-[60vh] ${tab === 'reader' || noteDoc ? 'hidden' : ''}`}>
          <PanelHead
            title={pdf ? 'PDF 原件' : '文章原文'}
            sub={pdf ? '原版式渲染, 未破坏文章结构' : '知识库摄入底稿(逐字保留)'}
            right={pdf
              ? <a href={api.ragPdfUrl(pdf)} target="_blank" rel="noreferrer"
                  className="text-[10px] text-brand hover:underline">新窗口打开</a>
              : <span className="text-[10px] text-muted"><FileText size={11} className="mr-1 inline" />{doc}</span>} />
          {pdf && <div className="flex gap-2 border-b border-line px-4 py-2">
            <button type="button" onClick={() => { setTab('reader'); setPdfComparison(false) }} className="rounded border border-line px-3 py-1 text-xs">PDF 阅读器</button>
            <button type="button" onClick={() => { setTab('reader'); setPdfComparison(true) }} className="rounded border border-brand-dim px-3 py-1 text-xs text-brand">中英文对照</button>
          </div>}
          {pdf ? (
            <object data={api.ragPdfUrl(pdf)} type="application/pdf"
              className="h-[70vh] w-full border-t border-line/60">
              <div className="px-4 py-6 text-center text-xs text-muted">
                浏览器无法内嵌 PDF —
                <a href={api.ragPdfUrl(pdf)} target="_blank" rel="noreferrer" className="ml-1 text-brand hover:underline">
                  点此打开原件
                </a>
              </div>
            </object>
          ) : (
            <pre className="max-h-[70vh] overflow-y-auto whitespace-pre-wrap break-words border-t border-line/60 px-4 py-3 font-sans text-xs leading-relaxed text-ink/90">
              {d.text}
            </pre>
          )}
        </Panel>

        {/* 右栏: AI 解读标签页 */}
        <Panel className="min-h-[60vh] min-w-0">
          <div className="flex flex-wrap gap-2 border-b border-line/60 px-4 py-2.5">
            {TABS.map(([k, l]) => (
              <button key={k} type="button" onClick={() => setTab(k)}
                className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                  tab === k ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted hover:text-ink'}`}>
                {l}
              </button>
            ))}
          </div>
          <div className={`${tab === 'reader' ? '' : 'max-h-[70vh] overflow-y-auto'} px-4 py-3 text-xs leading-relaxed`}>
            {!readerReady && (
              <p className="mb-3 text-warn">{d.meta.pdfDeleted ? 'PDF 已删除。' : !pdfOk ? '缺少已校验的 PDF。' : '缺少已校验的页级原文。'}可查看摄入笔记，使用原文阅读器前请重新摄入并校验 PDF。</p>
            )}
            {readerReady && (tab === 'reader' || tab === 'summary' || tab === 'outline') && (
              <PaperReader key={doc} doc={doc} pdf={pdf} mode={tab} comparison={pdfComparison} onComparisonChange={setPdfComparison} />
            )}
            {tab === 'summary' && d.summary && (
              <details className="mt-5 border-t border-line pt-3 text-muted">
                <summary className="cursor-pointer">查看已存摘要（可能为旧版笔记摘要，以新阅读结果为准）</summary>
                <p className="mt-2 whitespace-pre-wrap">{d.summary}</p>
              </details>
            )}
            {readerReady && tab === 'method' && (
              <div className="mb-6">
                <h3 className="mb-2 font-semibold">方法解读草稿 · 不替代下方正式规格</h3>
                <PaperReader key={doc} doc={doc} pdf={pdf} mode="method" />
              </div>
            )}
            {tab === 'method' && (
              d.methodSpec ? (
                <MethodSpecView spec={d.methodSpec} pdf={pdf} reviewStatus={effectiveMethodReview} />
              ) : <p className="py-6 text-center text-muted">当前文章没有通过完整性校验的方法规格</p>
            )}
            {tab === 'source' && (
              d.ingestionNote?.text ? (
                <div className="space-y-3 text-sm leading-7 [&_.katex-display]:overflow-x-auto [&_.katex-display]:py-1">
                  <p className="text-xs text-muted">中文摄入笔记 · 待核验。公式和页码可对照 PDF 原件复核。</p>
                  <NoteView key={doc} text={d.ingestionNote.text} doc={doc} role="MACHINE_DRAFT" />
                </div>
              ) : d.ingestionNote || d.meta.documentRole === 'ORIGINAL_LITERATURE' ? (
                <div className="space-y-3 py-4" role="status">
                  <p>{noteError || d.ingestionNote?.error || (!readerReady ? '原件或分页校验未通过，中文笔记暂不可用。'
                    : d.ingestionNote?.running ? '正在整理中文笔记和 LaTeX 公式…' : '这篇文献尚未生成中文摄入笔记。')}</p>
                  {readerReady && (!d.ingestionNote?.running || noteError) && (
                    <div className="flex flex-wrap items-center gap-2">
                      <GenerationModelSelect label="中文笔记模型" value={noteModel} onChange={setNoteModel} disabled={noteBusy}/>
                      <button type="button" disabled={noteBusy} onClick={() => void generateNote()} className="rounded border border-brand-dim px-3 py-2 text-brand">
                        {noteBusy ? '正在提交…' : '生成中文笔记'}
                      </button>
                    </div>
                  )}
                </div>
              ) : <NoteView key={doc} text={d.text} doc={doc} role={d.meta?.documentRole} />
            )}
          </div>
        </Panel>
      </div>
    </div>
  )
}

function MethodSpecView({ spec, pdf, reviewStatus }: {
  spec: NonNullable<RagArticleDetail['methodSpec']>
  pdf?: string
  reviewStatus: PaperMethodReviewStatus
}) {
  const rows: [PaperMethodField, string, string | string[]][] = [
    ['research_question', '研究问题', spec.research_question],
    ['asset_class', '资产类别', spec.asset_class],
    ['universe', '股票池/样本域', spec.universe],
    ['sample_period', '样本期间', spec.sample_period],
    ['prediction_target', '预测目标', spec.prediction_target],
    ['horizon', '预测周期', spec.horizon],
    ['features', '特征', spec.features],
    ['formulas', '公式', spec.formulas],
    ['model', '模型', spec.model],
    ['loss_function', '损失函数', spec.loss_function],
    ['training_scheme', '训练方案', spec.training_scheme],
    ['portfolio_construction', '组合构建', spec.portfolio_construction],
    ['cost_assumptions', '成本假设', spec.cost_assumptions],
    ['evaluation_metrics', '评价指标', spec.evaluation_metrics],
    ['failure_conditions', '失效条件', spec.failure_conditions],
  ]
  const show = (value: string | string[]) => Array.isArray(value)
    ? (value.length ? value.join('；') : 'NOT_STATED')
    : value
  const locationById = new Map(spec.source_locations.map((loc) => [loc.location_id, loc]))
  const reviewLabels: Record<PaperMethodReviewStatus, string> = {
    PENDING: '待人工复核',
    HUMAN_APPROVED: '人工复核通过',
    HUMAN_REJECTED: '人工复核驳回',
    NEEDS_REVISION: '需修订后再复核',
  }
  const inferenceLabels: Record<string, string> = {
    EXACT_SOURCE_SENTENCE: '原文整句',
    NORMALIZED_EXACT_KEYWORD: '原文关键词标准化',
    EXACT_FORMULA_TEXT: '原文公式片段',
  }
  const pageLink = (pageNumber: number) => pdf ? `${api.ragPdfUrl(pdf)}#page=${pageNumber}` : ''
  return (
    <div className="space-y-3">
      <div className="rounded border border-line bg-panel2/40 px-3 py-2 text-[11px] text-muted">
        抽取 {spec.extraction_status} · 有效复核状态 {reviewLabels[reviewStatus]} ·
        <span className="ml-1 font-mono" title={spec.spec_sha256}>spec {spec.spec_sha256.slice(0, 12)}…</span>
      </div>
      <table className="w-full table-fixed text-[11px]">
        <tbody>
          {rows.map(([field, label, value]) => {
            const rendered = show(value)
            const provenance = spec.field_provenance?.[field] ?? []
            return (
              <tr key={field} className="border-b border-line/50 align-top last:border-0">
                <th className="w-24 py-2 pr-3 text-left font-medium text-muted">{label}</th>
                <td className={`min-w-0 py-2 leading-relaxed ${rendered === 'NOT_STATED' ? 'text-warn' : 'text-ink/90'}`}>
                  <div className="whitespace-pre-wrap break-words">{rendered}</div>
                  {provenance.length > 0 ? (
                    <div className="mt-2 divide-y divide-line/40 border-t border-line/50 text-[10px]">
                      {provenance.map((source, sourceIndex) => {
                        const locations = source.location_ids
                          .map((locationId) => locationById.get(locationId))
                          .filter((loc): loc is NonNullable<typeof loc> => Boolean(loc))
                        return (
                          <div key={`${field}-${sourceIndex}`} className="py-2 first:pt-1.5">
                            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-muted">
                              <span>提取类型：{inferenceLabels[source.inference_type] ?? source.inference_type}</span>
                              {source.value_index !== null && <span>对应第 {source.value_index + 1} 个值</span>}
                            </div>
                            {locations.length > 0 ? locations.map((loc) => (
                              <div key={loc.location_id} className="mt-1.5">
                                {pdf ? (
                                  <a href={pageLink(loc.page_number)} target="_blank" rel="noreferrer"
                                    className="font-medium text-brand underline-offset-2 hover:underline"
                                    title={`在 PDF 中打开第 ${loc.page_number} 页`}>
                                    第 {loc.page_number} 页 · {loc.section} · 字符 {loc.quote_offsets.join('–')}
                                  </a>
                                ) : (
                                  <span className="font-medium text-brand">第 {loc.page_number} 页 · {loc.section}</span>
                                )}
                                <blockquote className="mt-1 max-h-24 overflow-y-auto whitespace-pre-wrap break-words border-l border-line pl-2 text-ink/80">
                                  {loc.quote}
                                </blockquote>
                              </div>
                            )) : (
                              <div className="mt-1 text-warn">已声明字段来源，但对应原文位置不存在</div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  ) : rendered !== 'NOT_STATED' ? (
                    <div className="mt-1.5 text-[10px] text-warn">未绑定字段级原文位置，不可据此提升证据等级</div>
                  ) : null}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <details className="rounded border border-line bg-bg/50">
        <summary className="cursor-pointer px-3 py-2 text-[11px] font-medium text-brand">
          查看全部原文片段（{spec.source_locations.length}）
        </summary>
        <ul className="space-y-2 border-t border-line/50 px-3 py-2">
          {spec.source_locations.map((loc) => (
            <li key={loc.location_id} className="rounded border border-line/60 px-2 py-1.5">
              {pdf ? (
                <a href={pageLink(loc.page_number)} target="_blank" rel="noreferrer"
                  className="font-mono text-[10px] text-brand underline-offset-2 hover:underline">
                  p.{loc.page_number} · {loc.section} · {loc.quote_offsets.join(':')}
                </a>
              ) : (
                <div className="font-mono text-[10px] text-muted">p.{loc.page_number} · {loc.section} · {loc.quote_offsets.join(':')}</div>
              )}
              <div className="mt-1 whitespace-pre-wrap break-words text-[11px] text-ink/85">{loc.quote}</div>
            </li>
          ))}
        </ul>
      </details>
    </div>
  )
}

// ---------------------------------------------------------------------------
// 技能库弹窗 — 浏览知识库 skills, 点击查看 SKILL.md 全文(供直接复制/加载)
// ---------------------------------------------------------------------------
interface SkillItem { name: string; title: string; description: string; kind: string }

function SkillsModal({ onClose }: { onClose: () => void }) {
  const [skills, setSkills] = useState<SkillItem[] | null>(null)
  const [sq, setSq] = useState('')
  const [onlyQuant, setOnlyQuant] = useState(true)
  const [detail, setDetail] = useState<{ name: string; content: string; lines: number } | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.skills().then((d) => setSkills(d.skills)).catch(() => setErr('技能库加载失败'))
  }, [])

  const shown = (skills ?? []).filter((s) =>
    (!onlyQuant || s.kind === 'quant')
    && (!sq.trim() || (s.title + ' ' + s.description).toLowerCase().includes(sq.trim().toLowerCase())))

  const open = async (name: string) => {
    const r = await api.skillDetail(name)
    if (r.error) { setErr(r.error); return }
    setErr('')
    setDetail({ name, content: r.content ?? '', lines: r.lines ?? 0 })
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40"
      onClick={() => (detail ? setDetail(null) : onClose())}>
      <div className="rag-dialog w-[680px] max-w-[92vw] rounded-lg border border-line bg-panel p-5 shadow-xl"
        onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <div className="text-sm font-semibold text-ink">技能库（{skills?.length ?? '…'} 项）</div>
          <button type="button" onClick={onClose} className="text-muted hover:text-ink"><X size={15} /></button>
        </div>
        {detail ? (
          <>
            <div className="mb-2 flex items-center gap-2 text-xs">
              <button type="button" onClick={() => setDetail(null)} className="text-muted hover:text-brand">← 返回列表</button>
              <span className="font-mono text-ink">{detail.name}</span>
              <span className="text-muted">（{detail.lines} 行）</span>
            </div>
            <pre className="max-h-[60vh] overflow-y-auto whitespace-pre-wrap break-words rounded border border-line bg-bg p-3 font-mono text-[11px] leading-relaxed text-ink/85">
              {detail.content}
            </pre>
          </>
        ) : (
          <>
            <div className="mb-2 flex items-center gap-2 text-xs">
              <button type="button" onClick={() => setOnlyQuant((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 transition-colors ${onlyQuant ? 'border-brand-dim bg-brand/12 text-brand' : 'border-line text-muted'}`}>
                仅量化
              </button>
              <label className="ml-auto inline-flex items-center gap-1.5 rounded border border-line bg-bg px-2 py-1">
                <Search size={12} className="text-muted" />
                <input value={sq} onChange={(e) => setSq(e.target.value)} placeholder="搜索技能…"
                  className="w-40 bg-transparent text-xs outline-none placeholder:text-muted/60" />
              </label>
            </div>
            {err && <div className="mb-2 rounded border border-warn/40 bg-warn/10 px-2.5 py-1.5 text-xs text-warn">{err}</div>}
            <ul className="max-h-[55vh] space-y-1 overflow-y-auto text-xs">
              {shown.length === 0 && <li className="py-6 text-center text-muted">无匹配技能</li>}
              {shown.map((s) => (
                <li key={s.name}>
                  <button type="button" onClick={() => open(s.name)}
                    className="flex w-full items-start gap-2 rounded border border-line/60 bg-panel2/50 px-2.5 py-2 text-left transition-colors hover:border-brand-dim">
                    <BookOpen size={13} className="mt-0.5 shrink-0 text-brand" />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate font-medium text-ink">{s.title}</span>
                      <span className="block truncate text-muted">{s.description}</span>
                    </span>
                    <span className="shrink-0 font-mono text-[10px] text-muted">{s.name}</span>
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  )
}
