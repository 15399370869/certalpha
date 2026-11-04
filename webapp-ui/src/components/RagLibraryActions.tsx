import { RotateCcw, Trash2, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { RagDeletePlan, RagTrashItem } from '../lib/api'

const actionClass = 'inline-flex min-h-9 items-center justify-center gap-1.5 rounded border border-line bg-panel px-2.5 py-1.5 text-xs text-muted hover:border-warn hover:text-warn focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand disabled:cursor-wait disabled:opacity-60'
const dialogClass = 'm-auto max-h-[85vh] w-[min(36rem,calc(100vw-2rem))] overflow-y-auto rounded-xl border border-line bg-panel p-5 text-ink backdrop:bg-black/40'
const message = (error: unknown) => error instanceof Error ? error.message : String(error)

export function DeleteLibraryButton({ doc, scope = 'article', onChanged }: {
  doc: string; scope?: 'article' | 'pdf'; onChanged: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [plan, setPlan] = useState<RagDeletePlan | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const label = scope === 'pdf' ? '删除 PDF' : '删除文档'
  useEffect(() => { if (plan && !dialog.current?.open) dialog.current?.showModal() }, [plan])
  const preview = async () => {
    setBusy(true); setError('')
    try {
      const response = await api.ragDeletePreview(doc, scope)
      if (!response.ok || !response.result) throw new Error(response.error || '无法读取删除清单')
      setPlan(response.result)
    } catch (e) { setError(message(e)) } finally { setBusy(false) }
  }
  const remove = async () => {
    if (!plan) return
    setBusy(true); setError('')
    try {
      const response = await api.ragDelete(doc, scope, plan.token)
      if (!response.ok) throw new Error(response.error || '删除未完成')
      dialog.current?.close(); setPlan(null); onChanged()
    } catch (e) { setError(message(e)) } finally { setBusy(false) }
  }
  return <div className="shrink-0">
    <button type="button" className={actionClass} disabled={busy} onClick={preview} aria-label={`${label} ${doc}`}>
      <Trash2 size={14} aria-hidden />{busy && !plan ? '读取清单…' : label}
    </button>
    {!plan && error && <p role="alert" className="mt-1 max-w-64 break-words text-xs text-warn">{error}</p>}
    <dialog ref={dialog} className={dialogClass} aria-label={label} onCancel={e => { if (busy) e.preventDefault() }} onClose={() => setPlan(null)}>
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-base font-semibold">{label}并移入回收站</h2>
        <button type="button" className={actionClass} disabled={busy} aria-label="取消删除" onClick={() => dialog.current?.close()}><X size={16} /></button>
      </div>
      <p className="mt-3 break-all text-sm">{doc}</p>
      <p className="mt-3 text-sm leading-6 text-muted">{scope === 'pdf'
        ? '删除 PDF 入口，关联文档保留在列表，但暂停参与文献检索。共享此 PDF 的其他文档也会受到影响。'
        : '文档将从文章列表和检索中移除。关联 PDF 若仍被其他文档使用，会保留其访问入口。'}</p>
      <p className="mt-2 text-sm leading-6 text-muted">可在回收站恢复。原件保留用于历史证据，不释放磁盘空间。</p>
      {plan && <>
        <p className="mt-4 text-sm font-medium">关联文件</p>
        <ul className="mt-1 space-y-1 text-xs leading-5 text-muted">{plan.files.map(file => <li key={file.name} className="break-all">{file.kind} · {file.name}{file.sha256 === null ? '（文件已缺失）' : ''}</li>)}</ul>
        {scope === 'pdf' && <p className="mt-3 text-sm">影响 {plan.affected_docs.length} 份文档。</p>}
      </>}
      {error && <p role="alert" className="mt-3 break-words text-sm text-warn">{error}</p>}
      <div className="mt-5 flex justify-end gap-2">
        <button type="button" className={actionClass} disabled={busy} onClick={() => dialog.current?.close()}>取消</button>
        <button type="button" className={`${actionClass} border-warn text-warn`} disabled={busy || !plan} onClick={remove}>{busy ? '正在删除…' : '确认移入回收站'}</button>
      </div>
    </dialog>
  </div>
}

export function LibraryTrashButton({ onChanged }: { onChanged: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [items, setItems] = useState<RagTrashItem[]>([])
  const [loading, setLoading] = useState(false)
  const [restoring, setRestoring] = useState('')
  const [error, setError] = useState('')
  const open = async () => {
    dialog.current?.showModal(); setLoading(true); setError('')
    try { setItems((await api.ragTrash()).items) } catch (e) { setError(message(e)) } finally { setLoading(false) }
  }
  const restore = async (id: string) => {
    setRestoring(id); setError('')
    try {
      const response = await api.ragRestore(id)
      if (!response.ok) throw new Error(response.error || '恢复未完成')
      setItems(rows => rows.filter(row => row.id !== id)); onChanged()
    } catch (e) { setError(message(e)) } finally { setRestoring('') }
  }
  return <>
    <button type="button" className={actionClass} onClick={open}><Trash2 size={14} aria-hidden />回收站</button>
    <dialog ref={dialog} className={dialogClass} aria-label="文章库回收站">
      <div className="flex items-center justify-between gap-3"><h2 className="text-base font-semibold">文章库回收站</h2>
        <button type="button" className={actionClass} aria-label="关闭回收站" onClick={() => dialog.current?.close()}><X size={16} /></button></div>
      <p className="mt-3 text-sm leading-6 text-muted">恢复后重新显示。若同一文档和 PDF 分别被删除，需要分别恢复。</p>
      {error && <p role="alert" className="mt-3 text-sm text-warn">{error}</p>}
      {loading ? <p role="status" className="py-5 text-sm">正在读取回收记录…</p> : items.length === 0
        ? <p className="py-5 text-sm text-muted">回收站为空。删除的文章、卡片或 PDF 会显示在这里。</p>
        : <ul className="mt-4 divide-y divide-line">{items.map(row => <li key={row.id} className="flex flex-wrap items-center gap-3 py-3">
          <div className="min-w-0 flex-1 break-all text-xs leading-5"><p>{row.doc}</p><p className="text-muted">{row.scope === 'pdf' ? 'PDF' : '文档'} · {new Date(row.deleted_at).toLocaleString()}</p></div>
          <button type="button" className={actionClass} disabled={Boolean(restoring)} onClick={() => restore(row.id)}><RotateCcw size={14} aria-hidden />{restoring === row.id ? '恢复中…' : '恢复'}</button>
        </li>)}</ul>}
    </dialog>
  </>
}
