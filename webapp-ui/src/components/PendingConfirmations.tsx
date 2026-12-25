import { afterCommit } from '../lib/afterCommit'
import { useCallback, useEffect, useRef, useState } from 'react'
import { CheckCheck, Play, RefreshCw } from 'lucide-react'
import { api, type ConfirmationSelection, type ConfirmPendingResult, type PendingFactorRow } from '../lib/api'
import { useWorkspace } from '../state'
import { Btn, Panel, PanelHead } from './ui'

type Materials = Partial<Omit<ConfirmationSelection, 'ast_hash'>>
const combine = (results: ConfirmPendingResult[]): ConfirmPendingResult => ({
  submitted: results.reduce((n, r) => n + r.submitted, 0),
  runs: results.flatMap((r) => r.runs), skipped: results.flatMap((r) => r.skipped ?? []),
  warnings: results.flatMap((r) => r.warnings ?? []),
})

export function PendingConfirmations() {
  const { runs, openTask } = useWorkspace()
  const [rows, setRows] = useState<PendingFactorRow[]>([])
  const [expanded, setExpanded] = useState(() => location.hash === '#confirmation-queue')
  useEffect(() => {
    const reveal = () => {
      if (location.hash !== '#confirmation-queue') return
      setExpanded(true)
      document.getElementById('confirmation-queue')?.scrollIntoView({block:'start'})
    }
    reveal()
    window.addEventListener('hashchange', reveal)
    return () => window.removeEventListener('hashchange', reveal)
  }, [])
  const [loaded, setLoaded] = useState(false)
  const [loadError, setLoadError] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [materials, setMaterials] = useState<Record<string, Materials>>({})
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const [result, setResult] = useState<ConfirmPendingResult | null>(null)
  const [submittedNames, setSubmittedNames] = useState<Record<string, string>>({})
  const flight = useRef(false)
  const attempt = useRef<{ key: string; ids: string[] } | null>(null)
  const runChanges = runs.map((r) => `${r.runId}:${r.status}`).join('|')
  const load = useCallback(async () => {
    try {
      const data = await api.pending()
      setRows(data.rows); setLoaded(true); setLoadError('')
      setSelected((prev) => new Set([...prev].filter((key) => data.rows.some((r) => r.ast_hash === key))))
    } catch (e) { setLoadError(`待确认列表读取失败：${e instanceof Error ? e.message : String(e)}。请刷新列表。`) }
  }, [])
  useEffect(() => afterCommit(() => { void load() }), [load, runChanges])

  const chosen = (row: PendingFactorRow): ConfirmationSelection => {
    const edit = materials[row.ast_hash] ?? {}
    const first = row.confirmation?.contracts.find((c) => c.available)
    return { ast_hash: row.ast_hash, hyp_id: edit.hyp_id ?? first?.hyp_id ?? '',
      contract_sha256: edit.contract_sha256 ?? first?.contract_sha256 ?? '',
      run_id: edit.run_id ?? first?.run_id ?? '', holdoutToken: edit.holdoutToken ?? '' }
  }
  const patch = (key: string, fields: Materials) => setMaterials((prev) => ({ ...prev, [key]: { ...prev[key], ...fields } }))
  const submit = async (keys: string[]) => {
    if (flight.current || !keys.length) return
    flight.current = true; setBusy(true); setError(''); setResult(null)
    const targets = rows.filter((r) => keys.includes(r.ast_hash))
    const items = targets.map(chosen)
    setSubmittedNames(Object.fromEntries(targets.map((r) => [r.ast_hash, r.name || r.factor_id])))
    // Retain request IDs across an interrupted response, never in browser storage.
    const key = JSON.stringify(items)
    const chunks = Array.from({ length: Math.ceil(items.length / 100) }, (_, i) => items.slice(i * 100, (i + 1) * 100))
    if (!attempt.current || attempt.current.key !== key) attempt.current = { key, ids: chunks.map(() => crypto.randomUUID()) }
    const results: ConfirmPendingResult[] = []
    try {
      for (let i = 0; i < chunks.length; i++) {
        setProgress(`正在提交第 ${i + 1} / ${chunks.length} 批，请等待逐项核验…`)
        results.push(await api.confirmPending(attempt.current.ids[i], chunks[i]))
        setResult(combine(results))
      }
      attempt.current = null
      setMaterials((prev) => Object.fromEntries(Object.entries(prev).map(([ast, data]) => [ast, keys.includes(ast) ? { ...data, holdoutToken: '' } : data])))
      await load()
    } catch (e) {
      setError(`本次提交未完整返回：${e instanceof Error ? e.message : String(e)}。保持材料不变再次提交可恢复本次结果；已提交任务不会重复启动。`)
    } finally { flight.current = false; setBusy(false); setProgress('') }
  }
  const allSelected = rows.length > 0 && selected.size === rows.length
  return <div id="confirmation-queue">
    <button type="button" className="queue-switch" aria-expanded={expanded} aria-controls="queue-content"
      disabled={busy} onClick={() => setExpanded(!expanded)}>
      <strong>严格确认队列</strong>
      <span>{loadError ? '读取失败，请展开重试' : !loaded ? '读取中…' : busy ? progress : `待确认 ${rows.length} 项 · 已选 ${selected.size} 项`}</span>
      <span>{expanded ? '收起' : '展开'}</span>
    </button>
    <div hidden={!expanded} id="queue-content"><Panel>
    <PanelHead title="预筛通过 · 严格确认" sub="勾选候选后提交，或一键处理全部。每项使用对应的冻结合同和独立评价授权。"
      right={<Btn disabled={busy} onClick={() => void load()}><RefreshCw size={13} /> 刷新列表</Btn>} />
    <div className="space-y-3 p-5">
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" aria-label="全选待确认因子"
          ref={(el) => { if (el) el.indeterminate = selected.size > 0 && !allSelected }} checked={allSelected}
          disabled={busy || !rows.length} onChange={(e) => setSelected(e.target.checked ? new Set(rows.map((r) => r.ast_hash)) : new Set())} /> 全选</label>
        <span className="text-xs text-muted">已选 {selected.size} / {rows.length} 项</span>
        <Btn variant="primary" disabled={busy || !selected.size} onClick={() => void submit([...selected])}>
          <Play size={13} /> 严格确认所选（{selected.size}）</Btn>
        <Btn disabled={busy || !rows.length} onClick={() => void submit(rows.map((r) => r.ast_hash))}>
          <CheckCheck size={13} /> 一键严格确认全部（{rows.length}）</Btn>
      </div>
      {!loaded && !loadError && <p role="status" className="text-sm text-muted">正在读取预筛通过的因子…</p>}
      {loaded && !rows.length && <p className="text-sm text-muted">当前没有待确认因子。通过预筛的真实数据候选会显示在这里；已提交任务可在历史结果中查看。</p>}
      {loadError && <p role="alert" className="text-sm text-bad">{loadError}</p>}
      <ul className="divide-y divide-line" aria-label="通过预筛的待确认因子">
        {rows.map((row) => {
          const value = chosen(row), contracts = row.confirmation?.contracts ?? []
          const bound = contracts.find((c) => c.hyp_id === value.hyp_id && c.contract_sha256 === value.contract_sha256)
          return <li key={row.ast_hash} className="py-3 first:pt-0">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <label className="flex min-w-0 flex-1 items-start gap-2 text-sm font-medium">
                <input className="mt-1" type="checkbox" aria-label={`选择 ${row.name || row.factor_id}`} checked={selected.has(row.ast_hash)}
                  disabled={busy} onChange={(e) => setSelected((prev) => { const next = new Set(prev); if (e.target.checked) next.add(row.ast_hash); else next.delete(row.ast_hash); return next })} />
                <span className="min-w-0 break-words">{row.name || row.factor_id}<span className="mt-1 block text-xs font-normal text-muted">RankIC {row.rankic?.toFixed(4) ?? '—'} · ICIR {row.icir?.toFixed(3) ?? '—'} · 覆盖率 {row.coverage != null ? `${(row.coverage * 100).toFixed(1)}%` : '—'}</span></span>
              </label>
              <Btn disabled={busy} onClick={() => void submit([row.ast_hash])}>严格确认此因子</Btn>
            </div>
            <p className="mt-2 break-all font-mono text-xs text-muted">{row.expression}</p>
            <a className="text-xs text-brand" href={`?page=history&candidate=${encodeURIComponent(row.ast_hash)}#validation`}>核对预筛证据与确认草稿 →</a>
            <p className={`mt-2 text-xs ${bound?.available ? 'text-ok' : 'text-warn'}`}>
              {bound?.available ? '确认材料已登记；提交时核验代码、数据及一次性授权。' : row.confirmation?.reason || bound?.reason || '请提供本因子的冻结确认材料。'}</p>
            <details className="mt-2" open={Boolean(bound?.available)}>
              <summary className="cursor-pointer text-xs text-brand">确认合同与一次性授权</summary>
              <div className="mt-2 grid gap-3 grid-cols-2">
                {contracts.length > 0 && <label className="text-xs text-muted col-span-2">选择已登记合同
                  <select aria-label={`${row.name} 确认合同`} disabled={busy} value={bound?.hyp_id ?? ''}
                    className="mt-1 block w-full rounded border border-line bg-bg px-3 py-2 text-sm"
                    onChange={(e) => { const c = contracts.find((o) => o.hyp_id === e.target.value); if (c) patch(row.ast_hash, { hyp_id:c.hyp_id, contract_sha256:c.contract_sha256, run_id:c.run_id, holdoutToken:'' }) }}>
                    <option value="">选择合同</option>{contracts.map((c) => <option key={c.hyp_id} value={c.hyp_id} disabled={!c.available}>{c.title} · {c.available ? c.execution.start_date + '～' + c.execution.end_date : c.reason}</option>)}
                  </select></label>}
                {bound && <p className="text-xs text-muted col-span-2">确认区间 {bound.execution.start_date}～{bound.execution.end_date} · {bound.execution.data_source} · {bound.execution.universe}。确认计算使用合同中的规则。</p>}
                <label className="text-xs text-muted col-span-2">一次性独立评价授权码
                  <input type="password" autoComplete="off" aria-label={`${row.name} 一次性授权码`} disabled={busy}
                    value={value.holdoutToken} onChange={(e) => patch(row.ast_hash, { holdoutToken:e.target.value })}
                    className="mt-1 block w-full rounded border border-line bg-bg px-3 py-2 text-sm" placeholder="仅本次提交使用，不写入浏览器存储或报告" /></label>
                <details className="col-span-2"><summary className="cursor-pointer text-xs text-muted">手动填写已冻结合同身份</summary>
                  <div className="mt-2 grid gap-2 grid-cols-2">
                    {([['hyp_id','合同编号'],['run_id','确认任务编号'],['contract_sha256','冻结校验值']] as const).map(([field,label]) => <label key={field} className="text-xs text-muted">{label}<input disabled={busy} aria-label={`${row.name} ${label}`} value={value[field]} onChange={(e) => patch(row.ast_hash, {[field]:e.target.value})} className="mt-1 block w-full rounded border border-line bg-bg px-3 py-2 font-mono text-xs" /></label>)}
                  </div>
                </details>
              </div>
            </details>
          </li>
        })}
      </ul>
      {busy && <p role="status" className="text-sm text-brand">{progress}</p>}
      {error && <p role="alert" className="break-words text-sm text-bad">{error}</p>}
      {result && <section aria-label="严格确认提交结果" className="border-t border-line pt-3 text-sm">
        <p role="status" className="font-medium">已提交 {result.submitted} 项，未提交 {result.skipped?.length ?? 0} 项。任务提交后会排队执行，结果见历史记录。</p>
        {!!result.skipped?.length && <ul aria-label="未提交原因" className="mt-2 space-y-2">{result.skipped.map((r,i) => <li key={`${r.ast_hash}-${i}`} className="break-words"><span className="font-medium">{submittedNames[r.ast_hash] || r.factor_id || '候选'}</span><p className="text-xs text-muted">{r.status === 'preregistration_required' ? '尚未登记本因子的冻结确认合同；请先补齐合同编号、冻结校验值和确认任务编号。' : r.reason}</p></li>)}</ul>}
        {!!result.runs.length && <ul className="mt-2 space-y-1" aria-label="已提交严格确认任务">{result.runs.map((r) => <li key={r.runId}><button className="text-brand underline" onClick={() => openTask(r.runId)}>查看确认任务：{r.factor.name || r.runId}</button></li>)}</ul>}
        {result.warnings?.map((w,i) => <p key={i} className="mt-2 text-xs text-warn">{w.reason}</p>)}
      </section>}
      <p className="text-xs text-muted">缺少确认材料的因子保留在队列中。确认使用冻结的表达式、日期及验收标准；探索初筛参数不覆盖严格确认。</p>
    </div>
    </Panel></div>
  </div>
}
