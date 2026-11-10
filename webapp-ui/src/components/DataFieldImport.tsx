import { useEffect, useRef, useState } from 'react'

type Field = { id: string; label: string; units: string[] }
type Column = { id: string; header: string; samples: string[]; suggestions: { target: string; reason: string; score: number }[] }
type Inspection = { id: string; profile: string; filename: string; row_count: number; columns: Column[]; fields: Field[] }
type Mapping = Record<string, { target: string; unit: string }>
type Report = { status: string; issue_count: number; row_count: number; valid_rows: number; issues: { row: number | null; field: string; reason: string }[]; normalized_sample: Record<string, string>[] }
type Saved = { id: string; name: string; source_filename: string; report: Report }
const control = 'rounded-md border border-line bg-panel px-3 py-2 text-sm text-ink focus-visible:outline-2 focus-visible:outline-brand disabled:opacity-50'
async function request<T>(action: string, body?: unknown): Promise<T> {
  const response = await fetch('/api/workspace/data-import/' + action, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const data = await response.json(); if (!response.ok) throw new Error(data.error || '请求失败，请重试'); return data
}
function download(value: Saved) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a'); link.href = url; link.download = value.id + '.json'; link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
export function DataFieldImport() {
  const [profile, setProfile] = useState('daily'), [text, setText] = useState(''), [inspection, setInspection] = useState<Inspection | null>(null)
  const [mapping, setMapping] = useState<Mapping>({}), [metadata, setMetadata] = useState<Record<string, string>>({})
  const [name, setName] = useState(''), [report, setReport] = useState<Report | null>(null), [saved, setSaved] = useState<Saved[]>([])
  const [ai, setAi] = useState<Record<string, string>>({}), [error, setError] = useState(''), [notice, setNotice] = useState(''), [busy, setBusy] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  useEffect(() => { let active = true; request<{ mappings: Saved[] }>('list').then(data => { if (active) setSaved(data.mappings) }).catch(e => { if (active) setError(String(e)) }); return () => { active = false } }, [])
  function invalidate() { setInspection(null); setReport(null); setMapping({}); setAi({}); setNotice(''); setMetadata({}) }
  async function run(action: string, body: unknown) {
    setBusy(true); setError(''); setNotice('')
    try {
      if (action === 'inspect') {
        setInspection(null); setReport(null); setAi({}); setMetadata({})
        const data = await request<Inspection>(action, { ...(body as object), profile }); setInspection(data)
        setMapping(Object.fromEntries(data.columns.filter(c => c.suggestions[0]?.score === 1).map(c => [c.id, { target: c.suggestions[0].target, unit: '' }])))
      } else if (action === 'suggest') {
        const data = await request<{ proposals: Record<string, string>; receipt_id: string }>(action, body)
        setAi(data.proposals); setMetadata(previous => ({ ...previous, ai_suggestion_id: data.receipt_id })); setReport(null)
        setNotice('AI 建议已返回，未自动覆盖映射。请逐列核对后选择。')
      } else if (action === 'check') setReport(await request<Report>(action, body))
      else {
        const data = await request<Saved>(action, body); setReport(data.report); setSaved(previous => [data, ...previous.filter(x => x.id !== data.id)])
        setNotice('已保存映射草稿：' + data.name + (data.report.issue_count ? '；仍有待解决问题，详见检查结果。' : '；字段与值域检查完成，后续仍需数据准入。'))
      }
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  async function upload(value?: File) {
    if (!value) return
    if (value.size > 2 * 1024 * 1024) { setError('文件超过 2 MiB'); return }
    const bytes = new Uint8Array(await value.arrayBuffer()); let binary = ''
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
    await run('inspect', { filename: value.name, base64: btoa(binary) })
  }
  function setField(id: string, target: string) {
    setMapping(previous => { const next = { ...previous }; if (target) next[id] = { target, unit: '' }; else delete next[id]; return next }); setReport(null)
  }
  const body = { preview_id: inspection?.id, mapping, metadata, name }
  return <section className="space-y-5" aria-labelledby="data-mapping-heading">
    <header><h1 id="data-mapping-heading" className="text-xl font-semibold">数据字段映射</h1><p className="mt-2 max-w-3xl text-sm leading-6 text-muted">查看表头与样本，确认字段和单位，再检查整张表。支持 CSV、TSV、TXT、XLSX，首行为字段名，最多 2000 行、64 列、2 MiB。</p></header>
    {error && <p role="alert" className="rounded-md border border-warn p-3 text-sm">{error}</p>}
    {notice && <p role="status" className="text-sm">{notice}</p>}
    <fieldset className="space-y-3 rounded-xl border border-line bg-panel p-4 sm:p-6" disabled={busy}>
      <label className="grid max-w-sm gap-2 text-sm">数据表类型<select className={control} value={profile} onChange={e => { setProfile(e.target.value); invalidate() }}><option value="daily">日线行情表（人民币价格）</option><option value="financial">财务指标表</option></select></label>
      <label className="grid gap-2 text-sm">粘贴带表头的数据<textarea className={control + ' w-full resize-y'} rows={4} value={text} onChange={e => { setText(e.target.value); invalidate() }} placeholder={profile === 'daily' ? 'Stkcd,Trddt,Clsprc\n000001,2026-11-03,10.20' : '证券代码,报告期,公告日,营业收入\n000001,2025-12-31,2026-03-20,10000'} /></label>
      <div className="flex flex-wrap gap-3"><button className={control + ' min-h-11'} type="button" disabled={!text.trim() || busy} onClick={() => void run('inspect', { text })}>识别表头与样本</button><button className={control + ' min-h-11'} type="button" onClick={() => file.current?.click()}>选择数据文件</button></div>
      <input ref={file} type="file" className="hidden" aria-label="上传数据表" accept=".csv,.txt,.tsv,.xlsx" onChange={e => { void upload(e.target.files?.[0]); e.target.value = '' }} />
      {busy && <p role="status" className="text-sm text-muted">正在处理，请稍候…</p>}
    </fieldset>
    {inspection && <>
      <div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold">确认字段映射</h2><p className="mt-1 text-sm text-muted">{inspection.filename} · {inspection.row_count} 行；展示前 5 个样本，检查时覆盖全部行。</p></div><button className={control} type="button" disabled={busy} onClick={() => void run('suggest', { preview_id: inspection.id })}>AI 建议（仅发送表头）</button></div>
      <div className="overflow-x-auto rounded-lg border border-line" role="region" aria-label="字段映射表，可横向滚动" tabIndex={0}>
        <table className="w-full min-w-[720px] text-left text-sm"><thead className="bg-panel2"><tr>{['原始字段', '样本值', '建议依据', '目标字段', '原始单位'].map(x => <th key={x} scope="col" className="p-3 font-medium">{x}</th>)}</tr></thead><tbody>{inspection.columns.map(column => {
          const selected = mapping[column.id], field = inspection.fields.find(x => x.id === selected?.target)
          return <tr key={column.id} className="border-t border-line"><th scope="row" className="max-w-40 break-all p-3 font-medium">{column.header}</th><td className="max-w-48 break-all p-3 text-xs">{column.samples.join(' / ')}</td><td className="max-w-44 p-3 text-xs text-muted">{column.suggestions.map(s => inspection.fields.find(f => f.id === s.target)?.label + '：' + s.reason).join('；') || '未命中规则，请手动选择'}{ai[column.id] && <button type="button" disabled={busy} className="mt-2 block text-brand underline underline-offset-4" onClick={() => setField(column.id, ai[column.id])}>采用 AI 建议：{inspection.fields.find(f => f.id === ai[column.id])?.label}</button>}</td><td className="p-3"><select aria-label={column.header + ' 目标字段'} disabled={busy} className={control} value={selected?.target || ''} onChange={e => setField(column.id, e.target.value)}><option value="">忽略此列</option>{inspection.fields.map(f => <option key={f.id} value={f.id}>{f.label}</option>)}</select></td><td className="p-3">{field?.units.length ? <select aria-label={column.header + ' 原始单位'} className={control} disabled={busy} value={selected?.unit || ''} onChange={e => { setMapping(previous => ({ ...previous, [column.id]: { ...previous[column.id], unit: e.target.value } })); setReport(null) }}><option value="">请选择单位</option>{field.units.map(unit => <option key={unit}>{unit}</option>)}</select> : '—'}</td></tr>
        })}</tbody></table>
      </div>
      <div className="grid gap-3 sm:grid-cols-2"><label className="grid gap-2 text-sm">数据来源与版本<input className={control} value={metadata.source || ''} disabled={busy} placeholder="供应商、数据集、导出日期或版本" onChange={e => { setMetadata(p => ({ ...p, source: e.target.value })); setReport(null) }} /></label>{profile === 'financial' && <>
        <label className="grid gap-2 text-sm">统一币种（未映射币种列时）<select className={control} value={metadata.currency || ''} disabled={busy} onChange={e => { setMetadata(p => ({ ...p, currency: e.target.value })); setReport(null) }}><option value="">请选择</option>{['CNY', 'USD', 'HKD'].map(x => <option key={x}>{x}</option>)}</select></label>
        <label className="grid gap-2 text-sm">统一报表口径（未映射口径列时）<select className={control} value={metadata.statement_scope || ''} disabled={busy} onChange={e => { setMetadata(p => ({ ...p, statement_scope: e.target.value })); setReport(null) }}><option value="">请选择</option><option value="consolidated">合并</option><option value="parent">母公司</option></select></label>
        <label className="grid gap-2 text-sm">其他指标名称与口径<input className={control} disabled={busy} value={metadata.metric_name || ''} onChange={e => { setMetadata(p => ({ ...p, metric_name: e.target.value })); setReport(null) }} /></label></>}
      </div>
      <button type="button" disabled={busy} className={control + ' min-h-11'} onClick={() => void run('check', body)}>检查全部数据行</button>
      {report && <div className="space-y-3 border-t border-line pt-4"><h2 className="font-semibold">{report.issue_count ? '仍有待解决问题' : '字段与值域检查完成'}</h2><p className="text-sm text-muted">{report.row_count} 行数据 · {report.valid_rows} 行通过当前检查 · {report.issue_count} 个问题。证券身份、复权、覆盖与历史可得性仍需独立准入。</p>
        {!!report.issues.length && <ul className="max-h-60 overflow-auto text-sm leading-7">{report.issues.slice(0, 30).map((issue, index) => <li key={index}>{issue.row ? '第 ' + issue.row + ' 行' : '映射配置'} · {inspection.fields.find(f => f.id === issue.field)?.label || issue.field}：{issue.reason}</li>)}{report.issues.length > 30 && <li>其余问题保留在完整导出记录中。</li>}</ul>}
        <details><summary className="cursor-pointer text-sm">规范化样本（最多 10 行）</summary><pre className="mt-2 max-h-60 overflow-auto rounded-md bg-panel2 p-3 text-xs">{JSON.stringify(report.normalized_sample, null, 2)}</pre></details>
        <div className="flex flex-wrap items-end gap-3"><label className="grid gap-2 text-sm">映射版本名称<input className={control} maxLength={80} value={name} disabled={busy} onChange={e => setName(e.target.value)} /></label><button className="min-h-11 rounded-md bg-brand px-4 py-2 text-sm text-white disabled:opacity-50" type="button" disabled={busy || !name.trim()} onClick={() => void run('save', body)}>保存映射草稿</button></div>
      </div>}
    </>}
    <section className="border-t border-line pt-4" aria-label="已保存映射"><h2 className="font-semibold">已保存映射</h2>{!saved.length && <p className="mt-2 text-sm text-muted">确认并检查后保存版本，可导出映射、来源摘要及全部问题记录。</p>}<ul className="divide-y divide-line">{saved.map(item => <li key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-3"><span className="break-all text-sm">{item.name} · {item.report.row_count} 行 · {item.report.issue_count} 个待解决问题</span><button type="button" className={control} onClick={() => download(item)}>导出完整映射</button></li>)}</ul></section>
  </section>
}
