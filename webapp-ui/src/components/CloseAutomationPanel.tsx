import { useCallback, useEffect, useState } from 'react'
import './close-automation.css'
import { DailyPipelinePanel, type PipelineView } from './DailyPipelinePanel'

type Settings = { enabled: boolean; start_time: string; retry_minutes: number; max_attempts: number }
type Producer = { contract_status: string; issues: string[]; collector_running: boolean;
  last_failure: { at: string | null; message: string } | null; next_action: string }
type Stage = { name: string; status: string; message?: string; reused?: boolean; result?: {
  state?: string; date?: string; observed_session?: string; training_end?: string;
  posterior_4?: Record<string, number>; blockers?: unknown[]; input_session?: string;
  score_session?: string; score_count?: number; producer?: Producer
} }
type Run = { id: string; session: string; trigger: string; status: string; started_at: string; finished_at: string | null; stages: Stage[] }
type View = { settings: Settings; expected_session: string | null; gate: string; message: string; runs: Run[];
  pipeline?: PipelineView;
  schedule?: { status: string; message: string; next_check_at: string | null; active: boolean;
    automatic_attempts: number; manual_attempts: number; remaining_attempts: number };
  last_successes?: Record<string, { id: string; session: string; finished_at: string | null }> }
const labels: Record<string, string> = { COMPLETED: '已完成', WAITING_DATA: '等待数据', BLOCKED: '已阻断',
  FAILED: '运行失败', RUNNING: '正在运行', PARTIAL: '部分完成', INTERRUPTED: '上次运行中断', QUEUED: '已提交',
  WAITING_CLOSE: '等待收盘', CALENDAR_UNAVAILABLE: '日历待核验', CUTOFF: '今日已截止' }
const names: Record<string, string> = { index: '沪深 300 日线', hmm: 'HMM 市场状态', d2: 'D2 当日评分', mvo: 'MVO 目标权重' }
const blockerText = (value: unknown) => {
  const text = typeof value === 'string' ? value : JSON.stringify(value)
  if (text.includes('LIMIT_STATE_UNKNOWN') || text.includes('COVERAGE_UNKNOWN')) return '涨跌停状态或数据覆盖范围尚未核实。'
  if (text.includes('Adjprcwd coverage')) return '权威复权数据尚未覆盖所需日期。'
  if (text.includes('lifecycle reconstruction')) return '证券上市、退市与交易资格尚未按训练口径核实。'
  if (text.includes('diagnostic features incomplete')) return '部分证券的必要特征仍不完整。'
  if (text.includes('no approved current inference package')) return '尚无通过验收的当日模型输入。'
  if (text.includes('cross-source coverage/conflict gate failed')) return '多数据源覆盖或差异核对未通过。'
  return text
}
const dateTime = (value: string) => new Date(value).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false })

async function request<T>(path = '', body?: unknown): Promise<T> {
  const response = await fetch('/api/workspace/close-automation' + path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  const text = await response.text()
  let result
  try { result = JSON.parse(text) } catch { throw new Error('收盘任务服务尚未加载，请刷新或检查服务版本。') }
  if (!response.ok) throw new Error(result.error || '收盘任务请求失败')
  return result as T
}

export function CloseAutomationPanel() {
  const [data, setData] = useState<View | null>(null)
  const [draft, setDraft] = useState<Settings | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [selectedId, setSelectedId] = useState('')
  const load = useCallback(async () => {
    const value = await request<View>()
    setData(value); setDraft(previous => previous ?? value.settings); setError('')
  }, [])
  useEffect(() => {
    let alive = true
    const refresh = async () => {
      try {
        const value = await request<View>()
        if (alive) { setData(value); setDraft(previous => previous ?? value.settings); setError('') }
      } catch (e) { if (alive) setError(String(e)) }
    }
    void refresh()
    const timer = window.setInterval(() => { if (document.visibilityState === 'visible') void refresh() }, 5000)
    return () => { alive = false; window.clearInterval(timer) }
  }, [])
  const latest = data?.runs.find(r => r.id === selectedId) || data?.runs[0]
  const active = data?.schedule?.active ?? data?.runs[0]?.status === 'RUNNING'
  const save = async () => {
    setBusy(true); setError(''); setNotice('')
    try {
      const value = await request<Settings>('/settings', draft)
      setDraft(value); await load(); setNotice(value.enabled ? '收盘自动运行已开启。网站服务保持运行时生效。' : '自动运行已暂停，已提交的任务会完成并保存结果。')
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  const run = async () => {
    setSubmitting(true); setError(''); setNotice('')
    try {
      const value = await request<{status: string; message?: string}>('/run', {})
      setSelectedId('')
      setNotice(value.message || (value.status === 'QUEUED' ? '任务已提交，阶段结果将自动刷新。' : '已有任务正在运行。'))
      await load()
    } catch (e) { setError(String(e)) } finally { setSubmitting(false) }
  }
  const download = () => {
    if (!latest) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(latest, null, 2)], { type: 'application/json' }))
    const a = document.createElement('a')
    a.href = url; a.download = 'close-run-' + latest.session + '-' + latest.id + '.json'; a.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  const button = 'min-h-11 rounded-md border border-line px-4 py-2 text-sm focus-visible:outline-2 focus-visible:outline-brand disabled:opacity-50'
  return <section aria-labelledby="close-automation-heading" className="space-y-4 rounded-xl border border-line p-4">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="space-y-1">
        <h2 id="close-automation-heading" className="font-semibold">收盘自动运行</h2>
        <p className="text-sm text-muted">北京时间 · 数据就绪后分别计算 · 失败与缺口保留记录</p>
      </div>
      <button type="button" className={button + ' bg-action text-white hover:bg-action-hover'}
        disabled={submitting || active || data?.gate !== 'READY'} onClick={() => void run()}>
        {submitting ? '正在提交…' : active ? '正在运行…' : '立即检查并运行'}
      </button>
    </div>
    {error && <p role="alert" className="break-words text-sm text-bad">{error}</p>}
    {notice && <p role="status" className="text-sm text-brand">{notice}</p>}
    {!data && !error && <p role="status" className="text-sm text-muted">正在读取收盘任务…</p>}
    {data && <>
      {data.pipeline && <DailyPipelinePanel data={data.pipeline} />}
      <p className="text-sm">{data.settings.enabled ? '自动运行已开启' : '自动运行已暂停'} · {data.expected_session || '目标交易日待就绪'} · {data.message}</p>
      {data.schedule && <div className="space-y-1 rounded-lg bg-panel2 p-3 text-sm" data-testid="close-schedule">
        <p>{data.schedule.message}</p>
        <p>下次计划检查：{data.schedule.next_check_at ? dateTime(data.schedule.next_check_at) : '暂无计划时间'}</p>
        <p className="text-xs text-muted">今日自动尝试 {data.schedule.automatic_attempts} / {data.settings.max_attempts} 次 · 剩余 {data.schedule.remaining_attempts} 次 · 手动 {data.schedule.manual_attempts} 次</p>
        <p className="text-xs text-muted">计划时间以服务持续运行且日历有效为前提；输入更新时会重新检查。</p>
      </div>}
      <p className="text-xs text-muted">网站服务需保持运行。每个交易日开始检查，23:00 截止；不会自动补算错过日期。</p>
      {data.last_successes && <div className="flex flex-wrap gap-x-4 gap-y-2 text-xs text-muted" aria-label="各阶段最近成功">
        {Object.entries(names).map(([key, title]) => <span key={key}>{title}：{data.last_successes?.[key]?.session || '尚无成功记录'}</span>)}
        <p className="w-full">以上为各阶段历史最近成功日期，不代表当日全部完成。</p>
      </div>}
      {draft && <details><summary className="min-h-11 cursor-pointer py-3 text-sm font-medium">自动运行设置</summary>
        <form onSubmit={e => { e.preventDefault(); void save() }} className="flex flex-wrap items-end gap-4 rounded-lg bg-panel2 p-3">
          <label className="flex min-h-11 items-center gap-2 text-sm"><input type="checkbox" checked={draft.enabled} onChange={e => setDraft({ ...draft, enabled: e.target.checked })}/>开启自动运行</label>
          <label className="text-sm">开始时间<input aria-label="开始时间" type="time" min="15:10" max="22:00" required value={draft.start_time} onChange={e => setDraft({ ...draft, start_time: e.target.value })} className="mt-1 block min-h-11 rounded border border-line bg-panel px-2"/></label>
          <label className="text-sm">重试间隔（分钟）<input type="number" min="5" max="60" required value={draft.retry_minutes} onChange={e => setDraft({ ...draft, retry_minutes: Number(e.target.value) })} className="mt-1 block min-h-11 w-32 rounded border border-line bg-panel px-2"/></label>
          <label className="text-sm">每日自动尝试上限<input type="number" min="1" max="24" required value={draft.max_attempts} onChange={e => setDraft({ ...draft, max_attempts: Number(e.target.value) })} className="mt-1 block min-h-11 w-32 rounded border border-line bg-panel px-2"/></label>
          <button type="submit" className={button} disabled={busy}>{busy ? '正在保存…' : '保存设置'}</button>
        </form>
      </details>}
      {latest ? <>
        <div className="flex flex-wrap justify-between gap-2 border-t border-line pt-3 text-sm">
          <strong>{latest.session} · {labels[latest.status] || latest.status} · {latest.trigger === 'scheduled' ? '自动' : '手动'}</strong>
          <span className="text-muted">开始于 {dateTime(latest.started_at)}</span>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="min-w-0 flex-1 text-sm">查看运行
            <select aria-label="查看运行" value={selectedId} onChange={e => setSelectedId(e.target.value)} className="mt-1 block min-h-11 w-full max-w-full rounded border border-line bg-panel px-2">
              <option value="">最新运行（自动更新）</option>
              {data.runs.map(r => <option key={r.id} value={r.id}>{dateTime(r.started_at)} · {labels[r.status] || r.status}</option>)}
            </select>
          </label>
          <button type="button" className={button} onClick={download}>下载本次记录</button>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          {latest.stages.map(stage => <div key={stage.name} className="min-w-0 space-y-2 rounded-lg border border-line p-3">
            <div className="flex flex-wrap justify-between gap-2 text-sm"><h3 className="font-medium">{names[stage.name]}</h3>
              <span className={stage.status === 'COMPLETED' ? 'text-ok' : stage.status === 'FAILED' ? 'text-bad' : 'text-warn'}>{labels[stage.status] || stage.status}</span></div>
            <p className="break-words text-sm text-muted">{stage.message || '正在检查输入…'}</p>
            {stage.reused && <p className="text-xs text-muted">已核验并复用相同版本的当日结果</p>}
            {stage.result?.state && <p className="text-sm">{stage.result.state} · {stage.result.date || stage.result.observed_session}</p>}
            {stage.result?.posterior_4 && <p className="text-xs text-muted">{Object.entries(stage.result.posterior_4).map(([key, value]) => `${key} ${(value * 100).toFixed(2)}%`).join(' · ')}</p>}
            {stage.result?.score_session && <p className="text-sm">评分日期 {stage.result.score_session} · {stage.result.score_count} 只证券</p>}
            {stage.result?.input_session && !stage.result?.score_session && <p className="text-xs text-muted">最近输入日期：{stage.result.input_session}</p>}
            {!!stage.result?.blockers?.length && <details className="text-sm"><summary className="min-h-11 cursor-pointer py-3 text-warn">查看输入缺口（{stage.result.blockers.length}）</summary>
              <ul className="list-disc space-y-1 break-words pl-5 text-muted">{stage.result.blockers.map((v, i) => <li key={i}>{blockerText(v)}</li>)}</ul>
            </details>}
            {stage.result?.producer && <details className="text-sm" data-testid="d2-producer">
              <summary className="min-h-11 cursor-pointer py-3">查看 D2 采集诊断</summary>
              <div className="space-y-2 break-words text-xs text-muted">
                <p>采集配置：{stage.result.producer.contract_status === 'READY' ? '绑定核验通过' : '绑定待修复'} · 采集器：{stage.result.producer.collector_running ? '运行中' : '未运行'}</p>
                {stage.result.producer.issues.map(issue => <p key={issue}>{issue}</p>)}
                {stage.result.producer.last_failure && <p>历史失败：{stage.result.producer.last_failure.at ? dateTime(stage.result.producer.last_failure.at) : '时间不可用'} · {stage.result.producer.last_failure.message}</p>}
                <p>{stage.result.producer.next_action}</p>
                <p>诊断为本次检查时的快照；配置核验通过不等于当日模型输入获准。</p>
              </div>
            </details>}
          </div>)}
        </div>
      </> : <p className="text-sm text-muted">尚无运行记录。收盘并到达设定时间后，可检查当日数据。</p>}
      {data.runs.length > 1 && <details><summary className="min-h-11 cursor-pointer py-3 text-sm">最近运行记录（{data.runs.length}）</summary>
        <ul className="space-y-2 text-sm">{data.runs.map(r => <li key={r.id} className="flex flex-wrap justify-between gap-2 border-t border-line py-2"><span>{r.session} · {labels[r.status] || r.status}</span><span className="text-muted">{dateTime(r.started_at)}</span></li>)}</ul>
      </details>}
    </>}
  </section>
}
