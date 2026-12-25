import { useEffect, useId, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { HistoryForwardResponse, HistoryForwardTrial } from '../lib/api'

const control = 'min-h-11 rounded border border-line px-3 py-2 text-sm focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand disabled:cursor-not-allowed disabled:opacity-50'
const statuses: Record<string, string> = { QUEUED: '已排队', RUNNING: '验证中', WAITING_DATA: '等待当日完整数据', OBSERVING: '持续观察中', COMPLETED: '验证任务完成', FAILED: '已中断：检查失败', CANCELLED: '已取消', INTERRUPTED: '服务中断，未自动重跑' }
const number = (v: number | null | undefined, percent = false) => v == null || !Number.isFinite(v) ? '条件不足' : percent ? `${(v * 100).toFixed(2)}%` : v.toFixed(4)

export function HistoryForwardValidationPanel({ runId }: { runId: string }) {
  const id = useId()
  const [data, setData] = useState<HistoryForwardResponse | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [mode, setMode] = useState<'replay' | 'prospective'>('replay')
  const [auto, setAuto] = useState(false)
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [selected, setSelected] = useState('')
  const alive = useRef(false)
  const request = useRef<{ signature: string; key: string } | null>(null)
  useEffect(() => {
    let active = true
    alive.current = true
    let timer: ReturnType<typeof setTimeout>
    const load = async () => {
      try {
        const d = await api.historyForward(runId)
        if (!active) return
        setData(d); setError('')
        if (d.trials.some(t => ['RUNNING', 'QUEUED'].includes(t.state))) timer = setTimeout(load, 2500)
      } catch (e) { if (active) setError(e instanceof Error ? e.message : String(e)) }
    }
    void load()
    return () => { active = false; alive.current = false; clearTimeout(timer) }
  }, [runId, refresh])
  const p = data?.precheck
  const current = data?.trials.find(t => t.id === selected) ?? data?.trials[0]
  const running = data?.trials.some(t => ['RUNNING', 'QUEUED'].includes(t.state))
  const run = async (action: () => Promise<HistoryForwardTrial>) => {
    if (busy) return
    setBusy(true); setError('')
    try {
      const t = await action()
      if (alive.current) { setSelected(t.id); setRefresh(n => n + 1) }
    } catch (e) { if (alive.current) setError(e instanceof Error ? e.message : String(e)) }
    finally { if (alive.current) setBusy(false) }
  }
  const create = () => {
    const signature = JSON.stringify({ runId, mode, start, end, auto })
    if (request.current?.signature !== signature) request.current = { signature, key: crypto.randomUUID() }
    const body = { mode, request_id: request.current.key, ...(mode === 'replay' ? { start, end } : {auto_advance: auto}) }
    void run(() => api.createHistoryForward(runId, body))
  }
  const blocked = !p || !!p.blockers.length || !!running || busy || (mode === 'replay' ? !start || !end : !p.first_forward_session)
  return <section className="min-w-0 rounded-lg border border-line bg-panel/60 p-4" aria-labelledby={id}>
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 id={id} className="font-semibold text-ink">历史因子前向验证 <span className="text-xs font-normal text-muted">v1</span></h2>
      <button type="button" className={control} disabled={busy} onClick={() => setRefresh(n => n + 1)}>刷新预检查</button>
    </div>
    <p className="mt-1 text-sm leading-6 text-muted">冻结当前因子的公式、方向与交易设计，查看后续表现。回放完成不等于因子通过认证。</p>
    {!data && !error && <p className="mt-3 text-sm text-muted" role="status">正在核对历史记录与可用日期…</p>}
    {error && <p className="mt-3 break-words text-sm text-bad" role="alert">{error}</p>}
    {p && <>
      {p.binding && <details className="mt-3 rounded border border-line bg-bg/40 px-3 py-2 text-sm" open>
        <summary className="cursor-pointer py-1 text-ink">冻结来源与交易口径</summary>
        <p className="mt-2 break-all font-mono text-xs">{p.binding.expression}</p>
        <p className="mt-2 leading-6 text-muted">方向 {p.binding.direction === 1 ? '+1（高值优先）' : '−1（低值优先）'} · 股票池 {p.binding.universe} · 标签 {p.binding.trading_design.label_horizon_days} 个交易日 · 再平衡 {p.binding.trading_design.rebalance_days} 个交易日</p>
        <p className="leading-6 text-muted">已知研究区间 {p.binding.research_start} — {p.binding.research_end} · 成本协议 {p.binding.protocol_ref}</p>
        <p className="break-all text-xs leading-5 text-muted">来源 {runId} · 配置 {p.binding_hash}</p>
      </details>}
      {!!p.blockers.length && <div className="mt-3 rounded border border-warn/40 bg-warn/5 p-3 text-sm text-warn" role="status">
        <p className="font-medium">当前记录尚不能启动</p>
        <ul className="mt-2 list-inside list-disc space-y-1">{p.blockers.map(b => <li className="break-words" key={b}>{b}</li>)}</ul>
        <p className="mt-2">缺失配置需在新的、有明确配置的研究记录中补齐；本面板不改写历史。</p>
      </div>}
      <fieldset className="mt-4" disabled={busy || !!running}>
        <legend className="text-sm font-medium">验证方式</legend>
        <div className="mt-2 grid gap-3 sm:grid-cols-2">
          {([['replay', '后续历史回放', '使用已存在的数据；独立性未证明，前向天数始终为 0。'], ['prospective', '真实前向观察', '登记后下一交易日起封存当日信号；历史补算不计入。']] as const).map(([value, title, note]) =>
            <label key={value} className={`flex min-h-11 cursor-pointer gap-3 rounded border p-3 ${mode === value ? 'border-brand bg-brand/5' : 'border-line'}`}>
              <input type="radio" name={`${id}-mode`} value={value} checked={mode === value} onChange={() => setMode(value)} className="mt-1 accent-brand" />
              <span><span className="text-sm font-medium">{title}</span><span className="mt-1 block text-xs leading-5 text-muted">{note}</span></span>
            </label>)}
        </div>
      </fieldset>
      {mode === 'replay' ? <div className="mt-3">
        <div className="flex flex-wrap gap-3">
          <label className="flex flex-col gap-1 text-xs text-muted">起始交易日<input className={`${control} bg-bg text-ink`} type="date" min={p.replay_earliest ?? undefined} max={p.replay_latest ?? undefined} value={start} onChange={e => setStart(e.target.value)} disabled={busy || !!running} /></label>
          <label className="flex flex-col gap-1 text-xs text-muted">结束交易日<input className={`${control} bg-bg text-ink`} type="date" min={start || p.replay_earliest || undefined} max={p.replay_latest ?? undefined} value={end} onChange={e => setEnd(e.target.value)} disabled={busy || !!running} /></label>
        </div>
        <p className="mt-2 text-xs leading-5 text-muted">最早 {p.replay_earliest ?? '待补全'}，最晚 {p.replay_latest ?? '待补全'}。已留出标签成熟期与 5 个交易日隔离；封存区间 {p.protected_windows.map(w => w.join(' — ')).join('、')} 禁止从此入口读取。</p>
      </div> : <div className="mt-3 text-sm leading-6 text-muted">
        <p>首个信号日 {p.first_forward_session ?? '待补全'}。交易日 15:30 后可手动推进，仅使用已入库行情。漏日中断，禁止补录。</p>
        <label><input type="checkbox" checked={auto} onChange={e=>setAuto(e.target.checked)}/> 登记后每个交易日 16:30 自动推进（需本机服务和调度开启）</label>
      </div>}
      <p className="mt-3 text-xs leading-5 text-muted">{p.readiness_note}</p>
      <button type="button" className={`${control} mt-3 border-brand/50 bg-brand/10 text-brand`} disabled={blocked} onClick={create}>{busy ? '正在提交…' : mode === 'replay' ? '启动后续历史回放' : '登记真实前向观察'}</button>
    </>}
    {!!data?.trials.length && <div className="mt-5 border-t border-line pt-4">
      <label className="flex flex-wrap items-center gap-2 text-sm">验证记录<select className={`${control} max-w-full bg-bg`} value={current?.id ?? ''} onChange={e => setSelected(e.target.value)}>
        {data.trials.map(t => <option key={t.id} value={t.id}>{t.contract.mode === 'replay' ? '历史回放' : '前向观察'} · {t.contract.start} · {statuses[t.state] ?? t.state}</option>)}
      </select></label>
      {current && <>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <p className="text-sm font-medium" role="status">{statuses[current.state] ?? current.state}</p>
          {current.contract.mode === 'prospective' && ['WAITING_DATA', 'OBSERVING'].includes(current.state) && <button type="button" className={control} disabled={busy} onClick={() => void run(() => api.controlHistoryForward(runId, current.id, 'advance'))}>推进今日观察</button>}
          {['RUNNING', 'QUEUED', 'WAITING_DATA', 'OBSERVING'].includes(current.state) && <button type="button" className={`${control} text-bad`} disabled={busy} onClick={() => void run(() => api.controlHistoryForward(runId, current.id, 'cancel'))}>中断验证</button>}
          <a className={`${control} text-brand`} href={`/api/workspace/runs/${encodeURIComponent(runId)}/forward-validation/${current.id}`} download={`${current.id}.json`}>导出记录与结果</a>
        </div>
        <p className="mt-2 text-xs leading-5 text-muted">{current.contract.start} — {current.contract.end} · {current.contract.mode === 'replay' ? '后续窗口诊断，独立样本外未证明' : '实际时间观察，非正式确证'} · 真实前向天数 {current.result?.forward_days ?? 0}{current.contract.request?.auto_advance && ' · 已登记自动推进'}</p>
        {current.result && <>
          <p className="mt-3 text-sm">实现检查：已完成 · 预测证据：描述性观察 · 投资信号是否获得支持：尚未裁决</p>
          <dl className="mt-3 grid gap-3 sm:grid-cols-3 lg:grid-cols-6">{[
            ['RankIC', number(current.result.prediction.rankic)], ['ICIR', number(current.result.prediction.icir)],
            ['有效 / 成熟标签日', `${current.result.prediction.valid_days} / ${current.result.prediction.mature_days}`],
            ['日线模拟净收益', number(current.result.execution?.summary.net_return, true)],
            ['累计换手', number(current.result.execution?.summary.turnover)],
            ['账本最大回撤', number(current.result.execution?.portfolio.net.max_drawdown, true)],
          ].map(([label, value]) => <div key={label} className="rounded border border-line p-3"><dt className="text-xs text-muted">{label}</dt><dd className="mt-1 font-mono text-sm">{value}</dd></div>)}</dl>
          <p className="mt-2 text-xs leading-5 text-muted">{current.result.prediction.icir_definition}；待成熟标签 {current.result.prediction.pending_label_days} 日。完整账本、费用与统计口径见导出记录。</p>
          <details className="mt-2 text-xs leading-5"><summary className="cursor-pointer">滚动观察 · 最近 20 个信号日 · 已成熟 {current.result.prediction.rolling?.length ?? 0} 窗</summary>
            {current.result.prediction.rolling?.slice(-10).reverse().map(w=><p key={w.end}>{w.start} 至 {w.end} · {w.available} 可用 · 有效 {w.n} 日 · RankIC {number(w.rankic)} · ICIR {number(w.icir)}</p>)}
            <p>窗口重叠，不能当作独立重复。固定公式回放与真实前向分开记录。</p>
          </details>
        </>}
        <details className="mt-3 rounded border border-line p-3 text-sm" open={['FAILED', 'INTERRUPTED'].includes(current.state)}>
          <summary className="cursor-pointer">执行与错误日志（{current.events.length}）</summary>
          <ol className="mt-2 space-y-2">{current.events.map((e, i) => <li key={i} className="break-words text-xs leading-5"><span className="font-mono text-muted">{e.at} · {e.stage}</span><p className={e.stage === 'ERROR' ? 'text-bad' : 'text-muted'}>{e.failure_stage && `[${e.failure_stage} / ${e.failure_type}] `}{e.reason}</p></li>)}</ol>
        </details>
      </>}
    </div>}
  </section>
}
