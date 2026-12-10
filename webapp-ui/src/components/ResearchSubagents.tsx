import { useEffect, useRef, useState } from 'react'
import { DailyStock } from './DailyStock'
import { api, type ObservationRef } from '../lib/api'
import { buildStrategyTask, emptyStrategyDraft } from '../lib/strategyTask'
import { AIGenPanel } from './AIGenPanel'
import { StrategyScope, StrategyEvidence } from './StrategyScope'

export type ChildRole = 'factor-iteration' | 'stock-inquiry'
type Inquiry = Awaited<ReturnType<typeof api.inquireStock>>

function StockInquiry({ parentRef, onReturn }: { parentRef: string; onReturn?: (s: string, ref?:ObservationRef) => void }) {
  const [draft, setDraft] = useState(emptyStrategyDraft)
  const [question, setQuestion] = useState('')
  const [response, setResponse] = useState<Inquiry | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const ask = async () => {
    setBusy(true)
    setError('')
    setResponse(null)
    try {
      const tokens=draft.stocks.trim().split(/[,，\s]+/).filter(Boolean)
      if (!tokens.length || tokens.length > 4) throw new Error('请选择 1–4 个标的')
      const stocks=await Promise.all(tokens.map(async t=>/^\d{6}$/.test(t) ? t : (await api.resolveStock(parentRef,t)).code))
      setResponse(await api.inquireStock(parentRef, buildStrategyTask({...draft, stocks:stocks.join(',')}), question))
    }
    catch (e) { setError((e as Error).message) }
    finally { setBusy(false) }
  }
  return <div className="space-y-4">
    <p className="text-sm text-muted">选择股票和策略，查看指定交易日满足了哪些条件，以及还缺什么证据。</p>
    <StrategyScope standalone enabled setEnabled={() => {}} locked={busy} draft={draft}
      setDraft={next => {setDraft(next); setResponse(null); setError('')}} />
    <label className="block text-sm">想问什么？<span className="ml-2 text-xs text-muted">可选，点名策略时按问题查询</span>
      <input value={question} maxLength={500} disabled={busy} onChange={e => { setQuestion(e.target.value); setResponse(null); setError('') }}
        placeholder="例如，这只股票是否高于 20 日均线？" className="mt-1 block w-full rounded border border-line bg-bg p-2" />
    </label>
    <button type="button" disabled={busy} onClick={ask} className="rounded bg-brand px-4 py-2 text-sm text-white disabled:opacity-50">{busy ? '正在查询…' : '查询策略条件'}</button>
    {error && <p role="alert" className="text-sm text-bad">{error}</p>}
    {response && <div aria-live="polite">
      <p className="text-sm font-medium">{response.result.parameters.stocks.join(' / ')} · {response.result.status === 'data_insufficient' ? '数据不足' : '查询结果'}</p>
      <StrategyEvidence result={response.result} />
      {onReturn && response.observationRef && <button type="button" className="rounded border border-line px-3 py-2 text-sm" onClick={() => onReturn(
        `问股观察（分析时点 ${response.result.parameters.as_of}）\n${response.answer}`, response.observationRef)}>附上这次观察</button>}
    </div>}
  </div>
}

export function ResearchSubagents({ active, parentRef, close, settings, onReturn, observations }: {
  active: ChildRole | null; observations?:ObservationRef[]; parentRef: string; close: () => void; settings: () => void; onReturn?: (s: string, ref?:ObservationRef) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [stockTab,setStockTab] = useState<'daily'|'strategy'>('daily')
  const [seen, setSeen] = useState<Partial<Record<ChildRole, boolean>>>({})
  useEffect(() => {
    const el = dialog.current
    if (active) {
      setSeen(prev => prev[active] ? prev : {...prev, [active]: true})
      if (el && !el.open) el.showModal()
    } else if (el?.open) el.close()
  }, [active])
  return <dialog ref={dialog} aria-labelledby="child-agent-title" onCancel={e => {e.preventDefault(); close()}}
    className="m-auto w-[min(46rem,94vw)] max-h-[85dvh] overflow-y-auto rounded-xl border border-line bg-panel p-0 text-ink shadow-xl backdrop:bg-black/40">
    <div className="sticky top-0 z-10 flex items-center justify-between gap-3 border-b border-line bg-panel px-5 py-3">
      <h2 id="child-agent-title" className="font-semibold">{active === 'stock-inquiry' ? '问股票' : '因子迭代'}<span className="ml-2 text-xs font-normal text-muted">子智能体</span></h2>
      <button type="button" onClick={close} className="rounded px-2 py-1 text-sm text-brand">返回挖因子</button>
    </div>
    <div className="p-4 sm:p-5">
      {!onReturn && <p className="mb-3 text-xs text-muted">当前主线设有历史时点限制，支线结果仅在此查看。</p>}
      <div hidden={active !== 'factor-iteration'}>{(seen['factor-iteration'] || active === 'factor-iteration') &&
        <AIGenPanel observations={observations} parentRef={parentRef} onGoChat={settings} onReturn={onReturn} />}</div>
      <div hidden={active !== 'stock-inquiry'}>{(seen['stock-inquiry'] || active === 'stock-inquiry') &&
        <><div className="mb-4 flex gap-2" aria-label="问股模式">{([['daily','个股诊断'],['strategy','历史策略查询']] as const).map(([id,label])=><button type="button" key={id} aria-pressed={stockTab===id} className={'rounded-full border px-3 py-1 text-sm '+(stockTab===id?'border-brand text-brand':'border-line text-muted')} onClick={()=>setStockTab(id)}>{label}</button>)}</div>
        <div hidden={stockTab!=='daily'}><DailyStock parentRef={parentRef} onReturn={onReturn}/></div>
        <div hidden={stockTab!=='strategy'}><StockInquiry parentRef={parentRef} onReturn={onReturn}/></div></>}</div>
    </div>
  </dialog>
}
