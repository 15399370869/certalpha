import { useEffect, useRef, useState } from 'react'

type Stock = { thscode: string; name: string }
type Snapshot = Stock & {
  quote: Record<string, number | string | null>
  source: string; ready_at: string; received_at: string; age_seconds: number
}
const fields = [
  ['last_price','最新价（元）'], ['price_change','涨跌额（元）'], ['price_change_ratio_pct','涨跌幅（%）'],
  ['open_price','今开（元）'], ['high_price','最高（元）'], ['low_price','最低（元）'],
  ['prev_price','前收（元）'], ['volume','成交量（股）'], ['turnover','成交额（元）'],
]
const clock = (stamp: string) => new Date(stamp).toLocaleString('zh-CN', {timeZone:'Asia/Shanghai',hour12:false})

export function LiveQuote() {
  const [input,setInput] = useState('')
  const [result,setResult] = useState<Snapshot | null>(null)
  const [choices,setChoices] = useState<Stock[]>([])
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const active = useRef<AbortController | null>(null)
  useEffect(() => () => active.current?.abort(), [])
  async function query(value: string) {
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    setBusy(true); setResult(null); setChoices([]); setError('')
    try {
      const res = await fetch('/api/workspace/market-tools/quote', {method:'POST',
        headers:{'Content-Type':'application/json'}, body:JSON.stringify({query:value.trim()}), signal:controller.signal})
      const data = await res.json()
      if (!res.ok) throw Error(data.error || '行情服务暂不可用')
      if (data.choices) setChoices(data.choices)
      else setResult(data)
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : '行情查询失败')
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  return <section className="rounded-lg border border-line bg-panel p-5">
    <h2 className="text-lg font-semibold">个股实时行情</h2>
    <form className="mt-3 flex flex-wrap gap-2" onSubmit={e=>{e.preventDefault();void query(input)}}>
      <input aria-label="股票简称或代码" placeholder="股票简称或代码，如 贵州茅台、600519" className="min-w-64 rounded-md border border-line bg-transparent px-3 py-2 text-sm"
        value={input} maxLength={40} onChange={e=>setInput(e.target.value)} />
      <button className="rounded-md border border-line px-4 py-2 text-sm hover:border-brand disabled:opacity-50" disabled={busy || !input.trim()}>{busy?'正在查询…':'查询最新行情'}</button>
    </form>
    {error && <p role="alert" className="mt-3 text-sm text-warn">{error}</p>}
    {choices.length>0 && <div className="mt-3 text-sm">请选择股票 {choices.map(s=><button key={s.thscode} className="m-1 rounded border border-line px-2 py-1" onClick={()=>{setInput(s.thscode);void query(s.thscode)}}>{s.name} · {s.thscode}</button>)}</div>}
    {result && <div className="mt-4" aria-live="polite"><h3 className="font-semibold">{result.name} · {result.thscode}</h3>
      <dl className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-3">{fields.map(([key,label])=><div key={key}><dt className="text-xs text-muted">{label}</dt><dd className="font-mono">{result.quote[key]==null?'—':Number(result.quote[key]).toLocaleString('zh-CN',{maximumFractionDigits:2})}</dd></div>)}</dl>
      <p className="mt-4 text-xs text-muted">{result.source} · 整批就绪 {clock(result.ready_at)} · 获取时间 {clock(result.received_at)}（北京时间）</p>
      <p className="mt-1 text-xs text-warn">行情所属交易日未核实。获取和就绪时间均不能证明成交日期。</p>
      {result.age_seconds>900 && <p className="mt-1 text-xs text-warn">查询时快照已超过 15 分钟，显示供应商最近一次报价。</p>}
    </div>}
  </section>
}
