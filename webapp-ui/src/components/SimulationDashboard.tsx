import { useEffect, useState } from 'react'
import { ExternalLink, RefreshCw } from 'lucide-react'

export function SimulationDashboard() {
  const [appearance, setAppearance] = useState(document.documentElement.dataset.theme || 'dark')
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const [attempt, setAttempt] = useState(0)
  const base = `${window.location.protocol}//${window.location.hostname}:8610`

  useEffect(() => {
    const observer = new MutationObserver(() => setAppearance(document.documentElement.dataset.theme || 'dark'))
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => controller.abort(), 6000)
    void fetch(`${base}/_stcore/health`, { mode: 'no-cors', signal: controller.signal, cache: 'no-store' })
      .then(() => setStatus('ready'))
      .catch(() => { if (!controller.signal.aborted) setStatus('error') })
    const deadline = window.setTimeout(() => setStatus(current => current === 'loading' ? 'error' : current), 6500)
    return () => { controller.abort(); window.clearTimeout(timer); window.clearTimeout(deadline) }
  }, [base, attempt])

  const query = new URLSearchParams({ embed: 'true', embed_options: `${appearance}_theme`, appearance })
  return <section aria-label="模拟交易与历史回放图表" className="min-w-0">
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-sm">
      <p className="text-muted">全市场回放、单因子账户与逐笔成交</p>
      <a href={`${base}/?${query}`} target="_blank" rel="noreferrer"
        className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-brand underline-offset-4 hover:underline">
        独立打开图表 <ExternalLink size={14} aria-hidden="true" />
      </a>
    </div>
    {status === 'loading' && <div role="status" className="space-y-5 rounded-xl border border-line bg-panel p-7">
      <p className="text-sm text-muted">正在连接回放图表…</p>
      <div className="h-7 w-64 max-w-full animate-pulse rounded bg-panel2" />
      <div className="grid grid-cols-4 gap-6">{[0, 1, 2, 3].map(value => <div key={value} className="h-16 animate-pulse rounded bg-panel2" />)}</div>
      <div className="h-72 animate-pulse rounded bg-panel2" />
    </div>}
    {status === 'error' && <div role="alert" className="rounded-xl border border-line bg-panel p-7">
      <h2 className="font-semibold">图表服务暂时无法连接</h2>
      <p className="mt-2 text-sm text-muted">请检查本机 Streamlit 图表服务是否已启动，再重新连接。</p>
      <button onClick={() => { setStatus('loading'); setAttempt(value => value + 1) }} className="mt-4 inline-flex items-center gap-2 rounded border border-line px-4 py-2 text-sm text-ink">
        <RefreshCw size={15} aria-hidden="true" />重新连接
      </button>
    </div>}
    {status === 'ready' && <iframe key={appearance} src={`${base}/?${query}`} title="Streamlit 模拟交易与历史回放"
      className="block w-full rounded-xl border border-line bg-panel"
      style={{ height: 'max(780px, calc(100vh - 220px))' }} />}
  </section>
}
