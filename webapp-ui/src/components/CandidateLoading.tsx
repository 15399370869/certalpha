import { useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'

/** Only report observable request state; the candidate endpoint has no per-paper progress. */
export function CandidateLoading({ regenerating = false }: { regenerating?: boolean }) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const start = Date.now()
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000)
    return () => window.clearInterval(timer)
  }, [])
  return <div className="candidate-loading" aria-busy="true" aria-label="候选区正在加载">
    <p className="flex items-center gap-2 text-sm" role="status"><Loader2 size={16} className="animate-spin" aria-hidden />{regenerating ? '正在重新生成候选并请求证据…' : '正在读取候选与证据记录…'}</p>
    <progress className="mt-3 h-1 w-full" aria-label="等待候选接口响应" />
    <p className="mt-2 text-xs text-muted" aria-live="off">已等待 {elapsed} 秒 · 请求已发出，等待服务端返回。</p>
    <p className="mt-1 text-xs text-muted">接口尚未返回逐篇检索进度，完成数量暂不可用。</p>
    {elapsed >= 15 && <p role="status" className="mt-2 text-xs text-warn">等待时间较长；总等待达到 60 秒时将显示重新读取入口。</p>}
    <div className="candidate-skeleton" aria-hidden="true">{[0, 1].map(key => <div key={key}><span /><span /><span /><span /></div>)}</div>
  </div>
}
