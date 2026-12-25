import { afterCommit } from '../lib/afterCommit'
import { useEffect, useState } from 'react'
import type { ReportSnapshot, RunRecord } from '../lib/api'
import { FailureTraceCard } from './FailureTraceCard'
import { api } from '../lib/api'

const labels:Record<string,string> = {
  created:'已创建',queued:'排队中',running:'执行中',succeeded:'执行完成',
  static_check_failed:'静态检查失败',data_error:'数据错误',infra_error:'执行环境错误',
  timed_out:'超时',cancelled:'已取消',interrupted:'服务中断',
}
export function RunDiagnostics({runId,report}:{runId:string;report?:ReportSnapshot|null}) {
  const archived = report?.runId === runId && report.status !== 'running' && report.status !== 'queued' ? report : null
  const [live,setRun]=useState<RunRecord|null>(null)
  const run = archived ?? live
  const [error,setError]=useState('')
  const [copied,setCopied]=useState(false)
  const [retry,setRetry]=useState(0)
  useEffect(()=>afterCommit(() => {
    if (archived) return
    let active=true
    let timer:ReturnType<typeof setTimeout>
    const load=async()=>{
      try {
        const next=await api.run(runId)
        if(!active)return
        if(next.runId!==runId)throw Error('任务编号与请求不一致')
        setRun(next);setError('')
        if(next.status==='queued'||next.status==='running')timer=setTimeout(load,1500)
      } catch {
        if(active){setError('运行记录读取失败，可重试。');timer=setTimeout(load,5000)}
      }
    }
    setRun(null);setCopied(false);void load()
    return()=>{active=false;clearTimeout(timer)}
  }),[runId,retry,archived])
  const copy=async()=>{
    try {
      await navigator.clipboard.writeText(JSON.stringify({
        run_id:runId,status:run?.status,execution_state:run?.execution_state,
        error_class:run?.error_class,exit_code:run?.exitCode, failure_trace:run?.failure_trace,
        transitions:run?.state_history?.map(({seq,to,at,event,error_class})=>({seq,to,at,event,error_class})),
        fingerprints:archived ? archived.fingerprints : live?.result?.fingerprints,
      },null,2))
      setCopied(true)
    } catch {setError('复制失败，请检查剪贴板权限。')}
  }
  return <section className="space-y-3 rounded-lg border border-line bg-panel p-4" aria-label="运行诊断">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-sm font-semibold">运行诊断{archived && <span className="ml-2 text-xs font-normal text-muted">任务报告</span>}</h2>
      <button type="button" className="rounded border border-line px-3 py-1.5 text-xs hover:text-brand disabled:opacity-50" disabled={!run} onClick={()=>void copy()}>{copied?'已复制':'复制状态摘要'}</button>
    </div>
    {error&&<p role="alert" className="text-sm text-warn">{error} <button type="button" className="underline" onClick={()=>setRetry(n=>n+1)}>重新读取</button></p>}
    {!run&&!error&&<p role="status" className="text-sm text-muted">正在读取运行记录…</p>}
    {run&&<>
      <p className="break-all text-xs text-muted">{runId} · {labels[run.execution_state||'']||run.status}{run.error_class?' · '+run.error_class:''}</p>
      {run.failure_trace && <FailureTraceCard trace={run.failure_trace} />}
      {run.state_history?.length?<ol className="space-y-2">{run.state_history.map(event=><li key={event.seq} className="border-l-2 border-line pl-3 text-sm">
        <details><summary className="cursor-pointer">{labels[event.to]||event.to} <span className="text-xs text-muted">{event.at}</span></summary>
          <p className="mt-1 whitespace-pre-wrap break-words text-xs text-muted">{event.detail||event.event}{event.error_class?' · '+event.error_class:''}</p>
        </details>
      </li>)}</ol>:<p className="text-sm text-muted">此任务未记录状态变更时间线，可查看已有任务报告和原始日志。</p>}
    </>}
  </section>
}

