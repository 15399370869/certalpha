import { afterCommit } from '../lib/afterCommit'
import { useEffect, useState } from 'react'
type Usage={responses:number;models:{model:string;responses:number;tokens:number;unknown:number}[]}
export function UsagePage(){
  const [data,setData]=useState<Usage|null>(null)
  const [error,setError]=useState('')
  const [retry,setRetry]=useState(0)
  useEffect(()=>afterCommit(() => {
    let alive=true
    setError('')
    fetch('/api/workspace/usage').then(async response=>{
      if(!response.ok)throw new Error()
      const result=await response.json()
      if(alive)setData(result)
    }).catch(()=>{if(alive)setError('用量记录读取失败，请重试。')})
    return()=>{alive=false}
  }),[retry])
  return <section className="mx-auto max-w-5xl space-y-4">
    <header className="flex flex-wrap items-center justify-between gap-3"><h1 className="text-xl font-semibold">模型用量</h1>
      <button type="button" className="rounded border border-line px-3 py-2 text-sm hover:text-brand" onClick={()=>setRetry(value=>value+1)}>刷新记录</button>
    </header>
    <p className="max-w-3xl text-sm text-muted">从本次升级起记录 OpenAI 兼容接口实际返回的用量。每个响应单独计数，重试可能产生多个响应。上游未提供用量时单独统计为未知，历史调用无法补记。</p>
    {error&&<p role="alert" className="text-sm text-warn">{error}</p>}
    {!data&&!error&&<p role="status" className="text-sm text-muted">正在读取用量…</p>}
    {data&&(!data.responses?<p className="rounded border border-line p-4 text-sm text-muted">暂无响应记录。后续模型调用完成后，可刷新查看。</p>:
      <div className="overflow-x-auto rounded border border-line"><table className="w-full min-w-[480px] text-left text-sm tabular-nums">
        <thead className="bg-panel2 text-muted"><tr>{['模型','响应次数','已报告 token','用量未知响应'].map(label=><th scope="col" className="p-3" key={label}>{label}</th>)}</tr></thead>
        <tbody>{data.models.map(row=><tr className="border-t border-line" key={row.model}><th scope="row" className="break-all p-3 font-medium">{row.model}</th><td className="p-3">{row.responses}</td><td className="p-3">{row.tokens.toLocaleString()}</td><td className="p-3">{row.unknown}</td></tr>)}</tbody>
      </table></div>)}
  </section>
}
