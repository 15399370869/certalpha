import { afterCommit } from '../lib/afterCommit'
import { useEffect, useState } from 'react'
import type { ChatMessage } from '../lib/api'

export function ChatChart({sid,message,initialOpen}:{sid:string;message:ChatMessage;initialOpen:boolean}) {
  const [open,setOpen]=useState(initialOpen)
  const [attempt,setAttempt]=useState(0)
  const [status,setStatus]=useState<'loading'|'ready'|'error'>('loading')
  const base=new URL(window.location.origin)
  base.port='8610'
  const origin=base.origin
  useEffect(()=>afterCommit(() => {
    if(!open)return
    const abort=new AbortController()
    let active=true
    setStatus('loading')
    const timer=window.setTimeout(()=>abort.abort(),5500)
    fetch(origin+'/_stcore/health',{mode:'no-cors',cache:'no-store',signal:abort.signal})
      .then(()=>{if(active)setStatus('ready')}).catch(()=>{if(active)setStatus('error')})
    return ()=>{active=false;clearTimeout(timer);abort.abort()}
  }),[open,origin,attempt])
  const charts=message.charts
  if(!charts?.length || !message.id)return null
  if(charts[0].kind==='missing')return <p role="note" className="mt-2 text-sm text-muted">绘图材料不足。{charts[0].source}</p>
  const params=new URLSearchParams({chat:sid,message:message.id,embed:'true',embed_options:document.documentElement.dataset.theme==='dark'?'dark_theme':'light_theme'})
  const url=origin+'/?'+params
  return <section className="my-3 rounded border border-line p-3" aria-label="本轮对话图表">
    <div className="flex items-center justify-between gap-2">
      <button className="text-left text-sm font-semibold text-brand" aria-expanded={open} onClick={()=>setOpen(o=>!o)}>
        {open?'收起图表':'查看图表'} · {charts[0].title}{charts.length>1?' 等 '+charts.length+' 张':''}
      </button>
      <a className="text-xs text-muted underline" href={url} target="_blank" rel="noreferrer">独立打开</a>
    </div>
    {open && <><p className="my-1 text-xs text-muted">{charts[0].source}</p>
      {status==='ready'? <iframe src={url} title={'Streamlit · '+charts[0].title} className="w-full border-0" style={{height:charts[0].kind==='nav'?720:540}}/> :
        status==='error'? <p role="alert">本机图表服务暂时无法连接。<button onClick={()=>setAttempt(n=>n+1)}>重新连接</button></p> : <p role="status">正在连接本机图表服务…</p>}
    </>}
  </section>
}
