import {useEffect, useState} from 'react'
import './research-desk.css'

type Formula={number:number,page:number,engine?:string,expression?:string,fields?:string[],reason?:string,source_hash:string}
type Archive={stored:number,distinct:number,as_of:string,stored_by_source:Record<string,number>,journals:number,skipped:Record<string,number>}
type Book={archive?:Archive,title:string,version:string,sha256:string,url:string,rows:Formula[]}
type Link={id?:string,name:string,url:string}
type Card={formulas:Formula[],sources:Link[],literature:Link[],counts:Record<string,number>,recent:{id:string,state:string}[]}
type Desk={url:string,cards:Record<string,Card>,as_of:string}
type Flag='same'|'inverse'|'mixed'|'ordinary'
type Check={start:string,end:string,comparable:number,tested:number,skipped?:number,threshold:number,
  observations?:number,eligible?:number,signal_days?:number,field_coverage?:Record<string,number>,archive_hash?:string,
  nearest:{id:string,study?:string,source?:string,expression?:string,condition?:string,curve?:string,days:number,mean:number,absolute:number,flag:Flag}[],panel_hash?:string,number?:number}
export type Evidence={development_notes?:string[],references?:{as_of:string,ids:number[],sent:boolean},neighbors?:Check}
const names:Record<string,string>={volume:'相对成交量',reversal:'短期反转',low_vol:'低波动',trend:'趋势'}
const states:Record<string,string>={failed:'运行失败',rejected:'预筛拒绝',interrupted:'中断',duplicate:'重复',not_evaluated:'未评价'}
const flags={same:'高度同向',inverse:'高度反向',mixed:'方向不稳',ordinary:'未触及提示线'}
async function read<T>(body:object,signal?:AbortSignal):Promise<T>{
  const r=await fetch('/api/workspace/free-research',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body),signal})
  if(!r.ok)throw Error('未取得资料')
  return r.json()
}
function StudySource({match}:{match:Check['nearest'][number]}){
  const [state,setState]=useState<'idle'|'pending'|'verified'|'blocked'|'error'>('idle')
  const study=match.study!
  async function verify(){
    setState('pending')
    try{
      const response=await fetch('/api/workspace/autoresearch/'+encodeURIComponent(study),{cache:'no-store'})
      if(response.status===400){setState('blocked');return}
      if(!response.ok)throw Error()
      const d=await response.json()
      const found=d.verified===true&&d.id===study&&Array.isArray(d.rows)&&d.rows.some(
        (row:{id:string,code?:{expression:string,condition:string,curve:string}})=>
          study+'/'+row.id===match.id&&row.code?.expression===match.expression&&
          row.code?.condition===match.condition&&row.code?.curve===match.curve)
      setState(found?'verified':'blocked')
    }catch{setState('error')}
  }
  return <>
    <code>{match.id}</code>
    {state==='verified'?<a target="_blank" rel="noreferrer" href={'?page=autoresearch&runId='+encodeURIComponent(study)}>查看已核验的研究</a>:
      <button type="button" disabled={state==='pending'} onClick={()=>void verify()}>
        {state==='pending'?'核对中…':state==='idle'?'核验研究详情':'重新核验'}
      </button>}
    {state==='blocked'&&<small role="status">当前版本未能核验完整研究或候选，以下仅供核对快照公式，不能据此引用原研究结论。</small>}
    {state==='error'&&<small role="status">暂时无法读取研究详情，可稍后重试。</small>}
  </>
}
function Checks({data}:{data:Check}){
  return <div className="rd-check">
    <small>{data.start} 至 {data.end} · 可比 {data.comparable} / {data.tested} 组
      {!!data.skipped&&' · 另跳过 '+data.skipped+' 条不兼容表达式'}</small>
    {data.number&&<p>可用信号 {data.observations} / {data.eligible} 个股票日 · 有效截面 {data.signal_days} 日
      {Object.entries(data.field_coverage??{}).filter(([k])=>['industry','vwap'].includes(k)).map(([k,n])=>
        <span key={k}> · {k==='industry'?'行业':'VWAP'} 覆盖 {n} 个股票日</span>)}</p>}
    {!data.nearest.length&&<p role="status">{(data.signal_days??20)<20?'公式样本不足，未达到 20 个有效截面。':'共同样本不足，无法判断重复程度。'}</p>}
    {data.nearest.map(r=><div className="rd-line" key={r.id}>
      <strong>{flags[r.flag]}</strong>
      {r.study?<StudySource match={r}/>:data.number?<a href={'?page=task&runId='+encodeURIComponent(r.id)} target="_blank" rel="noreferrer">{r.id}</a>:<code>{r.id}</code>}
      <span>秩相关均值 {r.mean.toFixed(3)} · 绝对值均值 {r.absolute.toFixed(3)} · {r.days} 日</span>
      {r.expression&&<details><summary>{r.study?'自主研究':r.source==='legacy'?'历史预筛 · 原数据源未注明':'历史预筛'} · 查看公式</summary>
        <code>{r.expression}</code> · 条件 {r.condition} · 变换 {r.curve}</details>}
    </div>)}
    <small>每日在共同有效股票上重新排名。至少 30 只股票、20 个有效日。提示线 {data.threshold.toFixed(2)}，只显示最相似的三组，不改变准入。</small>
    {data.panel_hash&&<details><summary>数据指纹</summary><p>行情 <code>{data.panel_hash}</code></p><p>信号库 <code>{data.archive_hash}</code></p></details>}
  </div>
}
export function RoundEvidence({row}:{row:Evidence}){
  const notes=row.development_notes?.length?<details className="rd">
    <summary>开发期复核提示 · {row.development_notes.length} 项</summary>
    {row.development_notes.map(n=><p key={n}>{n}</p>)}
    <small>仅供核查，保留原判定及拒绝原因。</small>
  </details>:null
  if(!row.references)return notes
  const ref=row.references
  return <>{notes}<details className="rd" key={ref.as_of}>
    <summary>文献依据与信号查重 · {row.neighbors?.nearest[0]?flags[row.neighbors.nearest[0].flag]:'证据不足'}</summary>
    <p>资料截至 {ref.as_of.slice(0,10)} · {ref.sent?'已附入模型请求':'未附入模型请求'} · 仅作选题参考</p>
    <a href="?page=rag" target="_blank" rel="noreferrer">101 Formulaic Alphas v3 · {ref.ids.map(n=>'#'+n).join('、')||'无可用公式'}</a>
    <p>以本轮实际候选信号对比同分支基线、父式及近期提案。</p>
    {row.neighbors&&<Checks data={row.neighbors}/>}
  </details></>
}
export function ResearchDesk({families,benchmark}:{families:string[],benchmark:boolean}){
  const [data,setData]=useState<Desk>()
  const [err,setErr]=useState(false)
  const key=families.join(',')
  useEffect(()=>{
    if(!key)return
    const controller=new AbortController()
    read<Desk>({action:'prepare',families:key.split(',')},controller.signal)
      .then(r=>{if(!controller.signal.aborted){setData(r);setErr(false)}})
      .catch(()=>{if(!controller.signal.aborted)setErr(true)})
    return ()=>controller.abort()
  },[key])
  if(!key)return null
  const ready=data&&Object.keys(data.cards).join(',')===key
  return <details className="rd">
    <summary>研究前检索 · {err?'本地资料暂不可用':ready?families.map(k=>names[k]).join('、'):'正在匹配本地资料'}</summary>
    <p>当前资料仅供选题。{benchmark?'对照实验沿用原协议，不加入文献或查重信息。':'历史搜索按开发期起点筛选有版本日期的公式。近期论文和失败记录仅在此展示。'}</p>
    {ready&&!err&&Object.entries(data.cards).map(([family,c])=><section key={family}>
      <div className="rd-line"><b>{names[family]}</b>{c.sources.map(x=><a href={x.url} key={x.id} target="_blank" rel="noreferrer">{x.id}</a>)}</div>
      <div className="rd-line">论文公式 {c.formulas.map(f=><a key={f.number} href={data.url+'#page='+f.page} target="_blank" rel="noreferrer">#{f.number} · 第 {f.page} 页</a>)}</div>
      {c.literature.map(x=><a className="rd-link" key={x.url} href={x.url} target="_blank" rel="noreferrer">{x.name}</a>)}
      <div className="rd-line">{Object.entries(c.counts).map(([k,n])=><span key={k}>{states[k]||k} {n}</span>)}
        {c.recent.map((r,i)=><a key={r.id} href={'?page=task&runId='+r.id} target="_blank" rel="noreferrer">记录 {i+1} · {states[r.state]||r.state}</a>)}
      </div>
    </section>)}
  </details>
}
export function PaperLibrary(){
  const [book,setBook]=useState<Book>()
  const [mapped,setMapped]=useState(true)
  const [busy,setBusy]=useState<number>()
  const [error,setError]=useState('')
  const [check,setCheck]=useState<Check>()
  const [filter,setFilter]=useState('')
  async function load(n?:number){
    if(busy!==undefined)return
    setBusy(n??0);setError('');setCheck(undefined)
    try{
      if(n)setCheck(await read<Check>({action:'paper-signal',number:n}))
      else setBook(await read<Book>({action:'formulas'}))
    }catch{setError('未完成核验，请检查本地数据或稍后重试。')}
    finally{setBusy(undefined)}
  }
  const entries=book?.rows.filter(x=>!!x.expression===mapped)??[]
  return <details className="rd" onToggle={e=>{if(e.currentTarget.open&&!book)void load()}}>
    <summary>论文公式与信号查重 · 101 Formulaic Alphas</summary>
    {busy===0&&<p>正在核对公式索引…</p>}
    {error&&<p role="alert">{error}</p>}
    {book&&<>
      <p>来自 <a href={book.url} target="_blank" rel="noreferrer">arXiv {book.version}</a>。查重使用 2019–2020 年开发样本，固定证券代码除以 17 余 0 的分组。只比较信号，不提交试验。</p>
      {book.archive?<details>
        <summary>历史信号库 · {book.archive.stored} 组 · 更新于 {new Date(book.archive.as_of).toLocaleString('zh-CN',{hour12:false})}</summary>
        <p>自主研究 {book.archive.stored_by_source.study??0} 组（{book.archive.journals} 份日志），预筛 {book.archive.stored_by_source.prescreen??0} 组，另有 {book.archive.stored_by_source.legacy??0} 组旧预筛未注明原数据源。全部按同一面板重算。</p>
        <p>去重后 {book.archive.distinct} 组，其中 {book.archive.distinct-book.archive.stored} 组未能重算或覆盖不足。另跳过 {book.archive.skipped.journal??0} 份未通过校验的日志、{book.archive.skipped.invalid??0} 条不支持的表达式或变换。仅包含生成快照时的记录。日志链校验只用于提取公式，查看完整研究前会另行核验原协议及候选。</p>
      </details>:<p>历史信号库暂不可用，可继续查阅公式。</p>}
      <small>扩展公式仅供预览。VWAP 按收盘价复权比例换算，行业按 P0203 实施日匹配，未核实当时的公告可得时间。排名与单位约定仍需复核。</small>
      <div className="rd-line">
        <button type="button" aria-pressed={mapped} onClick={()=>setMapped(true)}>已映射 {book.rows.filter(x=>x.expression).length}</button>
        <button type="button" aria-pressed={!mapped} onClick={()=>setMapped(false)}>待核对 {book.rows.filter(x=>!x.expression).length}</button>
        <input aria-label="按公式编号查找" placeholder="公式编号" value={filter} onChange={e=>setFilter(e.target.value.replace(/\D/g,'').slice(0,3))}/>
      </div>
      <div className="rd-scroll">{entries.filter(x=>!filter||String(x.number)===filter).map(f=><section key={f.number}>
        <div className="rd-line"><a href={book.url+'#page='+f.page} target="_blank" rel="noreferrer">#{f.number} · 第 {f.page} 页</a>
          <span>{f.expression&&(f.engine?'扩展预览 · ':'标准表达式 · ')}{f.fields?.join(' · ')||f.reason}</span>
          {f.expression&&<button type="button" disabled={!book.archive||busy!==undefined} onClick={()=>void load(f.number)}>{busy===f.number?'正在计算…':'检查信号相似度'}</button>}
        </div>
        {f.expression&&<code>{f.expression}</code>}
        {check?.number===f.number&&<Checks data={check}/>}
      </section>)}
      {filter&&!entries.some(x=>String(x.number)===filter)&&<p>当前分类没有该编号。</p>}</div>
      <details><summary>论文指纹</summary><code>{book.sha256}</code></details>
    </>}
  </details>
}
