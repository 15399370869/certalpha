import {useState} from 'react'
import {BookOpen, ChevronRight, ExternalLink} from 'lucide-react'
import {PaperLibrary} from './ResearchDesk'
import './free-research.css'

type Row = {
  id?:string; name:string; source?:string; group?:string; detail?:string; url:string
  diagnosis?:{kind:string,action:string}
  reason?:string; definition?:string; doi?:string; date?:string; sign?:string; code?:boolean; mapping?:string
  origins?:{source:string;url:string}[]; version?:string; oa?:string; doi_verified?:boolean
  alerts?:string[]; references?:string[]; works?:string[]; cited_by?:number
  document?:{pages:number;sha256:string;url:string}
  pair?:{start:string;end:string;months:number;china:number;usa:number}
}
type Hub={rows:Row[];counts:Record<string,number>;links:Record<string,string>}
type Reply={rows:Row[];states?:Record<string,string>;total?:number}
const names:Record<string,string>={PKU:'北大异象',OSAP:'开源资产定价',JKP:'全球因子',论文:'论文与引用',披露:'公告与调研',历史:'失败与重复'}
const boundary:Record<string,string>={
  PKU:'Li 等（2023）中国 A 股异象。官方共 469 项，当前为公开目录索引，价值与成长组 68 项及组合收益文件待补。',
  OSAP:'信号、安慰剂与复现质量按来源区分。查看原始定义和代码后再映射到 A 股。',
  JKP:'同一特征在中美共同月份的组合收益均值，采用 JKP 月度封顶市值权重。仅作跨市场参照。',
  论文:'题名核对、原文核验与研究复现分开记录。引用关系不表明赞同。点击 DOI 核对可查引用。',
  披露:'仅展示采集样本。日期来自平台，零点按日期精度处理。历史信号仍需独立的可得时间证据。',
  历史:'按任务去重，按原始记录归类。先排查数据和运行问题，再对照当时的预筛门槛。'
}
const aliases:Record<string,string>={动量:'momentum',反转:'reversal',价值:'value',市值:'market equity',盈利:'profitability',流动性:'liquidity',波动:'volatility',投资:'investment'}
const api='/api/workspace/free-research'
async function query<T>(body?:object):Promise<T>{
  const r=await fetch(api,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'})
  const data=await r.json()
  if(!r.ok)throw Error(data.error||'暂时无法读取')
  return data
}
function Link({url,label}:{url:string;label:string}){
  if(!/^https:\/\//.test(url)&&!url.startsWith('?page=task&runId='))return null
  return <a href={url} target="_blank" rel="noopener noreferrer">{label} <ExternalLink size={12}/></a>
}
function Citation({r}:{r:Row}){
  return <div className="fr-source">
    <b>{r.name}</b>
    <p>{r.doi_verified?'OpenAlex 已核对 DOI':'OpenAlex 暂未核验'} · {r.date||'日期待补'} · {r.alerts?.join('、')||'未取得撤稿或更正提示，仍需查验原文'}</p>
    <Link url={r.url} label="OpenAlex 记录"/> {r.oa&&<Link url={r.oa} label="开放版本线索"/>}
    <details><summary>参考文献 · {r.works?.length||0} 个 OpenAlex 编号</summary>
      <div className="fr-refs">
        {r.works?.map((u,i)=><Link key={i} url={u} label={u.split('/').pop()||u}/>)}</div>
    </details>
  </div>
}
export function FreeResearch(){
  const [open,setOpen]=useState(false)
  const [data,setData]=useState<Hub>()
  const [tab,setTab]=useState('PKU')
  const [q,setQ]=useState('')
  const [group,setGroup]=useState('')
  const [limit,setLimit]=useState(8)
  const [net,setNet]=useState<Reply>()
  const [citation,setCitation]=useState<Row>()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [start,setStart]=useState('')
  const [end,setEnd]=useState('')
  const [kind,setKind]=useState('relation')
  async function run(body?:Record<string,string>){
    if(busy)return
    setBusy(true);setError('');setCitation(undefined)
    try{
      if(!body){setData(await query<Hub>());setNet(undefined)}
      else if(body.action==='doi')setCitation(await query<Row>(body))
      else {setNet(await query<Reply>(body));setLimit(8);setGroup('')}
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  const local=data?.rows.filter(r=>r.source===tab)??[]
  const category=(r:Row)=>r.diagnosis?.kind||r.group
  const groups=[...new Set(local.map(category).filter(Boolean))]
  const words=q.trim().toLowerCase()
  const hits=net?.rows??local.filter(r=>{
    const text=[r.name,r.id,r.group,r.diagnosis?.kind,r.diagnosis?.action,r.detail,r.definition,r.reason,r.doi,r.mapping].join(' ').toLowerCase()
    return (!group||category(r)===group)&&(text.includes(words)||!!aliases[words]&&text.includes(aliases[words]))
  })
  return <section className="fr-box">
    <button className="fr-head" aria-expanded={open} onClick={()=>{if(!open&&!data)void run();setOpen(!open)}}>
      <BookOpen size={18}/><strong>因子知识中心</strong><span>公开因子 · 原始文献 · 历史复核</span><ChevronRight size={16}/>
    </button>
    {open&&<div className="fr-body">
      <div className="fr-tabs">{Object.entries(names).map(([id,label])=><button key={id} aria-pressed={tab===id} disabled={busy}
        onClick={()=>{setTab(id);setNet(undefined);setCitation(undefined);setGroup('');setQ('');setLimit(8);setError('')}}>{label} <b>{data?.counts[id]??'–'}</b></button>)}</div>
      <p>{boundary[tab]}</p>
      {tab==='论文'&&<PaperLibrary/>}
      <div className="fr-tools">
        <input aria-label="检索研究资料" value={q} maxLength={120} disabled={busy} onChange={e=>{setNet(undefined);setQ(e.target.value);setLimit(8)}} placeholder={tab==='论文'?'本地筛选或输入公开英文关键词':'名称、编号或关键词'}/>
        {!net&&<select aria-label="研究分类" value={group} onChange={e=>{setGroup(e.target.value);setLimit(8)}}><option value="">全部分类</option>{groups.map(g=><option key={g} value={g}>{g}{tab==='历史'&&' · '+local.filter(r=>category(r)===g).length}</option>)}</select>}
        {tab==='论文'&&<button disabled={busy||q.trim().length<2} onClick={()=>void run({action:'search',query:q})}>联网检索三库</button>}
        {tab==='披露'&&<>
          <select aria-label="披露类型" value={kind} onChange={e=>setKind(e.target.value)}><option value="relation">投资者关系</option><option value="fulltext">公司公告</option></select>
          <input aria-label="起始日" type="date" value={start} onChange={e=>setStart(e.target.value)}/>
          <input aria-label="截止日" type="date" value={end} onChange={e=>setEnd(e.target.value)}/>
          <button disabled={busy||!start||!end} onClick={()=>{setQ('');void run({action:'events',start,end,kind})}}>查询巨潮首屏</button></>}
        <button disabled={busy} onClick={()=>void run()}>刷新本地</button>
      </div>
      {tab==='论文'&&<p>仅检索 arXiv 和 OpenAlex，DOI 由 OpenAlex 核对。请勿输入私有信息。</p>}
      {error&&<p role="alert">{error}</p>}{busy&&<p role="status">正在读取…</p>}
      {citation&&<Citation r={citation}/>}
      {net?.states&&<p>{Object.entries(net.states).map(([s,n])=>s+' '+n).join(' · ')}</p>}
      <div className="fr-caption">{net?'在线结果':'本地匹配'} {hits.length} 项 {net?.total!=null&&' · 上游共 '+net.total+' 项'}
        {data?.links[tab]&&<button disabled={busy} onClick={()=>setCitation(data.rows.find(r=>r.source==='论文'&&r.doi===data.links[tab]))}>查看来源论文与引用</button>}</div>
      {hits.slice(0,limit).map((r,i)=><article key={[tab,q,group,r.id||r.url,i].join('-')}>
        <div className="fr-title"><strong>{r.name}</strong><span>{category(r)||r.origins?.map(x=>x.source).join(' · ')}</span></div>
        <p>{r.source&&r.source!=='论文'&&r.id+' · '}{r.detail||r.date} {r.reason}</p>
        {r.diagnosis&&<p><b>建议核查</b> · {r.diagnosis.action}</p>}
        {r.pair&&<p>共同 {r.pair.months} 个月 · {r.pair.start} 至 {r.pair.end} · 中国 {(r.pair.china*100).toFixed(3)}% · 美国 {(r.pair.usa*100).toFixed(3)}%</p>}
        {r.mapping&&<p>A 股字段建议 · {r.mapping}（待复现）</p>}
        {r.definition&&<details><summary>{tab==='历史'?'历史公式':'来源定义'}</summary><p>{r.definition}</p></details>}
        {r.document&&<p>已核对 PDF 首页题名 · {r.document.pages} 页 · SHA-256 {r.document.sha256} <Link url={r.document.url} label="原文"/></p>}
        <Link url={r.url} label={r.code?'查看计算代码':tab==='历史'?'查看任务':'查看来源'}/>
        {r.doi&&<button disabled={busy} onClick={()=>void run({action:'doi',doi:r.doi!})}>联网核对 DOI</button>}
      </article>)}
      {limit<hits.length&&<button onClick={()=>setLimit(limit+20)}>再显示 20 项</button>}
    </div>}
  </section>
}
