import {useEffect,useState} from 'react'
import type {NextResearch} from './NextHypotheses'

type Interval={lower:number;upper:number;mean:number}
type Cost={gross:number;net:number;saved:number;basis:string}
export type Root={formula:string;ref:string;direction?:number;status:string;prediction?:Interval;residual?:Interval;drawdown?:number;turnover?:number;cost?:Cost}
type Job={id:string;state:string;step:string;plan:{
  proposal:string;source:{result_sha256:string};evidence:{ref:string;formula:string;observation:string}
  scope:string;track:string;control:string;child:string;change:string;metric:string;minimum:number;unit:string
  config:{costs:string;top_n:number;timing:string;horizon:number;test_start:string;end:string;screen:string;screen_start:string;screen_end:string;pool:{expression:string}[]}
  rules:{min_days:number;alpha:number;comparisons:number;max_extra_turnover:number;max_extra_drawdown:number}
  params:Record<string,unknown>
};result?:{
  screen:{ic:number;icir:number;failures:string[]};independent?:boolean;prediction?:Interval;residual?:Interval
  cost?:Cost;drawdown_change?:number;turnover_change?:number;net?:Interval;scope?:Interval
  primary?:Interval;calibration?:{half_life:number};blocked?:string;next?:string
}}
type Catalog={jobs:Job[];invalid:number}
const num=(x?:number)=>x!=null&&Number.isFinite(x)?x.toFixed(5):'待补证'
const pct=(x?:number)=>x!=null&&Number.isFinite(x)?(x*100).toFixed(3)+' 个百分点':'待补证'
const ci=(q?:Interval)=>q?num(q.mean)+' ['+num(q.lower)+', '+num(q.upper)+']':'待补证'
async function api<T>(path:string,body?:object):Promise<T>{
  const response=await fetch('/api/workspace/experiments/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'})
  const data=await response.json()
  if(!response.ok)throw Error(data.error||'实验请求失败')
  return data
}

function Measures({root}:{root:Partial<Root>}){
  const c=root.cost
  const risk=root.drawdown==null?'待补证':root.drawdown<0?'回撤减小':root.drawdown>0?'回撤扩大':'回撤持平'
  const cost=!c?'待补证':c.saved>0?'成本下降':c.saved<0?'成本上升':'成本持平'
  const alpha=!root.residual||!root.prediction?'待补证':
    root.residual.lower>0&&root.prediction.lower>0?'两项下界均为正':'独立增量证据不足'
  return <div className="grid gap-2 rounded bg-panel2 p-2 text-xs lg:grid-cols-3">
    <div><b>Alpha · {alpha}</b><p>条件 RankIC {ci(root.residual)}</p><p>ΔRankIC {ci(root.prediction)}</p></div>
    <div><b>组合 · {risk}</b><p>最大回撤幅度变化 {pct(root.drawdown)}</p><p>累计换手变化 {num(root.turnover)}</p></div>
    <div><b>组合 · {cost} {c?.basis}</b><p>节省成本 {pct(c?.saved)}</p><p>毛收益差 {pct(c?.gross)} · 净收益差 {pct(c?.net)}</p>
      {c&&c.gross<=0&&c.net>0&&c.saved>0&&<p className="text-warn">净改善来自节省成本，毛收益未提高。</p>}</div>
  </div>
}

function PlanView({job,busy,submit}:{job:Job;busy:boolean;submit:(action:string,body:object)=>void}){
  const {plan:p,result:r}=job
  const c=p.config,u=p.rules
  const resume=['failed','interrupted'].includes(job.state)
  return <div className="min-w-0 space-y-2 break-words rounded-md border border-line p-3 text-xs">
    <div className="flex flex-wrap justify-between gap-2"><b>{p.track} · 子实验 {job.id.slice(0,12)}</b><span>{job.step}</span></div>
    <p className="text-warn">{p.scope}</p>
    <p>基准池　<code className="break-all">{c.pool.map(x=>x.expression).join('，')}</code></p>
    <p>对照组　<code className="break-all">{p.control}</code></p>
    <p>实验组　<code className="break-all">{p.child}</code></p>
    <p>本次修改　{p.change}</p>
    <p>预筛 {c.screen_start} 至 {c.screen_end} · {c.screen}</p>
    <p>复测 {c.test_start} 至 {c.end} · {c.timing} · 每 {c.horizon} 日调仓 · 前 {c.top_n} 只 · {c.costs}</p>
    <p>主指标　{p.metric} · 门槛 {p.minimum} {p.unit} · 至少 {u.min_days} 日 · 校正水平 {u.alpha} / {u.comparisons}</p>
    <p>回撤幅度最多增加 {pct(u.max_extra_drawdown)} · 累计换手最多增加 {u.max_extra_turnover} 倍</p>
    <p>独立预测同时看条件 RankIC 与预测增量。回撤和成本只描述两组成交结果，不替代预测检验。</p>
    {Object.keys(p.params).length>0&&<p className="break-all">固定参数　{JSON.stringify(p.params)}</p>}
    <details><summary className="cursor-pointer text-brand">查看完整登记与指纹</summary>
      <pre className="max-h-52 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify(p,null,2)}</pre>
    </details>
    {(job.state==='registered'||resume)&&<button className="rounded bg-brand px-3 py-2 text-white" disabled={busy}
      onClick={()=>submit(resume?'resume':'start',{id:job.id})}>{resume?'恢复子实验':'手动启动开发复测'}</button>}
    {r&&<>
      <p>预筛 RankIC {num(r.screen.ic)} · ICIR {num(r.screen.icir)}　{r.screen.failures.join('，')}</p>
      {r.calibration&&<p>训练段冻结半衰期 {r.calibration.half_life} 天</p>}
      {r.primary&&<p>主指标及校正区间　{ci(r.primary)} {p.unit}</p>}
      {r.prediction&&<><Measures root={{prediction:r.prediction,residual:r.residual,cost:r.cost,drawdown:r.drawdown_change,turnover:r.turnover_change}}/>
        <p>独立预测证据{r.independent?'达到开发门槛':'不足'}。风险、成本为配对观察值，节省成本不能证明 Alpha。</p></>}
      {r.net&&<p>配对净增量 {ci(r.net)} bp/日 {r.scope&&' · 范围效应 '+ci(r.scope)+' bp/日'}</p>}
      {r.blocked&&<p className="text-warn">{r.blocked}</p>}
      {r.next&&<p>后续研究　{r.next}</p>}
    </>}
  </div>
}

type Props={report:NextResearch;index:number;refId:string;select:(i:number,ref:string)=>void}
export function FollowupExperiments({report,index,refId,select}:Props){
  const [catalog,setCatalog]=useState<Catalog>({jobs:[],invalid:0})
  const [error,setError]=useState(''),[busy,setBusy]=useState(false)
  const [revision,refresh]=useState(0)
  const {source,proposals,repairs}=report
  const study=source.study
  const selected=proposals[index]??proposals[0]
  const ev=selected?.evidence.find(e=>e.ref===refId)??selected?.evidence[0]
  useEffect(()=>{
    let active=true,timer:number
    async function read(){
      try{
        const data=await api<Catalog>(study)
        if(!active)return
        setCatalog(data)
        if(data.jobs.some(j=>j.state==='running'))timer=window.setTimeout(read,4000)
      }catch{if(active)setError('实验记录读取失败，请刷新重试')}
    }
    void read()
    return ()=>{active=false;window.clearTimeout(timer)}
  },[study,revision])
  async function submit(action:string,body:object){
    setBusy(true);setError('')
    try{
      const job=await api<Job>(action,body)
      if(action==='compile')setCatalog(old=>({...old,jobs:[job,...old.jobs.filter(x=>x.id!==job.id)]}))
      refresh(n=>n+1)
    }catch(e){setError(e instanceof Error?e.message:'操作失败')}
    finally{setBusy(false)}
  }
  const jobs=catalog.jobs.filter(j=>j.plan.source.result_sha256===source.result_sha256)
  const byFormula=new Map<string,Root[]>()
  for(const row of report.roots??[]){
    const key=(row.direction===-1?'−':'')+row.formula
    if(!byFormula.has(key))byFormula.set(key,[])
    byFormula.get(key)!.push(row)
  }
  const current=jobs.filter(j=>j.plan.proposal===selected?.id&&j.plan.evidence.ref===ev?.ref)
  return <div className="min-w-0 space-y-3 border-t border-line pt-3" aria-label="假设转实验">
    {selected&&ev&&<>
      <div className="flex flex-wrap items-center gap-2">
        <label className="min-w-0 flex-1 text-xs">选择母因子与证据
          <select aria-label="母因子与证据" value={ev.ref} onChange={e=>select(index,e.target.value)}
            className="mt-1 block w-full rounded border border-line bg-panel2 p-2">
            {selected.evidence.map(e=><option key={e.ref} value={e.ref}>{e.formula} · {e.ref}</option>)}
          </select>
        </label>
        <button type="button" className="rounded border border-brand px-3 py-2 text-sm text-brand" disabled={busy}
          onClick={()=>submit('compile',{study,proposal:selected.id,ref:ev.ref})}>生成可执行实验</button>
      </div>
      <p className="text-xs text-muted">只登记方案，重复点击沿用已有编号。手动启动后使用本地快照，不调用模型、不入池。</p>
      {current.map(job=><PlanView key={job.id} job={job} busy={busy} submit={submit}/>)}
    </>}
    {error&&<p role="alert" className="text-xs text-warn">{error} <button onClick={()=>{setError('');refresh(n=>n+1)}}>刷新记录</button></p>}
    {!!(catalog.invalid||jobs.length!==catalog.jobs.length)&&<p className="text-xs text-warn">有记录未通过指纹或来源核对，已隔离。</p>}
    <details className="text-xs" aria-label="研究假设演化树">
      <summary className="cursor-pointer font-semibold text-brand">研究假设演化树 · {byFormula.size} 条母公式 · {jobs.length} 个子实验</summary>
      <p className="my-2 break-all">母实验 {study} · 同方向同公式合并展示。风险及成本为历史观察值，负的回撤变化表示回撤减小。</p>
      <div className="max-h-96 space-y-2 overflow-auto">
        {[...byFormula].map(([key,rows])=>{
          const refs=new Set(rows.map(r=>r.ref))
          const children=jobs.filter(j=>refs.has(j.plan.evidence.ref))
          const root=rows[0]
          return <details key={key} className="border-l-2 border-line pl-3">
            <summary className="cursor-pointer break-all py-1"><code>{key}</code> · {root.status} · {children.length} 个子实验</summary>
            <p className="break-all text-muted">{[...refs].join('、')}</p>
            {(root.prediction||root.residual||root.cost||root.drawdown!=null)&&<Measures root={root}/>}
            {repairs.filter(x=>x.evidence.some(e=>refs.has(e.ref))).map(x=><p key={x.reason}>{x.title} · {x.action}</p>)}
            {proposals.map((card,i)=>{
              const evidence=card.evidence.find(e=>refs.has(e.ref))
              if(!evidence)return null
              return <div key={card.id} className="my-2 ml-2 space-y-1 border-l border-line pl-3">
                <p>{evidence.observation}</p>
                <button type="button" className="text-left text-brand underline" onClick={e=>{
                  select(i,evidence.ref)
                  e.currentTarget.closest('section')?.scrollIntoView({block:'start'})
                }}>{card.title}</button>
                <p>修改方案　{card.treatment}</p>
                {children.filter(j=>j.plan.proposal===card.id).map(j=><p key={j.id} className="break-all">↳ {j.id.slice(0,12)} · {j.plan.child} · {j.step} {j.result?.next}</p>)}
              </div>
            })}
          </details>
        })}
      </div>
    </details>
  </div>
}
