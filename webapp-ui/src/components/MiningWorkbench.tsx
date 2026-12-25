import { GenerationModelSelect } from './GenerationModelSelect'
import {useCallback, useEffect, useRef, useState} from 'react'
import {BatchQuestions,ThreeQuestions,type BatchReview,type Review} from './ProposalReview'

type Settings={hypothesis:string;seed:number;min_bp:number;min_rankic:number;families:string[];model:string;snapshot:string;replication_reason?:string}
type Job={id:string;sha:string;state:string;step:string;settings?:Settings;receipts:number;arms:number
  review?:BatchReview;answers?:{ref:string;error?:string;review?:Review;role?:string;hypothesis?:string;experiment_id?:string}[]}
type Catalog={jobs:Job[];active:string|null;provider:{model:string;fingerprint:string}|null
  snapshots:{id:string;sha:string;days:number;coverage:number}[];families:Record<string,string>}
const labels:Record<string,string>={registered:'待手动启动',running:'运行中',completed:'已完成',failed:'执行中断',interrupted:'进程已退出',unknown:'请求状态待核实',invalid:'记录异常'}
async function api<T>(path='',body?:object,signal?:AbortSignal):Promise<T>{
  const r=await fetch('/api/workspace/mining'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store',signal})
  const data=await r.json()
  if(!r.ok) throw new Error(data.error||'任务未完成')
  return data
}

export function MiningWorkbench(){
  const [data,setData]=useState<Catalog>()
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const [checking,setChecking]=useState(false)
  const [id,setId]=useState('')
  const [model,setModel]=useState('')
  const [snapshot,setSnapshot]=useState('')
  const [chosen,setChosen]=useState(['residual','downside','liquidity','reversal'])
  const [note,setNote]=useState('')
  const [mode,setMode]=useState('guided')
  const [objective,setObjective]=useState('auto')
  const [reason,setReason]=useState('')
  const [seed,setSeed]=useState('1731')
  const [ic,setIc]=useState('0')
  const [bp,setBp]=useState('0')
  const [open,setOpen]=useState(false)
  const [preview,setPreview]=useState<{key:string;review:BatchReview}>()
  const seq=useRef(0)
  const refresh=useCallback(async(signal?:AbortSignal)=>{
    const turn=++seq.current
    try {
      const c=await api<Catalog>('',undefined,signal)
      if (!Array.isArray(c?.jobs) || !Array.isArray(c.snapshots) || !c.families || typeof c.families !== 'object') {
        throw Error('增量研究列表格式不完整，请刷新进度')
      }
      if(!signal?.aborted&&turn===seq.current){setData(c);setError('')}
    }catch(e){if(!signal?.aborted&&turn===seq.current)setError(String(e))}
  },[])
  useEffect(()=>{
    const controller=new AbortController()
    queueMicrotask(()=>{if(!controller.signal.aborted) void refresh(controller.signal)})
    return ()=>controller.abort()
  },[refresh])
  useEffect(()=>{
    if(!data?.active)return
    const timer=setInterval(()=>void refresh(),4000)
    return ()=>clearInterval(timer)
  },[data?.active,refresh])
  const job=data?.jobs.find(j=>j.id===id)??data?.jobs[0]
  const snap=data?.snapshots.find(s=>s.sha===snapshot)??data?.snapshots[0]
  const cfg=job?.settings
  const resume=job?.state==='interrupted'||job?.state==='failed'
  const draft={hypothesis:note.trim(),families:chosen,seed:Number(seed),min_rankic:Number(ic),min_bp:Number(bp),
    research_mode:mode,objective,replication_reason:mode==='replicate'?reason.trim():'',
    provider:data?.provider?.fingerprint??'',snapshot:snap?.sha,model:model||undefined}
  const key=JSON.stringify(draft)
  const approved=preview?.key===key&&preview.review.budget?.decision==='allow'
  async function send(action:string){
    if(busy||(action==='register'&&!approved))return
    if((action==='start'||action==='resume')&&!window.confirm('确认'+(action==='start'?'启动':'恢复')+'本次登记？未完成的模型请求可能产生费用，已完成的回执和成交断点会复用。'))return
    setBusy(true);setError('');seq.current++
    try{
      if(action==='preview'){
        setChecking(true)
        setPreview(undefined)
        setPreview({key,review:await api<BatchReview>('/preview',draft)})
        return
      }
      const result=await api<{id:string}>('/'+action,action==='register'?draft:{id:job?.id,sha:job?.sha})
      setId(result.id);setOpen(false);await refresh()
    }catch(e){setError(String(e))}finally{setBusy(false);setChecking(false)}
  }
  return <section className="space-y-3" aria-label="因子增量研究">
    <div className="ar-flex">
      <div><h2>因子增量研究</h2><p>先登记假设与门槛，再手动启动。结果进入验证中心，不自动终审或入池。</p></div>
      <div className="ar-flags">
        <a className="text-brand" href="?page=history#validation">历史增量结果 ↗</a>
        <button onClick={()=>void refresh()} disabled={busy}>刷新进度</button>
        <button onClick={()=>setOpen(!open)} aria-expanded={open}>{open?'收起登记':'登记增量实验'}</button>
      </div>
    </div>
    <div className="rg"><div className="rg-explainer">
      <div><b>① 先写下想验证的想法</b><p>提前定好比较对象和通过条件，避免看到结果后再挑标准。保存登记不会开始计算。</p></div>
      <div><b>② 确认后再开始</b><p>模型、随机选择和固定模板分别提出候选。对比三种办法，检查模型是否真的提供了新信息。</p></div>
      <div><b>③ 用过去的行情模拟买卖</b><p>先在 2022 年筛选，再用 2023 年的一段行情复测。两段数据都曾用于研究。</p></div>
      <div><b>④ 看是否超过原版</b><p>比较股票排序和扣费后的收益。验证中心保留结果，系统不会自动买入。</p></div>
    </div></div>
    {error&&<div className="ar-warn" role="alert">{error}</div>}
    {open&&data&&<form className="space-y-3 border-t border-line pt-3" onSubmit={e=>{e.preventDefault();void send('register')}}>
      <div className="rg-form">
        <label>研究模式<select value={mode} onChange={e=>setMode(e.target.value)}>
          <option value="guided">记忆辅助探索</option><option value="blind">盲对照</option><option value="replicate">指定复现</option>
        </select></label>
        <label>研究目标<select value={objective} onChange={e=>setObjective(e.target.value)}>
          <option value="auto">根据假设识别</option><option value="prediction">独立预测</option>
          <option value="portfolio">组合扣费收益与风险</option><option value="both">两类分别检验</option>
        </select></label>
      </div>
      <p className="text-xs text-muted">{mode==='guided'?'排除同口径已试公式。只向模型提供结构化目标、公式和获准使用的开发诊断。':mode==='blind'?'模型不读取历史尝试或失败结果。本地仍会拦截明确的整批重复。':'请在假设中写出要复现的已有公式。复现结果不能重复计作新发现，缺少结算凭证时仍须补证。'}</p>
      {mode==='replicate'&&<label className="block">复现目的
        <input className="block w-full" value={reason} onChange={e=>setReason(e.target.value)} required maxLength={160} minLength={8} placeholder="说明要核对的原始结果和原因，至少 8 字"/>
      </label>}
      <label className="block">研究假设
        <textarea className="mt-1 w-full rounded-lg border border-line bg-bg p-2 text-ink" placeholder="写下相对反转基准的预期改善及可能失效条件" value={note} onChange={e=>setNote(e.target.value)} minLength={3} maxLength={240} required/>
      </label>
      <div className="ar-flags">{Object.entries(data.families).map(([key,title])=><label key={key}>
        <input type="checkbox" checked={chosen.includes(key)} onChange={e=>setChosen(e.target.checked?[...chosen,key]:chosen.filter(x=>x!==key))}/>{title}
      </label>)}</div>
      <p>历史快照锁定这次使用的数据。种子是重复试验用的起点编号。下面两项门槛分别衡量排序改善和扣费后每天多赚多少，1 个基点等于 0.01 个百分点。</p>
      <div className="rg-form">
        <label>历史快照<select value={snap?.sha??''} onChange={e=>setSnapshot(e.target.value)}>
          {data.snapshots.map(s=><option key={s.id} value={s.sha}>{s.id} · {s.days} 日</option>)}
        </select></label>
        <label>起始种子<input type="number" min="1" max="99999999" required value={seed} onChange={e=>setSeed(e.target.value)}/></label>
        <label>最低 ΔRankIC<input type="number" min="0" max="1" step="any" required value={ic} onChange={e=>setIc(e.target.value)}/></label>
        <label>最低净增量 bp/日<input type="number" min="0" max="10000" step="any" required value={bp} onChange={e=>setBp(e.target.value)}/></label>
      </div>
      <p>沪深 300 历史成分 · 2022 年预筛 · 2023-01-16 至 2023-07-31 开发复测 · 反转基准 · 前 30 只等权 · 每 5 日调仓。该时段已用于研究。</p>
      <p>选择 2–4 个方向。写明公式时只给点名的公式分配模型名额。每方向最多 3 条，随机和模板各分配相同数量。登记原文留在本机。登记后继续使用同一模型。</p>
      {data.provider?<GenerationModelSelect label="登记模型" value={model} onChange={setModel} disabled={busy}/>:<p>缺少活动模型</p>}
      {!snap&&<div className="ar-warn">没有可核验的开发快照，暂停登记。</div>}
      <p className="text-xs text-muted">先在本地查同口径记录，核对研究目标和名额。手动启动后，缺答或修改说明与公式不符会占用失败名额。选择记忆辅助探索时，本批合规开发诊断可供以后同口径探索使用。</p>
      <div className="ar-flags">
        <button type="button" onClick={()=>void send('preview')} disabled={!snap||chosen.length<2||busy||note.trim().length<3}>先看三问，不消耗预算</button>
        <button type="submit" disabled={!approved||!snap||!data.provider||chosen.length<2||busy}>保存登记，不调用模型</button>
      </div>
      {checking&&<p role="status" className="text-xs text-muted">{mode==='blind'?'正在核对本地预算…':'正在核对历史证据、计算预筛期排序和目标名单。首次比较可能需要几十秒。'}</p>}
      {preview?.key===key&&<BatchQuestions review={preview.review}/>}
    </form>}
    {job&&data&&<div className="space-y-2 border-t border-line pt-3">
      <div className="ar-flags"><label>增量实验记录<select value={job.id} onChange={e=>setId(e.target.value)}>
        {data.jobs.map(j=><option value={j.id} key={j.id}>{j.id}</option>)}
      </select></label><b>{labels[job.state]}</b></div>
      {cfg&&<><p className="break-all">{cfg.hypothesis}</p>
        {cfg.replication_reason&&<p>复现目的　{cfg.replication_reason}</p>}
        <p>{cfg.families.map(k=>data.families[k]).join('、')} · {cfg.model} · 种子 {cfg.seed} · 最低 ΔRankIC {cfg.min_rankic} · 最低净增量 {cfg.min_bp} bp/日</p>
        <small>快照 {cfg.snapshot.slice(0,12)} · 已收模型回执 {job.receipts} · 成交回放断点 {job.arms}</small></>}
      <div aria-live="polite" className="rg-tip">最近记录　{job.step||'暂未写入执行步骤'}<p>{job.state==='registered'?'还未开始。请核对假设、门槛和模型，再决定是否启动。':job.state==='completed'?'计算已结束，可前往验证中心核对每组贡献。':resume?'研究没有正常结束。恢复时将复用已有的回执和成交记录。':'模型回执表示已收到答复，成交断点表示保存了模拟交易进度。两者都不代表因子通过。'}</p></div>
      {job.review&&<BatchQuestions key={job.id} review={job.review}/>}
      {job.answers?.map(({ref,review,error,role,hypothesis,experiment_id})=><details key={ref} className="rounded border border-line p-2">
        <summary className="cursor-pointer">{ref} · {role} {review?.expression??(error==='budget_skipped'?'未分配名额':'未接受提案')}</summary>
        {hypothesis&&<p>{hypothesis} · {experiment_id?.slice(0,12)}</p>}
        {review?<ThreeQuestions review={review}/>:<p>{error==='budget_skipped'?'未分配该名额，不补发请求。':error==='change_mismatch'?'修改说明与执行方案不一致。':error==='outside_budget'?'超出已批准的公式范围。':'本名额未产出合规候选 · '+error}</p>}
      </details>)}
      {job.state==='unknown'&&<p>已有发出记录但无响应，无法确认调用结果。请核对模型侧请求记录，不会自动补发。</p>}
      {(resume||job.state==='registered')&&<button disabled={busy||!!data.active} onClick={()=>void send(resume?'resume':'start')}>{resume?'从断点恢复':'启动已登记实验'}</button>}
      {job.state==='completed'&&<a className="text-brand" href={'?page=history&study='+job.id+'#validation'}>查看本次增量与收益归因 →</a>}
    </div>}
  </section>
}
