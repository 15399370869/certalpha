import { useCallback, useEffect, useState } from 'react'
import { D2NumericalLearning, type NumericalLearning } from './D2NumericalLearning'
import { D2IndicatorLearning, isIndicator, type IndicatorLearning } from './D2IndicatorLearning'

type Health = {counts:Record<string,number>;forward_predictions:number;historical_catchup_predictions:number;latest_signal_day:string|null;integrity:{status:string}}
type Model = {id:string;kind:string;created_at:string;training_rows:number;training_cutoff:string|null;code_matches:boolean}
type Account = {id:string;name:string;mode:string;error?:string;status?:Health;models?:Model[]}
type Prediction = {day:string;mode:string;model_id:string;count:number;top_scores:[string,number][]}
type Learning = {error?:string;public_features:number;mined_features:number;failed_jobs:number;summary:{method:string;completed_cells:number;mean_rankic:number;worst_rankic:number;nonpositive_rankic_fraction:number;mean_icir:number;mean_diagnostic_net_sharpe:number|null;missing_sharpe_cells:number}[]}
type Detail = {id:string;health:Health;mode:string;running:string|null;job_configured:boolean;predictions:Prediction[];
 candidates:{id:string;expression:string;status:string;label:number|null}[];runs:{run_id:string;status:string;started_at:string;message?:string}[]}

async function request<T>(path='',post=false):Promise<T>{
 const response=await fetch('/api/workspace/online-shadow'+path,post?{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}:{})
 const text=await response.text();let body
 try{body=JSON.parse(text)}catch{throw new Error('影子服务接口尚未加载，请重启工作台后刷新。')}
 if(!response.ok)throw new Error(body.error||'影子服务请求失败')
 return body as T
}
const statusName:Record<string,string>={INTERRUPTED:'服务中断，结果待核对',RUNNING:'正在核对数据并计算',PREDICTED:'预测已保存或重复记录已核对',WAITING_DATA:'等待新增数据',FAILED:'运行失败',WAITING_MATURE_LABELS:'等待评价标签成熟',ENGINEERING_REJECTED:'工程拒绝',ECONOMIC_EVALUATED:'经济评价完成'}

export function OnlineShadowPage(){
 const [accounts,setAccounts]=useState<Account[]>([]),[id,setId]=useState(''),[detail,setDetail]=useState<Detail|null>(null)
 const [learning,setLearning]=useState<Learning|null>(null)
 const [numerical,setNumerical]=useState<NumericalLearning|IndicatorLearning|null>(null)
 const [error,setError]=useState(''),[notice,setNotice]=useState(''),[loading,setLoading]=useState(true),[busy,setBusy]=useState(false)
 const load=useCallback(async()=>{
  const data=await request<{accounts:Account[];factor_learning:Learning|null;numerical_learning:NumericalLearning|IndicatorLearning|null}>();setAccounts(data.accounts);setLearning(data.factor_learning);setNumerical(data.numerical_learning||null)
  setId(previous=>previous||data.accounts[0]?.id||'')
 },[])
 useEffect(()=>{void load().catch(e=>setError(String(e))).finally(()=>setLoading(false))},[load])
 useEffect(()=>{
  if(!id)return
  let alive=true
  setDetail(null)
  const refresh=async()=>{try{const data=await request<Detail>('/'+id);if(alive){setDetail(data);setError('')}}catch(e){if(alive)setError(String(e))}}
  void refresh();const timer=setInterval(()=>void refresh(),3000)
  return()=>{alive=false;clearInterval(timer)}
 },[id])
 const advance=async()=>{
  setBusy(true);setError('');setNotice('')
  try{const run=await request<{already_running:boolean}>('/'+id+'/advance',true);setNotice(run.already_running?'已有任务正在运行，请等待收据。':'任务已提交，运行记录会自动更新。');setDetail(await request<Detail>('/'+id));await load()}
  catch(e){setError(String(e))}finally{setBusy(false)}
 }
 const account=accounts.find(a=>a.id===id),latest=detail?.predictions[0]
 return <div className="mx-auto max-w-6xl space-y-6">
  <header><h1 className="text-xl font-semibold">D2 影子模型</h1><p className="mt-2 max-w-3xl text-sm text-muted">查看冻结模型的每日预测、候选学习进度和运行记录。影子预测尚未进入组合订单，模型效果须通过独立评价。</p></header>
  {isIndicator(numerical)?<D2IndicatorLearning data={numerical}/>:<D2NumericalLearning data={numerical}/>}
  {learning&&<section className="space-y-3 rounded-xl border border-line p-4"><h2 className="font-semibold">多因子深度学习与策略学习 · 开发实验</h2>{learning.error?<p role="alert" className="text-bad">结果绑定核验失败：{learning.error}</p>:<>
   <p className="text-sm text-muted">{learning.public_features} 个公开特征 + {learning.mined_features} 个挖掘公式。2 个训练种子 × 3 个随机股票池 × 3 个时间折；失败任务 {learning.failed_jobs}。各方法全部展示，不自动替换在线观察模型。</p>
   <p className="text-sm text-warn">历史开发区诊断，不是独立样本外结果。下表 Sharpe 使用理想化成交与固定成本，尚未由成交账本验证；随机股票池也不等于未知市场。</p>
   <div className="overflow-x-auto"><table className="w-full min-w-[740px] text-left text-sm"><thead className="bg-panel2 text-muted"><tr>{['方法','完成单元','平均 RankIC','最差 RankIC','IC≤0 比例','平均 ICIR','诊断 Sharpe'].map(t=><th className="p-2" key={t}>{t}</th>)}</tr></thead><tbody>{learning.summary.map(r=><tr key={r.method} className="border-t border-line"><td className="p-2">{({public_ridge:'公开因子 Ridge',all_ridge:'全部因子 Ridge',all_mlp:'全部因子 MLP',failure_memory:'失败经验加权',static_blend:'固定组合',policy_blend:'策略梯度组合'} as Record<string,string>)[r.method]||r.method}</td><td className="p-2">{r.completed_cells}</td><td className="p-2">{r.mean_rankic.toFixed(4)}</td><td className="p-2">{r.worst_rankic.toFixed(4)}</td><td className="p-2">{(100*r.nonpositive_rankic_fraction).toFixed(1)}%</td><td className="p-2">{r.mean_icir.toFixed(3)}</td><td className="p-2">{r.mean_diagnostic_net_sharpe===null?'条件不足':r.mean_diagnostic_net_sharpe.toFixed(3)}{r.missing_sharpe_cells>0&&<small className="block text-warn">{r.missing_sharpe_cells} 单元缺失</small>}</td></tr>)}</tbody></table></div>
  </>}</section>}
  {error&&<div role="alert" className="rounded-lg border border-bad p-4 text-bad">{error}<button onClick={()=>{setLoading(true);void load().catch(e=>setError(String(e))).finally(()=>setLoading(false))}} className="ml-3 underline">重新加载</button></div>}
  {notice&&<p role="status" className="text-brand">{notice}</p>}
  {loading&&<p role="status" className="text-muted">正在读取模型与审计账本…</p>}
  {!loading&&!accounts.length&&!error&&<section className="rounded-xl border border-line p-5"><h2 className="font-semibold">尚未登记影子账户</h2><p className="mt-2 text-muted">先通过 CLI 冻结合同和模型，再登记工作台账户。每日输入未配置时，不会生成预测。</p></section>}
  {!!accounts.length&&<>
   <div className="flex flex-wrap items-end justify-between gap-4">
    <label className="text-sm">观察账户<select value={id} onChange={e=>{setId(e.target.value);setNotice('')}} className="mt-2 block max-w-full rounded-md border border-line bg-panel p-2 text-ink">{accounts.map(a=><option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
    <button disabled={busy||!!detail?.running||!detail?.job_configured||!!account?.error} onClick={()=>void advance()} className="rounded-md bg-action px-4 py-2 text-white hover:bg-action-hover disabled:opacity-50">{busy||detail?.running?'正在运行…':account?.mode==='DEVELOPMENT_REPLAY'?'核对开发区回放样例':'检查新增数据并预测'}</button>
   </div>
   {account?.error&&<p role="alert" className="text-bad">账户读取失败：{account.error}</p>}
   {account?.mode==='DEVELOPMENT_REPLAY'&&<p className="rounded-lg border border-warn/50 bg-panel p-4 text-sm text-warn">当前是开发区历史回放样例。重复执行只核对已有记录，不增加真实前向天数，也不代表模型已经有效。</p>}
   {detail&&<>
    <section aria-label="观察进度" className="flex flex-wrap gap-x-8 gap-y-3 border-y border-line py-4 text-sm">
     <span>真实前向记录 <strong className="ml-2 tabular-nums">{detail.health.forward_predictions}</strong></span>
     <span>历史回放记录 <strong className="ml-2 tabular-nums">{detail.health.historical_catchup_predictions}</strong></span>
     <span>最新信号日期 <strong className="ml-2">{detail.health.latest_signal_day||'尚无预测'}</strong></span>
     <span>账本核验 <strong className="ml-2">{detail.health.integrity.status==='INTEGRITY_OK'?'一致':'待核查'}</strong></span>
    </section>
    <section className="space-y-3"><h2 className="font-semibold">冻结模型版本</h2><div className="overflow-x-auto rounded-lg border border-line"><table className="w-full min-w-[560px] text-left text-sm"><thead className="bg-panel2 text-muted"><tr>{['版本','模型类型','训练截止','训练样本','代码绑定'].map(x=><th key={x} className="p-3 font-medium">{x}</th>)}</tr></thead><tbody>{account?.models?.map(m=><tr key={m.id} className="border-t border-line"><td className="p-3">{m.id}</td><td className="p-3">{m.kind==='STOCK_RIDGE_SHADOW'?'股票 Ridge 基线':'候选筛选基线'}</td><td className="p-3">{m.training_cutoff||'见训练快照'}</td><td className="p-3 tabular-nums">{m.training_rows}</td><td className={'p-3 '+(m.code_matches?'text-ok':'text-bad')}>{m.code_matches?'匹配':'已变化，需新版本'}</td></tr>)}</tbody></table></div></section>
    <div className="grid gap-6 grid-cols-2">
     <section className="space-y-3"><h2 className="font-semibold">最近预测 · {latest?.day||'尚无记录'}</h2><p className="text-xs text-muted">展示最高的十个模型分数；不是实际持仓或已实现收益。有效预测证券数：{latest?.count??0}。</p>{latest?<div className="overflow-x-auto rounded-lg border border-line"><table className="w-full text-sm"><thead className="bg-panel2 text-muted"><tr><th className="p-2 text-left">证券代码</th><th className="p-2 text-right">预测分数</th></tr></thead><tbody>{latest.top_scores.map(([code,score])=><tr key={code} className="border-t border-line"><td className="p-2">{code}</td><td className="p-2 text-right tabular-nums">{score.toFixed(6)}</td></tr>)}</tbody></table></div>:<p className="text-muted">数据齐备且版本核对通过后，才会出现预测。</p>}</section>
     <section className="space-y-3"><h2 className="font-semibold">候选学习</h2><p className="text-sm text-muted">标签成熟、日历核验及去重条件满足后，才可训练新版本。工程失败不会被补成经济无效标签。</p>{detail.candidates.length?detail.candidates.map(c=><article key={c.id} className="border-b border-line py-3"><div className="flex flex-wrap justify-between gap-2 text-sm"><strong>{c.id}</strong><span className="text-warn">{statusName[c.status]||c.status}</span></div><p className="mt-2 break-all font-mono text-xs text-muted">{c.expression}</p></article>):<p className="text-muted">尚未登记候选。</p>}<p className="text-xs text-muted">正式效果尚未建立；页面不提供修改门槛或强制晋级操作。</p></section>
    </div>
    <section className="space-y-3"><h2 className="font-semibold">运行记录</h2>{!detail.runs.length?<p className="text-sm text-muted">尚无页面运行记录。点击上方按钮后，会保留完成、等待或失败收据。</p>:<div className="overflow-x-auto rounded-lg border border-line"><table className="w-full min-w-[520px] text-left text-sm"><thead className="bg-panel2 text-muted"><tr><th className="p-3">开始时间</th><th className="p-3">状态</th><th className="p-3">说明</th></tr></thead><tbody>{detail.runs.map(r=><tr key={r.run_id} className="border-t border-line"><td className="p-3">{new Date(r.started_at).toLocaleString()}</td><td className={'p-3 '+(r.status==='FAILED'?'text-bad':'')}>{statusName[r.status]||r.status}</td><td className="p-3 break-words">{r.message||'请等待任务结束'}</td></tr>)}</tbody></table></div>}</section>
   </>}
  </>}
 </div>
}
