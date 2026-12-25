import { GenerationModelSelect } from '../components/GenerationModelSelect'
import type {Trace,LogProtocol} from './ResearchLog'
import {ResearchDesk, RoundEvidence, type Evidence} from '../components/ResearchDesk'
import {LayerPanel, RoundLayers} from './AutoResearchLayers'
import {loadLayers, type LayerResult} from './autoResearchEvidence'
import {useEffect, useRef, useState} from 'react'
import {Activity, ArrowRight, FlaskConical, Play, ShieldCheck, Square} from 'lucide-react'
import './autoresearch.css'
import {ResearchGuide,RoundGuide} from './ResearchGuide'
import {MiningWorkbench} from '../components/MiningWorkbench'
import {ThreeQuestions,type Review} from '../components/ProposalReview'
import {IterationTree} from '../components/IterationTree'
import {useWorkspace} from '../state'

const families: Record<string,string> = {reversal:'短期反转',trend:'趋势动量',volume:'成交量',low_vol:'低波动'}
const arms: Record<string,string> = {A:'随机修改',B:'邻近窗口',C:'直接提案',D:'实验记忆',E:'真实诊断',F:'打乱诊断'}
const pairedArms: Record<string,string> = {...arms,C:'四字段与记忆',D:'编号与记忆',E:'真实诊断与探索',F:'打乱诊断与探索'}
const status: Record<string,string> = {baseline:'基线',keep:'保留',discard:'拒绝',insufficient:'证据不足',failed:'失败',unchanged:'沿用基线'}
const reasons: Record<string,string> = {net_gain_below_minimum:'净增量低于 5 bp',ic_guard_failed:'单因子 IC 未达标',
  invalid_schema:'提案缺少必要字段或包含额外指令',unsupported_edit:'修改不在本轮允许范围内',
  invalid_option_id:'选项编号无效',invalid_json:'无法解析提案',mechanism_number:'机制说明包含数字',
  mechanism_word_or_symbol:'机制说明触发用词或符号限制',HTTPError:'模型服务请求失败',
  direction_conflict:'修改方向与实际代码不符',evidence_mismatch:'引用的证据与编辑不匹配',
  mechanism_contains_instruction:'经济解释夹带数值或修改指令',invalid_mechanism:'机制假说缺失或格式不符',
  no_directed_edit:'可用证据不足或对应修改已尝试，未调用模型和回测',
  'unconfirmed model identity':'模型身份未核实',edit_code_mismatch:'提案与表达式不符',
  TimeoutError:'模型请求超时',model_mismatch:'模型身份不匹配',JSONDecodeError:'模型回复不是有效 JSON',
  RuntimeError:'运行错误（未细分）',ValueError:'提案或计算结果未通过校验',
  composite_ic_guard_failed:'合成 IC 未达标',too_few_common_observations:'共同周期不足',development_thresholds_met:'净增量与 IC 均达标',
  duplicate_exposure:'单式或合成持仓重合达到 90%',component_not_beaten:'扣费后未能比每项成分对照都多出 5 bp',novelty_inconclusive:'增量证据不足，暂缓保留',
  style_replica:'几乎完全复制已知暴露',nonpositive_residual:'剔除共同暴露后平均 RankIC 不为正',residual_positive:'残差信息达标',
  residual_uncertain:'共同暴露较高，残差信息仍不确定',exposure_coverage:'共同暴露检验样本不足',
  no_child_retained:'未保留子式', different_ic_dates:'IC 日期未对齐'}
type Catalog = {topics?:string[],ids:string[],active:string|null,paired_v28?:boolean,efficient_v29?:boolean,diverse_v210?:boolean,quality_v211?:boolean,single_v213?:boolean,mechanisms_v212?:boolean,compose_v214?:boolean,falsify_v215?:boolean,reconstruct_v216?:boolean,sources_v217?:boolean,adaptive_v218?:boolean,provider:{model:string,fingerprint:string}|null}
type Diversity = {separated:number,retained_separated?:number,close:number,unknown:number,allocations:Record<string,number>,
  qualified?:string[],repair_qualified?:string[],repairs?:number,repair_kept?:number,
  novelty?:{screened:number,reasons:Record<string,number>,deferred:string[],component_tests:number,revisions?:Record<string,{source:string,recipe:string,status:string}>},
  routing?:Record<string,{attempts:number,separated:number,mechanisms:number}>,
  interactions?:number,interaction_trials?:number,mechanism_counts?:Record<string,number>,mechanism_candidates?:Record<string,string>,mechanism_names?:Record<string,string>,
  separated_by_task:Record<string,number>,nearest:Record<string,{peer:string,overlap:number}>,
  blocks:{after:number,task:string,spent:number,separated:number}[]}
type Exposure = {r2?:number,paired:number,required:number,correlations?:Record<string,number>,mean?:number,lower?:number,upper?:number,reason:string}
type Novelty = {exposure?:Exposure,nearest:Record<string,{peer:string,overlap:number}>, incomplete:boolean,
  checks:{ref:string,entry:number,reason:string,unmatched?:number,n?:number,locked?:number,mean_bp?:number,low_bp?:number,high_bp?:number}[]}
type Decision = {novelty?:Novelty,n_ic?:number,child_ic?:number,parent_ic_delta?:number,root_ic_delta?:number,
  composite_n_ic?:number,composite_parent_ic_delta?:number,composite_root_ic_delta?:number,status:string,reason?:string,parent_net_delta?:number,root_net_delta?:number,n_pairs?:number,n_scheduled?:number,composite_child_ic?:number,incumbent_check?:Decision}
type Metrics = {mean:number|null, days:number}
type Contract = {version:string,anomaly:string,evidence_id:string,evidence:Record<string,Metrics|number>,
  source:string|null,change:{field:string,before:number|string,after:number|string},falsifier:string}
export type Row = Evidence & {counterexample?:{source:string,recipe:string,reason:string},proposal_review?:Review,trace?:Trace,id:string,parent?:string,edit?:string,hypothesis?:string,source?:string,code?:{expression:string,condition:string,curve:string,modifier?:string},
  origin?:'rule'|'model'|'reserve',model_error?:string,repair?:'ic'|'net',incumbent?:string,
  mechanism?:string,mechanism_name?:string,prediction?:string,
  choices?:string[],option_id?:number,contract?:Contract,test?:{status:string,parent:number|null,root:number|null},
  decision?:Decision,diagnostics?:{standalone?:Metrics,composite?:Metrics,horizons?:Record<string,Metrics>,
  early?:Metrics,late?:Metrics,trading?:{net:number,mean_fee:number,blocked_entries:number,missing_exits:number},
  groups?:Record<string,{high:Metrics,low:Metrics}>}}
export type Study = {trace_protocol?:LogProtocol,exit_code?:number,activity?:{digest?:string,error?:string,at:string|null,seq:number|null,kind:string,row?:string|null,task?:string|null}[],
  exposure_review?:{rows:Record<string,Exposure & {status:string}>,cpu_seconds:number}|{error:string}|null,
  layers?:LayerResult,layer_tail?:string,id:string,stage:string,state:string,model?:string,generator?:string,verified:boolean,rows:Row[],budget:number,tasks:string[],
  deduplicate?:string,redistribution?:boolean,productivity?:{diversity?:Diversity,per_100:number,assigned:number,evaluated:number,unique:number,insufficient:number,
    duplicate_formula:number,duplicate_targets:number,sources:Record<'rule'|'model'|'reserve',{unique?:number}>},
  contract_version?:string,search?:string[],audit_dates?:string[],exhausted?:string[],
  review?:{unique_children:number,first_pairs:number,changed:number,diagnosis_checks:number,
    arms:Record<string,{sent?:number,matched?:number,evaluated:number,distinct:number,tokens?:number}>},
  usage:{sent:number,matched:number,failed:number,tokens:number,known:number},
  stop_policy?:{version:string,failures:number,windows:number,discards:number,insufficient:number},
  selected:Record<string,{candidate:string,audit?:Decision,spent?:number,stop?:string,stop_label?:string}>,
  arms:Record<string,{attempts:number,kept:number,failed:number,tasks:number,historical_passes:number}>,
  contrasts:Record<string,{cycles:number,mean_bp?:number,bonferroni_99pct_bp?:number[],low_coverage?:string[]}>}
const base='/api/workspace/autoresearch'
async function request<T>(path='', body?:object):Promise<T>{
  const response=await fetch(base+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'})
  const data=await response.json()
  if (!response.ok) throw Error(data.error || '请求未完成')
  return data
}
function label(task:string,names:Record<string,string>=arms){
  const [family,seed,a]=task.split('-')
  return families[family]+' · '+seed+' · '+a+' '+names[a]
}
function fmt(v?:number|null,bp=false){return v==null?'—':bp?(v*10000).toFixed(2)+' bp':v.toFixed(4)}
function reason(d?:Decision):string{
  if(d?.reason?.startsWith('incumbent_'))return '与保留版本比较时，'+reason(d.incumbent_check)
  return d?.reason?(reasons[d.reason]||d.reason):''
}
const measures: Record<string,string> = {
  standalone:'单式 IC',composite:'合成 IC',early:'前半段 IC',late:'后半段 IC',neutral_ic:'中性化 IC',
  'groups.relative_volume.low':'低量组 IC','groups.relative_volume.high':'高量组 IC',
  'groups.volatility.low':'低波动组 IC','groups.volatility.high':'高波动组 IC',
  'last_test.parent_ic_delta':'上轮单式 IC 变化','last_test.parent_net_delta':'上轮净增量',
  'last_test.composite_parent_ic_delta':'上轮合成 IC 变化',
}
const fields: Record<string,string> = {window:'回看窗口',smooth:'平滑天数',curve:'强度变换',condition:'信号条件'}
const verdicts: Record<string,string> = {supported:'达到预期',refuted:'未达预期',inconclusive:'证据不足'}
const auditStatus:Record<string,string> = {...status,keep:'通过',discard:'未通过'}
const terms:Record<string,string> = {none:'无',quiet:'偏低量',active:'偏高量',stable:'偏低波动',volatile:'偏高波动',
  orthogonal:'剔除趋势影响',neutral:'行业市值中性化',linear:'线性',tails:'强调两端',clip:'截断极值'}
function editText(row?:Row){
  if(!row?.edit)return row?.id.endsWith('/0')?'原始基线':'—'
  const [key,value]=row.edit.split('=')
  if(key==='mechanism')return '检验'+(row.mechanism_name||value)
  const suffix=key==='window'||key==='smooth'?' 日':''
  const change=row.contract?.change
  const before=change?.field===key?(terms[change.before]||change.before)+' → ':''
  return (fields[key]||key)+' '+before+(terms[value]||value)+suffix
}
function formulaKey(row?:Row){
  const c=row?.code
  if(c?.expression&&c.condition&&c.curve)return JSON.stringify([c.expression,c.condition,c.modifier,c.curve])
}
function retainedFormulas(attempts:Row[]){
  const groups=new Map<string,Row[]>()
  let unknown=0
  for(const r of attempts){
    if(r.decision?.status!=='keep')continue
    const key=formulaKey(r)
    if(!key){unknown++;continue}
    if(!groups.has(key))groups.set(key,[])
    groups.get(key)!.push(r)
  }
  const formulas=[...groups.values()]
  const models=formulas.filter(rows=>rows.some(r=>/-[CDEF]\//.test(r.id)))
  const shared=models.filter(rows=>rows.some(r=>/-[AB]\//.test(r.id)))
  return {formulas,unknown,models:models.length,shared:shared.length}
}
function comparisonFor(s:Study,other:string){
  const c=s.contrasts['E-'+other]
  if(!c||s.contract_version!=='v2.8'||s.generator!=='model')return c
  const missing=new Set(c.low_coverage)
  for(const key of ['E',other]){
    const attempts=s.arms?.[key]?.attempts
    if('CDEF'.includes(key)&&attempts&&s.review?.arms[key]&&(s.review.arms[key].matched??0)<.9*attempts)missing.add(key)
  }
  if(missing.size)return {...c,mean_bp:undefined,bonferroni_99pct_bp:undefined,low_coverage:[...missing]}
  return c
}
function deltas(values:(number|undefined)[]){
  return [...new Set(values.map(v=>fmt(v,true)))].join('、')||'—'
}
function summarize(s:Study){
  const index=new Map(s.rows.map(r=>[r.id,r]))
  const attempts=s.rows.filter(r=>!r.id.endsWith('/0')&&r.decision)
  const kept=attempts.filter(r=>r.decision?.status==='keep').length
  const failed=attempts.filter(r=>r.decision?.status==='failed')
  const discarded=attempts.filter(r=>r.decision?.status==='discard').length
  const failures=new Map<string,Row[]>()
  for(const r of failed){
    const why=reason(r.decision)||'未记录原因'
    if(!failures.has(why))failures.set(why,[])
    failures.get(why)!.push(r)
  }
  const branches=s.tasks.map(task=>{
    const selection=s.selected[task], audit=selection?.audit
    const rows=attempts.filter(r=>r.id.startsWith(task+'/'))
    const row=selection?index.get(selection.candidate):rows.at(-1)
    return {task,selection,audit,row,spent:rows.length,failed:rows.filter(r=>r.decision?.status==='failed').length}
  })
  const passed=branches.filter(b=>b.audit?.status==='keep')
  const formulas=new Set(passed.map(b=>formulaKey(b.row)))
  const audited=branches.filter(b=>b.audit).length
  const frozen=branches.filter(b=>b.selection)
  return {attempts,kept,failed,discarded,failures,branches,passed,audited,frozen,
    distinct:formulas.has(undefined)?null:formulas.size,
    changed:frozen.filter(b=>!b.selection.candidate.endsWith('/0')).length,
    unchanged:branches.filter(b=>b.audit?.status==='unchanged').length,
    rejected:branches.filter(b=>b.audit?.status==='discard').length,
    insufficient:branches.filter(b=>b.audit?.status==='insufficient').length}
}
type Summary=ReturnType<typeof summarize>
export type Jump=(task:string,round?:string)=>void
type Observation={id:string,read:string,completed:number,started:number,audited:number,changed?:string}
function observeStudy(s:Study,read:string,previous?:Observation):Observation{
  const completed=s.rows.filter(r=>r.decision&&!r.id.endsWith('/0')).length
  const started=s.rows.filter(r=>!r.id.endsWith('/0')).length
  const audited=Object.values(s.selected).filter(v=>v.audit).length
  const last=previous?.id===s.id?previous:undefined
  const advanced=last&&(completed>last.completed||started>last.started||audited>last.audited)
  return {id:s.id,read,completed,started,audited,changed:advanced?read:last?.changed}
}
function runLabel(s:Study){
  if(s.state==='cancelled')return '已停止'
  if(s.state==='stopping')return '正在停止'
  if(s.state==='unconfirmed')return s.stage+' · 状态待确认'
  if(s.state!=='failed')return s.stage
  if(s.exhausted?.length)return '部分分支失败'
  if(s.verified||s.stage==='已中止')return '运行失败 · '+s.stage
  return s.stage+' · 运行状态待确认'
}
function resultTitle(s:Study,m:Summary){
  if(!s.verified){
    if(s.state==='cancelled')return '研究已停止，尚无完整结论'
    if(s.state==='stopping')return '正在停止，以下为已记录的进展'
    if(s.state==='failed'||s.state==='unconfirmed')return '记录未核验，暂不能下结论'
    if(m.audited)return '历史复核已记录 '+m.audited+' 个分支，等待完整核验'
    return s.stage+'中，尚无历史复核结论'
  }
  if(!m.audited)return '尚无历史复核结果'
  if(!m.passed.length)return m.unchanged===m.audited?'所有分支都沿用基线，未选出新公式':'没有新公式通过历史复核'
  return m.passed.length+' 个分支通过历史复核'+(m.distinct==null?'':'，去重后 '+m.distinct+' 个公式')
}
export function StudyReport({s,m=summarize(s),jump}:{s:Study,m?:Summary,jump:Jump}){
  const [filter,setFilter]=useState('auto')
  const singleReport=s.contract_version==='v2.13'
  const names=singleReport?{...arms,E:'单因子优先搜索'}:s.contract_version==='v2.18'?{...arms,E:'信息扩展与自适应预算'}:s.contract_version==='v2.17'?{...arms,E:'固定预算信息扩展'}:s.contract_version==='v2.16'?{...arms,E:'反例驱动重构'}:s.contract_version==='v2.15'?{...arms,E:'经济假说证伪'}:s.contract_version==='v2.14'?{...arms,E:'自主组合经济假说'}:s.contract_version==='v2.12'?{...arms,E:'经济假说搜索'}:s.contract_version==='v2.8'?pairedArms:s.contract_version==='v2.11'?{...arms,E:'质量优先搜索'}:s.contract_version==='v2.10'?{...arms,E:'持仓多样性搜索'}:s.contract_version==='v2.9'?{...arms,E:'高效搜索'}:arms
  const y=s.productivity
  const diversity=y?.diversity
  const unique=(i:number)=>[...new Set(s.tasks.map(t=>t.split('-')[i]))]
  const groups=unique(2), comparison=comparisonFor(s,'F')
  const retained=retainedFormulas(m.attempts)
  const choice=filter==='auto'?(s.verified&&m.passed.length?'passed':'all'):filter
  const options=[['all','全部分支',m.branches],['passed','复核通过',m.passed],
    ['rejected','复核未通过',m.branches.filter(b=>b.audit?.status==='discard')],
    ['base','沿用基线',m.branches.filter(b=>b.audit?.status==='unchanged')],
    ['insufficient','复核证据不足',m.branches.filter(b=>b.audit?.status==='insufficient')],
    ['failed','有失败记录',m.branches.filter(b=>b.failed)]] as const
  const visible=options.find(([id])=>id===choice)?.[2]||[]
  const total=s.tasks.length*s.budget
  const closed=Object.entries(s.selected).filter(([,item])=>s.stop_policy && item.stop && item.stop!=='budget_exhausted' && item.spent!=null)
  const saved=closed.reduce((acc,[,item])=>acc+s.budget-item.spent!,0)
  const evaluated=m.attempts.length-m.failed.length
  const representative=m.passed[0]
  const methods=[...new Set(m.passed.map(b=>b.task.split('-')[2]))]
  const edits=new Map<string,number>()
  for(const r of m.attempts){
    if(r.edit&&r.decision?.status!=='failed'){
      const key=r.edit.split('=')[0]
      edits.set(key,(edits.get(key)||0)+1)
    }
  }
  const failures=[...m.failures].sort((a,b)=>b[1].length-a[1].length)
  const negative=m.frozen.filter(b=>b.audit?.root_net_delta!=null&&b.audit.root_net_delta<0).length
  const interval=comparison?.bonferroni_99pct_bp
  return <>
    <div className="ar-outcome">
      <small>{singleReport?'搜索判定 · 单因子 Top20 净收益与单式 RankIC':'原研究判定 · 趋势合成 Top20 净收益与两类 IC'}</small>
      <h3>{resultTitle(s,m)}</h3>
      {diversity?.novelty&&<div className="ar-claim">
        <strong>伪创新检查 · 初筛通过 {diversity.novelty.screened} 个，最终保留 {diversity.novelty.reasons.development_thresholds_met||0} 个</strong>
        <p>重复暴露淘汰 {diversity.novelty.reasons.duplicate_exposure||0} 个，成分增量不足淘汰 {diversity.novelty.reasons.component_not_beaten||0} 个，
          {diversity.novelty.revisions&&<>暴露与残差检查淘汰 {(diversity.novelty.reasons.style_replica||0)+(diversity.novelty.reasons.nonpositive_residual||0)} 个，</>}
          证据不足暂缓 {(diversity.novelty.reasons.novelty_inconclusive||0)+(diversity.novelty.reasons.exposure_coverage||0)+(diversity.novelty.reasons.residual_uncertain||0)} 个。</p>
        {diversity.novelty.revisions&&<details><summary>从反例生成的时序假说 · {Object.keys(diversity.novelty.revisions).length} 次</summary>
          {Object.entries(diversity.novelty.revisions).map(([id,r])=><p key={id}>
            <button onClick={()=>jump(r.source.split('/')[0],r.source)}>{r.source} · 原反例</button> → <button onClick={()=>jump(id.split('/')[0],id)}>{id} · {r.recipe.endsWith(':prior')?'五日前状态':'五日变化'} · {status[r.status]}</button>
          </p>)}
        </details>}
        <p>开发期附加 {diversity.novelty.component_tests} 项成分比较。本轮不再主动生成 {diversity.novelty.deferred.length} 种未达标的交互。点击候选查看逐项证据。</p>
        {s.rows.filter(r=>r.decision?.novelty).map(r=><button key={r.id} onClick={()=>jump(r.id.split('/')[0],r.id)}>
          {r.id} · {status[r.decision!.status]} <ArrowRight size={12}/></button>)}
      </div>}
      {diversity?.mechanism_counts&&<div className="ar-claim">
        {diversity.routing&&<section><h4>预算用在了哪里</h4>
          <p>研报按股票和报告编号去重，披露当日不计，首次覆盖前留空。扩展假说须在加费与延迟成交时分别超过预设的简化解释。</p>
          <div className="ar-table"><table><thead><tr><th>提案来源</th><th>尝试</th><th>持仓可区分</th><th>保留且可区分的机制</th></tr></thead>
          <tbody>{Object.entries(diversity.routing).map(([key,row])=><tr key={key}><td>{({edit:'参数修改',source:'扩展信息',classic:'原有假说',interaction:'交互假说'} as Record<string,string>)[key]||key}</td><td>{row.attempts}</td><td>{row.separated}</td><td>{row.mechanisms}</td></tr>)}</tbody></table></div>
          <small>按实际修改归类。同一机制跨来源可能重复，表内保留数尚未经过冻结后的暴露复核。</small>
        </section>}
        {diversity.interactions!=null&&<p>自主提出 {diversity.interactions} 种交互假说，含后续参数调整共 {diversity.interaction_trials} 次。分组证据来自父式，不能证明新假说有效。</p>}
        <strong>已尝试 {Object.keys(diversity.mechanism_counts).filter(k=>diversity.mechanism_names?.[k]).length} 种新增经济假说</strong>
        <p>通过开发筛选且未见高度相似近邻的候选覆盖 {new Set(Object.values(diversity.mechanism_candidates||{})).size} 种机制，含原有基础机制。改变窗口仍计为同一机制。此处只展示开发筛选，尚需另行验证跨股票表现。</p>
        <div className="ar-table"><table><thead><tr><th>经济机制</th><th>尝试次数</th><th>待验证候选</th></tr></thead>
        <tbody>{Object.entries(diversity.mechanism_counts).map(([key,n])=>{
          const first=s.rows.find(r=>r.mechanism===key)
          const picked=Object.entries(diversity.mechanism_candidates||{}).filter(([,k])=>k===key)
          const name=first?.mechanism_name||diversity.mechanism_names?.[key]||families[key.slice(5)]||key
          return <tr key={key}><td>{first?<button onClick={()=>jump(first.id.split('/')[0],first.id)}>{name} <ArrowRight size={12}/></button>:name}</td>
            <td>{n}</td><td>{picked.length?picked.map(([id])=><button key={id} onClick={()=>jump(id.split('/')[0],id)}>{id}</button>):'—'}</td></tr>
        })}</tbody></table></div>
      </div>}
      {y&&diversity?.qualified&&<div className="ar-claim">
        <strong>每 100 次预算得到 {(100*diversity.qualified.length/y.assigned).toFixed(2)} 个待验证候选</strong>
        <p>共 {diversity.qualified.length} 个通过开发筛选且未发现高度相似近邻。尝试修正 {diversity.repairs} 次，其中 {diversity.repair_kept} 次通过开发筛选，{diversity.repair_qualified?.length} 个进入待验证清单。</p>
        {diversity.qualified.map(id=><button key={id} onClick={()=>jump(id.split('/')[0],id)}>
          {id} · {diversity.repair_qualified?.includes(id)?'修正后保留':'直接保留'} <ArrowRight size={12}/></button>)}
        <small>开发筛选包含中间版本。只有分支冻结版本进入历史复核。</small>
      </div>}
      {diversity&&<div className="ar-claim">
        <strong>{diversity.separated} 个候选未发现高度相似近邻</strong>
        {y&&y.assigned>0&&<p>每 100 次预算有 {(100*diversity.separated/y.assigned).toFixed(2)} 个候选未发现高度相似近邻。
          {diversity.retained_separated!=null&&<>本批未发现近邻且通过开发筛选的有 {diversity.retained_separated} 个。</>}</p>}
        <p>{diversity.close} 个有高度相似近邻，{diversity.unknown} 个比较证据不足。按开发期共同调仓日 Top20 目标股票的平均重合度判断，阈值为 90%。</p>
        <details><summary>{s.redistribution?'动态分配':'固定分配'} · 查看各分支研究产出</summary>
          <div className="ar-table"><table><thead><tr><th>分支</th><th>平均预算</th><th>实际尝试</th><th>未见高度相似近邻</th></tr></thead>
          <tbody>{Object.entries(diversity.allocations).map(([t,n])=><tr key={t}>
            <td><button onClick={()=>jump(t)}>{label(t,names)}</button></td><td>{s.budget}</td><td>{n}</td><td>{diversity.separated_by_task[t]||0}</td>
          </tr>)}</tbody></table></div>
          {diversity.blocks.map(b=><p key={b.after}>已用 {b.after} 次时，{label(b.task,names)} 获得 5 次，分配前 {b.separated} / {b.spent} 个候选未发现高度相似近邻。</p>)}
        </details>
      </div>}
      {y&&<div className="ar-claim">
        <strong>每 100 次预算产出 {y.per_100.toFixed(2)} 个可复核的不同候选</strong>
        <p>{s.deduplicate==='task'?'分支内去重对照':'跨种子去重'} · 分配 {y.assigned} 次，回测 {y.evaluated} 次，
          证据不足 {y.insufficient} 次，重复公式 {y.duplicate_formula} 次，目标持仓路径重复 {y.duplicate_targets} 次。</p>
        <p>计入 {y.unique} 个，其中模型选择 {y.sources.model.unique||0} 个，计划内规则 {y.sources.rule.unique||0} 个，备用规则 {y.sources.reserve.unique||0} 个。</p>
        <small>按开发期逐次调仓的目标股票集合精确去重。包含证据充分但未达保留门槛的候选。</small>
      </div>}
      {s.verified&&m.changed>0&&negative===m.changed&&m.rejected===m.changed&&<p>
        选用修改版的 {m.changed} 个分支在复核期都低于同期基线，未达到每五日净增量至少 5 bp 的要求。
      </p>}
      {s.verified&&representative&&m.distinct===1&&<p>
        {families[representative.task.split('-')[0]]} · {editText(representative.row)}{representative.audit?.root_net_delta!=null&&
          '，复核期每五日平均净收益较基线增加 '+fmt(representative.audit.root_net_delta,true)}。
        <button onClick={()=>jump(representative.task,representative.row?.id)}>查看通过的修改 <ArrowRight size={13}/></button>
      </p>}
      {s.verified&&methods.length>0&&<p>通过的方法为{methods.map(k=>k+' 组（'+names[k]+'）').join('、')}。
        {s.generator==='model'&&methods.every(k=>k==='A'||k==='B')&&'这些修改由规则生成，模型提案没有通过复核。'}</p>}
      {!s.verified&&!!m.attempts.length&&<p>已得到 {evaluated} 次回测判断。{!m.audited&&'尚无历史复核记录。'}</p>}
      {m.kept>0&&<p>开发期保留 {m.kept} 次，{retained.unknown?retained.unknown+' 次缺少完整公式，无法准确去重。':'去重后 '+retained.formulas.length+' 个公式。'}
        {!retained.unknown&&s.generator==='model'&&!s.productivity&&groups.some(a=>'CDEF'.includes(a))&&
          <>模型组保留 {retained.models} 个不同公式{groups.some(a=>'AB'.includes(a))&&'，其中 '+retained.shared+' 个也被规则组保留'}。</>}
      </p>}
      {s.verified&&comparison&&<p>真实诊断组 E 与打乱诊断组 F 相比，
        {comparison.low_coverage?.length?comparison.low_coverage.join('、')+' 组有效回执不足 90%，不报告组间收益差。':
          comparison.mean_bp==null?'共同周期 '+comparison.cycles+' 期，证据不足，无法判断哪组更好。':
          <>每期平均净收益相差 {comparison.mean_bp.toFixed(2)} bp（E − F）。
            {interval&&interval[0]<=0&&interval[1]>=0&&'99% 区间包含零，无法确认哪组更好。'}</>}
      </p>}
      <small>仅用于开发研究。历史复核不代表未来收益，候选未入池。{!s.verified&&'以下仅展示已写入的记录。'}</small>
    </div>
    {!!s.tasks.length&&<>
      <p className="ar-scope">从 5 日信号出发，每轮只改一项，{singleReport?'按单因子扣费净收益和单式 RankIC 选择下一轮父式。':'检验趋势组合扣费后收益能否提高，同时检查单式和合成 IC。'}
        本次覆盖{unique(0).map(f=>families[f]||f).join('、')}，种子 {unique(1).join('、')}，{groups.length===1?names[groups[0]]+'组':'A–F 六组对照'}，每个分支{s.redistribution?'平均':'最多'} {s.budget} 轮。</p>
      {!!edits.size&&<small>已回测的修改包括{[...edits].map(([k,n])=>(fields[k]||k)+' '+n+' 次').join('、')}。</small>}
      <div className="ar-flow">
        <div>探索 · {s.search?.join(' 至 ')||'日期未记录'}<strong>{m.attempts.length} / {total} 次尝试已结束</strong>
          收到 {evaluated} 次回测判断，失败 {m.failed.length} 次。<br/>保留 {m.kept} 次，拒绝 {m.discarded} 次，证据不足 {evaluated-m.kept-m.discarded} 次。</div>
        <div>按分支选定版本<strong>{m.frozen.length} / {s.tasks.length} 个分支已选定</strong>
          {m.frozen.length?'选用修改版 '+m.changed+' 个，沿用基线 '+(m.frozen.length-m.changed)+' 个。':'每个分支取最后保留的版本，没有保留则沿用基线。'}<br/>同一分支可以多次保留。</div>
        <div>历史复核 · {s.audit_dates?.join(' 至 ')||'日期未记录'}<strong>{m.audited} / {s.tasks.length} 个分支已复核</strong>
          {m.audited?'通过 '+m.passed.length+'，未通过 '+m.rejected+'，沿用基线 '+m.unchanged+'，证据不足 '+m.insufficient+'。':'冻结所有版本后，在另一段历史数据上与原始基线比较。'}</div>
      </div>
      <progress aria-label="候选完成进度" max={total-saved||1} value={m.attempts.length}/>
      {!!closed.length&&<div className="ar-claim">
        <strong>{closed.length} 个分支提前停止 · {saved} 轮未使用</strong>
        {closed.map(([task,item])=><div key={task}>
          <button type="button" onClick={()=>jump(task)}>{label(task,names)} · 已用 {item.spent} / {s.budget} 轮</button>
          <span>{item.stop_label}</span>
        </div>)}
      </div>}
      {!!retained.formulas.length&&<details className="ar-retained" open={s.verified&&retained.formulas.length<=5}>
        <summary>保留公式对照 · 探索与历史复核</summary>
        <small>每行一个公式，净增量为每五日平均净收益与同期基线的差。点击组别、种子和轮次查看当时的依据。</small>
        <div className="ar-table"><table><thead><tr><th>因子与修改示例</th><th>探索{singleReport?'单式':'组合'}净增量</th><th>复核{singleReport?'单式':'组合'}净增量</th><th>复核去向</th><th>保留来源 · 组别 / 种子 / 轮次</th></tr></thead>
          <tbody>{retained.formulas.map(items=>{
            const sample=items[0], code=sample.code
            if(!code)return null
            const selected=items.filter(r=>s.selected[r.id.split('/')[0]]?.candidate===r.id)
            const results=selected.map(r=>s.selected[r.id.split('/')[0]].audit)
            return <tr key={sample.id}>
              <td>{families[sample.id.split('-')[0]]} · {editText(sample)}
                <small>{code.expression} · 条件 {terms[code.condition]||code.condition} · {terms[code.curve]||code.curve}</small>
              </td>
              <td>{deltas(items.map(r=>r.decision?.root_net_delta))}</td>
              <td>{deltas(results.map(d=>d?.root_net_delta))}</td>
              <td>{selected.length?[...new Set(results.map(d=>d?auditStatus[d.status]:'暂无复核记录'))].join('、'):
                m.frozen.length===s.tasks.length?'后续轮次已替换':'尚未选定'}</td>
              <td>{items.map(r=>{
                const [task,n]=r.id.split('/'),[,seed,a]=task.split('-')
                return <button key={r.id} onClick={()=>jump(task,r.id)} title={label(task,names)}>{a} / {seed} / 第 {n} 轮 <ArrowRight size={12}/></button>
              })}</td>
            </tr>
          })}</tbody>
        </table></div>
      </details>}
      {!!failures.length&&<details className="ar-issues"><summary>失败 {m.failed.length} 次，其中{failures[0][0]} {failures[0][1].length} 次 · 查看原因</summary>
        {failures.map(([why,items])=><button key={why} onClick={()=>jump(items[0].id.split('/')[0],items[0].id)}>
          {why}（{items.length} 次） · 查看首例 <ArrowRight size={13}/></button>)}
      </details>}
      <details className="ar-method"><summary>判定规则、数据与模型用量</summary>
        <p>一个因子家族、一个随机种子和一种方法组成一个分支。按表达式、条件、修饰项和强度变换去重，重复通过不代表多次独立发现。{groups.length>1&&s.generator==='model'&&'A、B 组使用规则，C 至 F 组可请求模型提案。'}</p>
        <p>CSMAR 子集，前 20 等权，买入和卖出成本分别为 3 和 13 bp。1 bp 等于 0.01 个百分点。净增量是共同周期内每五日的平均净收益差。</p>
        <p>开发期相对基线和父版均需提高至少 5 bp。{singleReport?'单式 RankIC':'单式与合成 IC'}（信号排序与后续收益的相关性）须为正，下降不超过 0.0025。配对至少 40 期且覆盖 80%，IC 日期须对齐。复核只与基线比。</p>
        <p>模型请求 {s.usage.sent} 次，身份匹配 {s.usage.matched} 次，失败或不匹配 {s.usage.failed} 次。{s.usage.known?'已知用量 '+s.usage.tokens.toLocaleString()+' tokens，来自 '+s.usage.known+' 条回执。':'暂无用量记录。'}</p>
      </details>
    </>}
    {!!m.attempts.length&&<div className="ar-results">
      <div className="ar-flex"><h2>分支结果</h2><select aria-label="筛选分支结果" value={choice} onChange={e=>setFilter(e.target.value)}>
        {options.map(([key,name,items])=><option key={key} value={key}>{name}（{items.length}）</option>)}
      </select></div>
      <small>点击分支查看逐轮依据。选定前显示最近结束的一轮，两期{singleReport?'单式':'组合'}净增量都与各自同期基线比较。</small>
      {visible.length?<div className="ar-table"><table><thead><tr><th>因子 · 种子 · 方法</th><th>已完成 / 失败</th><th>版本与修改</th><th>探索{singleReport?'单式':'组合'}净增量</th><th>复核{singleReport?'单式':'组合'}净增量</th><th>历史复核</th></tr></thead>
        <tbody>{visible.map(({task,selection,row,spent,failed,audit})=><tr key={task}>
          <td><button onClick={()=>jump(task,row?.id)}>{label(task,names)} <ArrowRight size={12}/></button></td>
          <td>{spent} / {failed}</td><td>{row?<>{selection?'选定':'最近'}第 {row.id.split('/')[1]} 轮 · {editText(row)}</>:'—'}</td>
          <td>{fmt(row?.decision?.root_net_delta,true)}</td><td>{fmt(audit?.root_net_delta,true)}</td>
          <td className={audit?.status==='keep'?'ar-ok':''}>{audit?auditStatus[audit.status]:'暂无记录'}{audit&&['discard','insufficient'].includes(audit.status)&&' · '+reason(audit)}</td>
        </tr>)}</tbody></table></div>:<p>没有符合条件的分支。</p>}
    </div>}
  </>
}
function ExposureEvidence({data}:{data:Exposure}){
  const names:Record<string,string>={reversal5:'五日反转',trend60:'六十日趋势',relative_volume:'相对成交量',volume_dryup:'成交量降温',volatility:'波动率',liquidity:'成交金额代理'}
  return <div>
    <strong>剔除共同暴露后 · {reasons[data.reason]}</strong>
    <p>平均解释度 {data.r2==null?'—':(data.r2*100).toFixed(2)+'%'}，残差 RankIC {fmt(data.mean)}，有效 {data.paired} 期，要求至少 {data.required} 期。</p>
    {data.lower!=null&&<p>残差 RankIC 的 95% 区间 [{fmt(data.lower)}, {fmt(data.upper)}]。平均解释度达到 90% 时，区间下界也须为正。</p>}
    {data.correlations&&<p>各项平均秩相关　{Object.entries(data.correlations).map(([k,v])=>names[k]+' '+fmt(v)).join('　')}</p>}
  </div>
}

function NoveltyEvidence({data,title}:{data:Novelty,title:string}){
  const refs:Record<string,string>={static:'原静态交互',simpler:'简化解释',other_leg:'另一项输入',driver:'仅驱动信号',context:'仅市场条件',additive:'排名相加',unweighted:'去掉状态加权',weight:'仅权重信号'}
  const labels:Record<string,string>={below_minimum:'不足 5 bp',thin:'观测不足',stock_support_differs:'可比股票不同，证据不足',locked:'未退出',uncertain:'区间下界未过零',supported:'通过'}
  return <div className="ar-claim">
    <strong>{title} · 伪创新检查</strong>
    {data.exposure&&<ExposureEvidence data={data.exposure}/>}
    {Object.entries(data.nearest).map(([layer,peer])=><p key={layer}>{layer==='single'?'单式':'合成'}最接近 {peer.peer}，共同调仓日 Top20 平均重合 {(peer.overlap*100).toFixed(2)}%。</p>)}
    {data.incomplete&&<p>部分近邻的共同日期不足。</p>}
    {!!data.checks.length&&<>
      <p>买入和卖出费用分别为 13 和 23 bp，第五日收盘退出。每项五日净增量须达到 5 bp，区间下界大于零，双方期末均已退出。</p>
      <div style={{overflowX:'auto'}}><table><thead><tr><th>对照</th><th>开盘买入</th><th>净增量 bp</th><th>95% 区间</th><th>未退出</th><th>结论</th></tr></thead>
        <tbody>{data.checks.map(c=><tr key={c.ref+c.entry}>
          <td>{refs[c.ref]}</td><td>{c.entry===1?'次日':'第二日'}</td><td>{c.mean_bp?.toFixed(2)??'—'}</td>
          <td>{c.low_bp==null?'—':`[${c.low_bp.toFixed(2)}, ${c.high_bp?.toFixed(2)}]`}</td>
          <td>{c.locked??'—'}</td><td>{labels[c.reason]}{c.unmatched!=null&&`（${c.unmatched} 个股票日）`}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
  </div>
}

function HypothesisCheck({row,claim}:{row:Row,claim:Contract}){
  const edit=claim.change
  return <div className="ar-claim">
    <strong>{claim.version} · 修改前的证据与预期 · 提案校验通过</strong>
    {row.id.split('/')[0].endsWith('-F')&&<p className="ar-warn">负对照，诊断来自另一家族。</p>}
    <p>{claim.anomaly}</p>
    {Object.entries(claim.evidence).map(([key,v])=><div key={key}>
      <span>{measures[key]||key.replace(/^horizons\.(\d+)$/,'$1 日 IC')}</span>
      <span>{typeof v==='number'?fmt(v,key.endsWith('net_delta')):fmt(v.mean)+' · '+v.days+' 日'}</span>
    </div>)}
    <p>{fields[edit.field]}　{edit.before} → {edit.after}</p>
    <small>{claim.falsifier}</small>
    {row.test&&<strong>开发期回测{verdicts[row.test.status]}　较根式 {fmt(row.test.root,true)}　较父式 {fmt(row.test.parent,true)}</strong>}
  </div>
}
function FactorDetail({row,rows,names,single}:{single:boolean,row:Row,rows:Row[],names:Record<string,string>}){
  const parent=rows.find(r=>r.id===row.parent)
  let ancestor=parent
  while(ancestor?.parent&&!ancestor.edit?.startsWith('window=')){
    const before=ancestor.parent
    const preceding=rows.slice(0,rows.indexOf(ancestor))
    ancestor=preceding.find(r=>r.id===before)
  }
  const from=ancestor?.edit?Number(ancestor.edit.split('=')[1]):5
  const to=row.edit?.startsWith('window=')?Number(row.edit.split('=')[1]):null
  const conflict=to!==null && (to>from?/^缩短.{0,12}窗口/:/^延长.{0,12}窗口/).test(row.hypothesis||'')
  const d=row.diagnostics, h=d?.horizons||{}, c=row.code
  const max=Math.max(.001,...Object.values(h).map(x=>Math.abs(x.mean||0)))
  return <div className="ar-detail">
    <div><h3>第 {row.id.split('/')[1]} 轮 · {row.edit?editText(row):row.id.endsWith('/0')?'初始因子':'未记录有效修改'}</h3>
      {row.origin&&<p>候选来源 · {{rule:'计划内规则',model:'模型选择预登记假说',reserve:'备用规则'}[row.origin]}
        {row.model_error&&' · 模型未采用（'+(reasons[row.model_error]||row.model_error)+'）'}</p>}
      <RoundEvidence row={row}/>
      {row.proposal_review&&<details><summary>本轮提案前三问</summary><ThreeQuestions review={row.proposal_review}/></details>}
      <p>{row.hypothesis ? '待检验假说　'+row.hypothesis : !row.id.endsWith('/0')?
        (row.decision?'未获得有效提案':'等待有效提案'):single?'五日原始信号独立排名':'五日原始信号与六十日趋势等权合成'}</p>
      {row.contract&&<HypothesisCheck row={row} claim={row.contract}/>}
      {!row.contract&&to!==null&&<p className={conflict?'ar-warn':''}>实际窗口　{from} 日 → {to} 日
        {conflict&&'　假说中的方向与执行记录不符，请以实际子式为准。'}</p>}
      {c&&<div className="ar-code">
        {[parent?.code,c].map((code,i)=>code&&<code key={i}><small>{i===0?'父式':parent?'实际子式':'初始表达式'}</small>
          {code.expression}<br/>条件 {code.condition} {code.modifier} · 变换 {code.curve}</code>)}
      </div>}
      {row.source&&<small>诊断来源　{label(row.source,names)}{row.contract?.source&&' · 第 '+row.contract.source.split('/')[1]+' 轮前'}</small>}
      <p>{reason(row.decision)}　{row.decision?.n_pairs!=null&&'配对 '+row.decision.n_pairs+' / '+row.decision.n_scheduled+' 期'}</p>
      {d?.trading&&<small>平均净收益 {fmt(d.trading.net,true)}　费用 {fmt(d.trading.mean_fee,true)}　买入受阻 {d.trading.blocked_entries} 次　退出缺失 {d.trading.missing_exits} 期</small>}
    </div>
    <div>{Object.keys(h).length?<><h3>{row.parent?'修改后':'基线'} · 预测期限与 RankIC</h3>
      {Object.entries(h).map(([day,x])=><div key={day} className="ar-ic"><span>{day} 日</span>
        <div><b style={{width:Math.abs(x.mean||0)/max*50+'%',...((x.mean||0)<0?{right:'50%',background:'var(--color-bad)'}:{left:'50%'})}}/></div>
        <span>{fmt(x.mean)}</span></div>)}
      <small>前半段 {fmt(d?.early?.mean)}　后半段 {fmt(d?.late?.mean)}</small>
      <small>高量组 {fmt(d?.groups?.relative_volume?.high.mean)}　低量组 {fmt(d?.groups?.relative_volume?.low.mean)}</small>
      </>:<p>本轮没有可展示的 RankIC 记录。</p>}
    </div>
  </div>
}

import {InquiryDesk} from './InquiryDesk'
import {CohortResearch} from './CohortResearch'

export default function AutoResearch(){
  const [catalog,setCatalog]=useState<Catalog & {cohorts?:string[]}>({ids:[],active:null,provider:null})
  const {studyId,selectStudy}=useWorkspace()
  const [study,setStudy]=useState<Study>()
  const [observation,setObservation]=useState<Observation>()
  const [readError,setReadError]=useState('')
  const topicId=studyId?.startsWith('autoresearch_v2_topic_')?studyId:''
  const cohortId=studyId?.startsWith('autoresearch_v2_cohort_')?studyId:''
  const runId=topicId||cohortId?'':studyId||''
  const [tab,setTab]=useState<'topic'|'legacy'|'increment'|'cohort'>(cohortId?'cohort':runId?'legacy':'topic')
  const inquiry=tab==='topic', increment=tab==='increment', cohort=tab==='cohort'
  useEffect(()=>{if(studyId)setTab(topicId?'topic':cohortId?'cohort':'legacy')},[studyId,topicId,cohortId])
  const [task,setTask]=useState(''), [round,setRound]=useState('')
  const trail=useRef<HTMLElement>(null)
  const [loaded,setLoaded]=useState(false)
  const [configOpen,setConfigOpen]=useState(false)
  function jump(branch:string,id=''){
    setTask(branch);setRound(id)
    trail.current?.focus({preventScroll:true})
    trail.current?.scrollIntoView({block:'start'})
  }
  const [proposalModel,setProposalModel]=useState('')
  const [bench,setBench]=useState(false), [provider,setProvider]=useState('')
  const [paired,setPaired]=useState(false)
  const [efficient,setEfficient]=useState(false)
  const [diverse,setDiverse]=useState(false)
  const [quality,setQuality]=useState(false)
  const [singleMode,setSingleMode]=useState(false)
  const [sourceMode,setSourceMode]=useState('')
  const [reconstruct,setReconstruct]=useState(false)
  const [falsify,setFalsify]=useState(false)
  const [compose,setCompose]=useState(false)
  const [mechanisms,setMechanisms]=useState(false)
  const [chosen,setChosen]=useState(['reversal']), [seeds,setSeeds]=useState([17]), [budget,setBudget]=useState(5)
  const [busy,setBusy]=useState(false), [error,setError]=useState(''), [reload,setReload]=useState(0)
  useEffect(()=>{
    let disposed=false, timer:number
    async function poll(){
      try{
        const list=await request<Catalog>()
        if(disposed)return
        setCatalog(list)
        setLoaded(true)
        if(runId && !list.ids.includes(runId) && runId!==list.active){
          setStudy(undefined)
          throw Error('未找到指定研究，请检查编号或重新选择。')
        }
        if(inquiry||cohort){
          setReadError('')
          timer=window.setTimeout(poll,list.active?2300:15000)
          return
        }
        const id=runId||list.ids[0]
        let delay=list.active?2800:20000
        if(id){
          const detail=await request<Study>('/'+encodeURIComponent(id))
          if(disposed)return
          if(detail.id!==id)throw Error('返回的研究编号与所选记录不符。')
          detail.layers=await loadLayers(detail)
          if(disposed)return
          setStudy(detail)
          const read=new Date().toLocaleTimeString('zh-CN',{hour12:false})
          setObservation(previous=>observeStudy(detail,read,previous))
          if(!list.active&&!detail.verified&&detail.state==='unconfirmed')delay=8000
        }else setStudy(undefined)
        setReadError('')
        if(!disposed)timer=window.setTimeout(poll,delay)
      }catch(e){if(!disposed){setReadError(String(e));timer=window.setTimeout(poll,12000)}}
    }
    void poll()
    return ()=>{disposed=true;window.clearTimeout(timer)}
  },[runId,reload,inquiry,cohort])
  const s=runId && study?.id!==runId ? undefined : study, running=s?.state==='running', n=chosen.length*seeds.length*budget
  const modelRounds=3*Math.floor(budget/5)+Math.ceil((budget%5)/2)
  const calls=provider?(efficient?chosen.length*seeds.length*modelRounds:n*(bench?4:1)):0
  const singleResult=s?.contract_version==='v2.13'
  const mode=sourceMode?sourceMode:reconstruct?'reconstruct_v216':falsify?'falsify_v215':compose?'compose_v214':singleMode?'single_v213':mechanisms?'mechanisms_v212':quality?'quality_v211':diverse?'diverse_v210':efficient?'efficient_v29':paired?'paired_v28':bench?'benchmark':'search'
  const v28=s?.contract_version==='v2.8', names=singleResult?{...arms,E:'单因子优先搜索'}:s?.contract_version==='v2.18'?{...arms,E:'信息扩展与自适应预算'}:s?.contract_version==='v2.17'?{...arms,E:'固定预算信息扩展'}:s?.contract_version==='v2.16'?{...arms,E:'反例驱动重构'}:s?.contract_version==='v2.15'?{...arms,E:'经济假说证伪'}:s?.contract_version==='v2.14'?{...arms,E:'自主组合经济假说'}:s?.contract_version==='v2.12'?{...arms,E:'经济假说搜索'}:v28?pairedArms:s?.contract_version==='v2.11'?{...arms,E:'质量优先搜索'}:s?.contract_version==='v2.10'?{...arms,E:'持仓多样性搜索'}:s?.contract_version==='v2.9'?{...arms,E:'高效搜索'}:arms
  const lastTask=s?.rows.at(-1)?.id.split('/')[0]
  const example=s?.verified?s.tasks.find(t=>s.selected[t]?.audit?.status==='keep')||s.tasks.find(t=>s.selected[t]?.candidate&&!s.selected[t].candidate.endsWith('/0')):lastTask
  const selected=s?.tasks.includes(task)?task:example||s?.tasks[0]||''
  const rows=s?.rows.filter(r=>r.id.startsWith(selected+'/'))||[]
  const current=rows.find(r=>r.id===(round||s?.selected[selected]?.candidate))||rows.at(-1)
  const frozen=s?.selected[selected]
  const neighbor=current&&s?.productivity?.diversity?.nearest[current.id]
  function select(id:string){selectStudy(id||null);setStudy(undefined);setRound('');setTask('');setError('');setReadError('');setReload(x=>x+1)}
  async function submit(stop=false){
    setBusy(true);setError('')
    try{
      const job=stop?await request<{id:string}>('/cancel',{id:s?.id}):await request<{id:string}>('',{
        mode,families:chosen,seeds,budget,provider:provider||null,model:provider?proposalModel||undefined:undefined})
      select(job.id)
      setConfigOpen(false)
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <div className="ar">
    <header><div><h1><FlaskConical size={24}/>自主研究</h1>
      <p>{cohort?'比较同一假说在不同股票组的表现，追踪反例、预算和冻结后的验证。':inquiry?'从可核对的观察提出假说，再用另一段行情检验。':increment?'把新想法和固定的反转规则放在一起比较，看看多提供了什么信息。':'从一条选股规则开始，每轮只改一处，再用历史行情检查效果。'}</p></div>
      {!inquiry&&!increment&&!cohort&&<div className="ar-flex rg-actions">
      <select aria-label="历史研究" value={runId||s?.id||''} onChange={e=>select(e.target.value)}>
        {runId && !catalog.ids.includes(runId) && <option value={runId}>{runId}</option>}
        {!catalog.ids.length&&<option value="">{loaded?'尚无研究':'正在读取研究…'}</option>}
        {catalog.ids.map(id=><option value={id} key={id}>{id===catalog.active?'运行中 · ':''}{id.replace('autoresearch_v2_','')}</option>)}
      </select>
      <button className="ar-start" aria-expanded={configOpen||loaded&&!catalog.ids.length} aria-controls="ar-create" onClick={()=>setConfigOpen(!configOpen)} disabled={loaded&&!catalog.ids.length}>{configOpen?'收起配置':'新建研究'}</button>
      </div>}
    </header>
    <div className="rg-modes" role="group" aria-label="选择研究任务">
      <button aria-pressed={inquiry} onClick={()=>{setTab('topic');if(runId||cohortId)select('')}}>按课题研究</button>
      <button aria-pressed={cohort} onClick={()=>{setTab('cohort');if(topicId||runId)select('')}}>跨股票检验</button>
      <button aria-pressed={tab==='legacy'} onClick={()=>{setTab('legacy');if(topicId||cohortId)select('')}}>旧版逐轮搜索</button>
      <button aria-pressed={increment} onClick={()=>{setTab('increment');if(studyId)select('')}}>检验新因子有没有用</button>
    </div>
    {inquiry&&<InquiryDesk catalog={catalog} runId={topicId} ready={loaded} readError={readError}
      request={request} select={select} refresh={()=>setReload(x=>x+1)}/>}
    {increment&&<MiningWorkbench/>}
    {cohort&&<>{readError&&<p role="alert">{readError}</p>}<CohortResearch ids={catalog.cohorts||[]} active={catalog.active} runId={cohortId}
      request={request} select={select} refresh={()=>setReload(x=>x+1)}/></>}
    {!inquiry&&!increment&&!cohort&&<div className="rg-main">
    <section id="ar-create" hidden={!configOpen&&(!loaded||!!catalog.ids.length)}>
      <div className="ar-flex ar-config-title"><h2>新建研究</h2><small>以下配置仅影响新任务，运行中的协议已锁定。</small></div>
      <p className="rg-tip">第一次使用可以保留默认设置。离线规则会按预设方法尝试修改，不调用模型。先选一个研究方向，再决定最多试几轮。</p>
      <div className="ar-config">
        <label>研究方式<select value={mode} onChange={e=>{
          const standalone=e.target.value==='single_v213'
          setSingleMode(standalone)
          if(standalone){setBudget(5);setProvider('')}
          const q=e.target.value==='quality_v211'
          setQuality(q)
          const rebuilding=e.target.value==='reconstruct_v216'
          setReconstruct(rebuilding)
          const expansion=['sources_v217','adaptive_v218'].includes(e.target.value)
          setSourceMode(expansion?e.target.value:'')
          const guard=expansion||rebuilding||e.target.value==='falsify_v215'
          setFalsify(guard)
          const composeMode=guard||e.target.value==='compose_v214'
          setCompose(composeMode)
          const econ=composeMode||e.target.value==='mechanisms_v212'
          setMechanisms(econ)
          if(econ)setProvider('')
          const d=econ||q||e.target.value==='diverse_v210'
          setDiverse(d);if(d)setBudget(20)
          const efficientMode=d||e.target.value==='efficient_v29'
          const b=!standalone&&!efficientMode&&e.target.value!=='search', p=e.target.value==='paired_v28'
          setEfficient(efficientMode)
          setPaired(p);if(p)setBudget(5)
          setBench(b);setChosen(b||efficientMode?Object.keys(families):['reversal']);setSeeds(b||efficientMode?[17,29]:[17])
        }}><option value="search">自主搜索 · E 组</option>
          {catalog.single_v213&&<option value="single_v213">V2.13 单因子优先搜索</option>}<option value="benchmark">六组等预算对照</option>
          {catalog.paired_v28&&<option value="paired_v28">V2.8 配对探索</option>}
          {catalog.efficient_v29&&<option value="efficient_v29">V2.9 高效搜索</option>}
          {catalog.diverse_v210&&<option value="diverse_v210">V2.10 持仓多样性搜索</option>}
          {catalog.quality_v211&&<option value="quality_v211">V2.11 质量优先搜索（实验）</option>}
          {catalog.mechanisms_v212&&<option value="mechanisms_v212">V2.12 经济假说搜索</option>}
          {catalog.compose_v214&&<option value="compose_v214">V2.14 自主组合经济假说</option>}
          {catalog.falsify_v215&&<option value="falsify_v215">V2.15 自主组合与证伪</option>}
          {catalog.reconstruct_v216&&<option value="reconstruct_v216">V2.16 反例驱动重构与暴露检查</option>}
          {catalog.sources_v217&&<option value="sources_v217">V2.17 扩展信息 · 固定预算</option>}
          {catalog.adaptive_v218&&<option value="adaptive_v218">V2.18 扩展信息 · 自适应预算</option>}</select></label>
        <label>提案来源<select value={provider} disabled={mechanisms} onChange={e=>setProvider(e.target.value)}>
          <option value="">离线规则</option>{catalog.provider&&<option value={catalog.provider.fingerprint}>AI 模型</option>}</select></label>
        {provider&&!mechanisms&&<GenerationModelSelect label="提案模型" value={proposalModel} onChange={setProposalModel} disabled={busy||!!catalog.active}/>}
        {diverse?<label>每分支平均轮数<select value={budget} onChange={e=>setBudget(Number(e.target.value))}>{[10,15,20,25].map(v=><option key={v}>{v}</option>)}</select></label>:
          <label>每任务轮数<input disabled={paired} type="number" min="1" max="30" value={budget||''} onChange={e=>setBudget(Number(e.target.value))}/></label>}
        <label>随机起点（种子）<select value={seeds.join(',')} onChange={e=>{
          const next=e.target.value.split(',').map(Number)
          setSeeds(next)
          if(next.length===4&&budget>10)setBudget(10)
        }}><option value="17">17</option><option value="17,29">17、29</option>
          {efficient&&<><option value="43,71">43、71</option><option value="101,103,107,109">101、103、107、109</option>
            <option value="131,137">131、137</option><option value="151,157">151、157</option>
            <option value="173,179">173、179</option><option value="181,191">181、191</option>
            <option value="193,197">193、197</option><option value="199,211">199、211</option>
            <option value="223,227">223、227</option><option value="229,233">229、233</option>
            {catalog.sources_v217&&<><option value="239,241">239、241</option><option value="251,257">251、257</option></>}</>}
        </select></label>
      </div>
      <p className="rg-help">每个方向和随机起点会分别试验。增加起点可以观察换个起点后结论是否一致，也会增加计算量。</p>
      <ResearchDesk families={chosen} benchmark={bench}/>
      <div className="ar-flex rg-submit"><div className="ar-flags">{Object.entries(families).map(([key,name])=>
        <label key={key}><input type="checkbox" checked={chosen.includes(key)} onChange={()=>setChosen(chosen.includes(key)?chosen.filter(f=>f!==key):[...chosen,key])}/>{name}</label>)}</div>
        <small>最多 {n*(bench?6:1)} 次尝试 · 最多 {calls} 次模型请求</small>
        <button className="ar-start" disabled={busy||!!catalog.active||!Number.isInteger(budget)||budget<1||budget>30||chosen.length<(bench?2:1)||(efficient||singleMode)&&n>160||!!provider&&provider!==catalog.provider?.fingerprint} onClick={()=>submit()}>
          <Play size={14}/>{catalog.active?'研究进行中':provider?'启动模型研究':'启动离线研究'}</button>
      </div>
      <p>{chosen.map(k=>({reversal:'短期反转看跌后是否回升。',trend:'趋势动量看涨势能否持续。',volume:'成交量看交易活跃度的影响。',low_vol:'低波动看价格更平稳的股票是否占优。'} as Record<string,string>)[k]).join(' ')||'请至少选择一个研究方向。'}</p>
      {singleMode&&<p className="ar-claim">只用单因子 Top20 扣费增量和单式 RankIC 决定保留。达标版本成为下一轮父式，未达标时沿用此前的父式。所有分支锁定后再检查趋势组合和 Top50，两者不影响搜索。{n>160&&'本模式最多 160 次尝试。'}</p>}
      {compose&&<p>第 3 轮检验已有假说，第 5 轮根据父式的分组 IC 差异提出新的信号与市场条件组合。缺少分组证据时回到原有搜索。全程离线，按提案计数。</p>}
      {sourceMode&&<p>新增 16 条假说，使用日内高低价、成交金额和信号日前 90 个自然日的研报数量。研报取披露日和报告日中较晚者，两个日期都须可用。每五轮的第二轮优先检验新信息。{sourceMode==='adaptive_v218'?'首轮交互后，按每次尝试保留的可区分机制数分配后续交互机会，每五次至少留一次尝试交互。':'第五轮优先检验交互。'}复核数据不参与预算分配。</p>}
      {reconstruct&&<p>剔除六种常见量价暴露后检查残差信息。静态交互被淘汰时，可用下一轮检验五日前的市场状态或五日变化，仍占用一次提案预算。</p>}
      {falsify&&<p className="ar-claim">先排除单式或合成持仓近邻，再检查交互和状态加权能否超过各自成分。加费和延迟两种情景都须达标，未能判定时沿用父式。附加对照另计计算量。</p>}
      {mechanisms&&!compose&&<p>每个方向有 6 种新增假说。每五轮的第 3、5 轮优先尝试不同经济机制，其余轮次沿用持仓多样性搜索。全程使用离线规则。</p>}
      <details><summary>什么时候停止？怎样分配试验次数？</summary>
      {!bench&&!efficient&&<p>每个分支独立计数。连续 3 轮失败、3 轮证据不足、4 轮只改窗口且均被淘汰，或 5 轮评价均被淘汰时提前停止。未用轮次不转给其他分支。</p>}
      {bench&&chosen.length<2&&<p>打乱诊断至少需要两个因子家族。</p>}
      {paired&&<p>每五轮保留两轮窗口探索。C、D 比较提案格式，E、F 比较诊断来源。2022 年至 2023 年 8 月 7 日做历史复核。</p>}
      {diverse&&<p>每分支先分配 {budget-5} 轮，剩余预算每 5 轮分配一次，每分支最多 {budget+5} 轮。
        {quality?'每五轮最多两次修正，修正同样占用预算。现有离线对照尚未显示修正能增加待验证候选。':'优先给可选修改充足且持仓较少重复的分支。'}</p>}
      {efficient&&<p>固定总预算，跨种子去重。每五轮的第 2、4 轮使用本地规则。模型选择失败时按预登记规则补位，同一次尝试只回测一个候选。{n>160&&'总尝试数不能超过 160 次。'}</p>}
      </details>
      {provider&&<p className="ar-warn">将向所选模型发送表达式和开发期摘要，可能产生费用。每次请求输出上限为 2,048 tokens。</p>}
    </section>
    {(readError||error)&&<p role="alert">{error || readError} <button onClick={()=>select(runId)}>刷新任务</button></p>}
    {!s?<section>{readError?'暂时无法读取研究记录。':!loaded||catalog.ids.length?'正在读取研究记录…':'启动研究后，这里会显示逐轮假说、修改代码和回测结果。'}</section>:<>
      <section className="rg-overview">
        <div className="ar-flex rg-meta"><h2><Activity size={18}/>{runLabel(s)} · {s.model||(s.generator==='model'?'模型':s.tasks.length?'离线规则':'初始化')} {s.contract_version}</h2>
          <a className="text-brand" href={'?page=autoresearch&runId='+s.id}>本次研究链接</a>
          {s.verified&&<span className="ar-ok"><ShieldCheck size={15}/>账本通过核验</span>}
          {running&&s.stage!=='冻结后复核'&&<button disabled={busy} onClick={()=>submit(true)}><Square size={13}/>停止后续尝试</button>}
        </div>
        {observation?.id===s.id&&(!s.verified||readError)&&<small className="ar-observation">
          {readError?'读取失败，以下为上次记录':'最近读取'} {observation.read}
          {observation.changed&&' · 本页于 '+observation.changed+' 观察到新记录'}
          {observation.started>observation.completed&&' · '+(observation.started-observation.completed)+' 次尝试尚无结果'}
        </small>}
        {s.state==='failed'&&!s.verified&&s.stage!=='已中止'&&<p className="ar-warn">研究进程异常退出，退出码 {s.exit_code??'未记录'}。已保存的日志仍可查看。</p>}
        {s.state==='unconfirmed'&&<p className="ar-warn">尚无可核验的汇总，也没有明确的失败记录。外部任务可能仍在写入，页面会继续刷新。</p>}
        {!!s.exhausted?.length&&<p className="ar-warn">{s.exhausted.length} 个分支结束时仍无有效评价。账本核验仅检查记录一致性。</p>}
        {singleResult&&<div className="ar-claim"><strong>V2.13 · 单因子决定下一轮</strong>
          <p>保留与复核均按单因子 Top20 计算。只有同时胜过原版和父式、且单式 RankIC 达标的候选才能替换父式。组合适配与 Top50 在冻结后另评。</p></div>}
        {s.exposure_review&&('error' in s.exposure_review?<p className="ar-warn">冻结后暴露检查未通过核验。</p>:
          <div className="ar-claim"><strong>冻结后暴露检查 · {Object.values(s.exposure_review.rows).filter(e=>e.status==='keep').length} / {Object.keys(s.exposure_review.rows).length} 个候选进入复核清单</strong>
          <p>只使用开发期数据，不改变原有父式。点击候选查看残差信息。筛选用时 {s.exposure_review.cpu_seconds.toFixed(2)} CPU 秒。</p>
          {Object.entries(s.exposure_review.rows).map(([id,e])=><button key={id} onClick={()=>jump(id.split('/')[0],id)}>
            {id} · {status[e.status]} <ArrowRight size={12}/></button>)}</div>)}
        <ResearchGuide key={s.id} s={s} jump={jump} describe={t=>label(t,names)} edit={editText}/>
        <LayerPanel key={'layers-'+s.id} study={s} jump={jump} title={id=>families[id.split('-')[0]]+' · '+editText(s.rows.find(r=>r.id===id))}/>
      </section>
      {!!s.tasks.length&&<section ref={trail} tabIndex={-1} className="ar-trail">
        <div className="ar-flex"><h2>逐轮决策</h2><select aria-label="研究分支" value={selected} onChange={e=>{setTask(e.target.value);setRound('')}}>
          {s.tasks.map(t=><option key={t} value={t}>{label(t,names)}</option>)}</select></div>
        <p className="rg-help">每个分支是一条独立的研究路线。可切换分支，或按轮次查看一次修改的来龙去脉。</p>
        {current?.mechanism_name&&<div className="ar-claim"><strong>{current.mechanism_name}</strong><p>{current.prediction}</p></div>}
        {current&&<RoundGuide s={s} row={current} rows={rows} select={id=>{setTask(selected);setRound(id)}}
          edit={editText(current)} explain={reason(current.decision)}/>}
        {current?.counterexample&&<div className="ar-claim">
          <strong>反例驱动的改写 · {current.counterexample.recipe.endsWith(':prior')?'使用五日前状态':'检验五日变化'}</strong>
          <p>原交互被淘汰，原因是{reasons[current.counterexample.reason]||current.counterexample.reason}。本轮从保留的父式出发，原交互仅作比较。</p>
          <button onClick={()=>setRound(current.counterexample!.source)}>查看触发反例 {current.counterexample.source}</button>
        </div>}
        {current&&s.exposure_review&&'rows' in s.exposure_review&&s.exposure_review.rows[current.id]&&
          <div className="ar-claim"><p>冻结后独立筛查，沿用原搜索决定。</p><ExposureEvidence data={s.exposure_review.rows[current.id]}/></div>}
        {current?.decision?.novelty&&<NoveltyEvidence title="开发期" data={current.decision.novelty}/>}
        {current&&current.id===frozen?.candidate&&frozen.audit?.novelty&&(frozen.audit.novelty.exposure||!!frozen.audit.novelty.checks.length)&&
          <NoveltyEvidence title="冻结后历史复核" data={frozen.audit.novelty}/>}
        {!rows.length&&<p>本分支尚无逐轮记录。</p>}
        {singleResult&&current?.parent&&<p className="ar-claim">本轮从第 {current.parent.split('/')[1]} 轮出发。{!current.decision?'尚未判定。':current.decision.status==='keep'?'单因子达标，当前版本成为新的父式。':'本轮未替换父式。'}{frozen?.candidate===current.id&&' 本版已锁定，进入单因子历史复核。'}</p>}
        {current&&<RoundLayers layers={s.layers} id={current.id}/>}
        <details className="rg-raw"><summary>核对本轮公式、指标与修改依据</summary>
        {current&&<FactorDetail single={singleResult} row={current} rows={rows} names={names}/>}
        {frozen&&<div className="ar-frozen">选定第 {frozen.candidate.split('/')[1]} 轮 · {frozen.audit?
          '历史复核'+auditStatus[frozen.audit.status]+'　'+reason(frozen.audit)+(singleResult?'　单式较基线 ':'　组合较基线 ')+fmt(frozen.audit.root_net_delta,true)+(singleResult?'':'　合成 IC '+fmt(frozen.audit.composite_child_ic)):'暂无复核记录'}</div>}
        {!!current?.choices?.length&&<details><summary>本轮可选修改共 {current.choices.length} 项{current.option_id?'，选择第 '+current.option_id+' 项':''}</summary>
          <ol>{current.choices.map((k,i)=><li key={k}>{i+1} · {k}{current.option_id===i+1?' ✓':''}</li>)}</ol></details>}
        {current?.repair&&<div className="ar-claim">
          <strong>修正第 {current.parent?.split('/')[1]} 轮的{current.repair==='ic'?' IC 缺口':'净增量缺口'}</strong>
          <p>原候选仍为淘汰。修正后需同时通过根式、直接父式及当时保留版本的比较。</p>
          <button onClick={()=>setRound(current.incumbent!)}>查看当时保留版本 · 第 {current.incumbent?.split('/')[1]} 轮</button>
          {current.decision?.incumbent_check&&<p>相对保留版本净增量 {fmt(current.decision.incumbent_check.parent_net_delta,true)} · {reason(current.decision.incumbent_check)}</p>}
        </div>}
        {neighbor&&<button onClick={()=>jump(neighbor.peer.split('/')[0],neighbor.peer)}>最相似候选 {neighbor.peer} · 开发期平均持仓重合 {(neighbor.overlap*100).toFixed(1)}% <ArrowRight size={12}/></button>}
        </details>
        <details className="rg-raw"><summary>查看版本树和全部轮次对照</summary>
        {!!rows.length&&<IterationTree key={selected} current={current?.id??''} jump={setRound}
          summary={['已用 '+(frozen?.spent??rows.filter(r=>!r.id.endsWith('/0')).length)+' / '+(s.redistribution?(frozen?.spent??s.budget+5):s.budget)+' 轮',
            frozen?.stop_label, '点击版本更新上方的解释与数据。'].filter(Boolean).join(' · ')}
          nodes={rows.map(r=>({
            id:r.id,parent:r.parent,title:'第 '+r.id.split('/')[1]+' 轮 · '+editText(r),
            selected:frozen?.candidate===r.id,state:r.decision?status[r.decision.status]||r.decision.status:'等待结果',
            tone:r.decision?.status==='keep'?'good':r.decision?.status==='failed'?'warn':undefined,
            detail:[r.parent?'来自第 '+r.parent.split('/')[1]+' 轮':'初始版本',
              r.decision?.parent_net_delta!=null?(singleResult?'单式较父版净增量 ':'组合较父版净增量 ')+fmt(r.decision.parent_net_delta,true):'',
              r.diagnostics?.standalone?.mean!=null?'单式 IC '+fmt(r.diagnostics.standalone.mean):''].filter(Boolean).join(' · '),
            outcome:reason(r.decision),formula:r.code?.expression
          }))}/>}
        <div className="ar-table"><table><thead><tr><th>轮次 ← 父轮次</th><th>修改</th><th>单式 IC</th>{!singleResult&&<th>合成 IC</th>}<th>{singleResult?'单式':'组合'}较父版净增量</th><th>探索决定</th></tr></thead>
          <tbody>{rows.map(r=><tr key={r.id} data-selected={r===current} onClick={()=>setRound(r.id)}>
            <td><button onClick={()=>setRound(r.id)}>第 {r.id.split('/')[1]} 轮{r.parent?' ← '+r.parent.split('/')[1]:''}</button></td>
            <td>{editText(r)}</td><td>{fmt(r.diagnostics?.standalone?.mean)}</td>{!singleResult&&<td>{fmt(r.diagnostics?.composite?.mean)}</td>}
            <td>{fmt(r.decision?.parent_net_delta,true)}</td><td className={r.decision?.status==='keep'?'ar-ok':''}>{r.decision?status[r.decision.status]:running?'计算中':'未记录结果'}{frozen?.candidate===r.id&&' · 已选定'}</td>
          </tr>)}</tbody></table></div>
        </details>
      </section>}
      <details className="rg-report" key={'summary-'+s.id}>
        <summary>完整研究报告与分支对照</summary>
        <StudyReport key={s.id} s={s} jump={jump}/>
      {Object.keys(s.contrasts).length>0&&<section><h2>六组表现 · 历史复核</h2>
        <div className="ar-table"><table><thead><tr><th>方法</th><th>尝试</th><th>回测</th><th>保留</th><th>失败</th>{s.review&&<><th>去重</th><th>匹配 / 请求</th></>}<th>复核通过</th><th>E 减本组 · 配对净增量</th></tr></thead>
        <tbody>{Object.entries(s.arms).map(([key,a])=>{
          const c=comparisonFor(s,key)
          const audit=s.review?.arms[key]
          return <tr key={key}><td><button onClick={()=>jump(selected.slice(0,-1)+key)}>{key} · {names[key]} <ArrowRight size={12}/></button></td>
            <td>{a.attempts}</td><td>{a.attempts-a.failed}</td><td>{a.kept}</td><td>{a.failed}</td>
            {audit&&<><td>{audit.distinct}</td><td>{audit.sent?(audit.matched||0)+' / '+audit.sent:'—'}</td></>}
            <td>{a.historical_passes} / {a.tasks}</td>
            <td>{!c?'参照组':c.low_coverage?.length?c.low_coverage.join('、')+' 回执不足 90% · '+c.cycles+' 期':c.mean_bp==null?'证据不足 · '+c.cycles+' 期':c.mean_bp.toFixed(2)+' bp · 99% 区间 ['+c.bonferroni_99pct_bp?.map(x=>x.toFixed(2)).join(', ')+']'}</td></tr>
        })}</tbody></table></div>
        {s.review&&<p>去重后 {s.review.unique_children} 个子式，已核对 {s.review.diagnosis_checks} 条诊断来源。E、F 首轮共同有效的 {s.review.first_pairs} 对提案中，有 {s.review.changed} 对修改不同。</p>}
        <small>同式跨种子重复出现时，任务数不能代表独立发现数。组间比较至少需要 40 个共同周期及 80% 覆盖率。</small>
      </section>}
      </details>
    </>}
    </div>}
  </div>
}
