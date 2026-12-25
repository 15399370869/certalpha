import {useEffect,useState} from 'react'
import {ArrowRight, Play, ShieldCheck, Square} from 'lucide-react'
import './cohortResearch.css'

type RequestFn=<T>(path?:string,body?:object)=>Promise<T>
type Status='keep'|'discard'|'insufficient'
type Scenario={entry:number,extra_bp:number,locked:number,stale:number,blocked:number,mean_bp?:number,low_bp?:number,high_bp?:number,status:Status}
type Group={
  group:number,status:Status,reason:string,ic?:number,blend?:number,ordinary:string,
  costs:{gross_bp?:number,net_bp?:number,extra_fees_bp?:number,lower_bp?:number,upper_bp?:number,
    early_bp?:number,late_bp?:number,pairs:number,blocked:number,bad_exits:number},
  flags:string[],support?:{dates:number,names:number,exposures:number},
  style:{r2?:number,mean?:number,paired:number,reason:string,dominant?:string},
  structure:Record<string,{common:number,tv:number,gap?:number,within_gap?:number,signal:boolean|null}>,
  peers?:Record<string,{id:string,overlap:number}|null>,
  stress:{status:Status,scenarios:Scenario[]},controls:Record<string,{status:Status,scenarios?:Scenario[]}>
}
type Trial={id:string,route:string,name:string,driver:string,window:number,channel:string,expression:string,
  consensus:Status,prediction:string,groups:Group[],checks:Record<string,Group>,basis:string,
  prior:Record<string,{attempts:number,credit:number}>,
  trigger?:{source:string,stock_group:number,observation:string,failed_gate:string},
  retest?:{recovered:boolean,still_present:boolean},
  skipped:{match:string,candidate_id?:string,source?:string,evidence?:{group:number,reason:string}[]}[]}
type Arm={slots:number,initial:number,mechanisms:number,consensus:number,selected:string[],passed:string[]|null,history:string[]|null,
  per100:number|null,rebuilt:number,recovered:number,rebuilt_consistent:number,memory_blocks:number,event_counts:Record<string,number>,event_consistent:number}
type Panel={bucket:number,eligible:number,observations:Record<string,number>}
type Pair={seed:number,slots:number,changed_positions:number,added_formulas:number,before:number|null,after:number|null,delta:number|null}
type Contrast={reference:string,target:string,pairs:Pair[],improved:boolean|null}
type Route={slots:number,groups:number,supported:number,ordinary:number,passed:number,consensus:number,restored:number}
type Comparison={comparisons:Contrast[],versions:Record<string,{
  mechanisms:string[]|null,joint:string[]|null,pressure:string[]|null,
  memory_blocks:number,distinct_blocked:number,routes:Record<string,Route>}>}
export type CohortDetail={id:string,state:string,verified:boolean,progress?:number,total?:number,phase?:string,prior_use?:boolean,
  comparison?:Comparison,
  summary?:{settings:{development_only:boolean},arms:Record<string,Arm>,slots:number,opened:boolean,memory:{blocked:number}},
  panels?:Panel[],trials?:Record<string,Trial[]>}
type Props={ids:string[],active:string|null,runId:string,select:(id:string)=>void,request:RequestFn,refresh:()=>void}
const versions:Record<string,string>={'v2.19':'分组诊断','v2.20':'反例重构','v2.21':'一致性奖励','v2.22':'跨实验记忆','v2.23':'三类事件扩展'}
const sources:Record<string,string>={explore:'直接探索',rebuild:'反例重构',event:'事件假说'}
const status:Record<Status,string>={keep:'通过',discard:'淘汰',insufficient:'暂缓'}
const reasons:Record<string,string>={passed:'通过研究筛选',component:'未胜过简化对照',duplicate:'持仓重合达到 90%',net_gain_below_minimum:'净增量不足 5 bp',
  ic_guard_failed:'单式 IC 未达标',composite_ic_guard_failed:'合成 IC 未达标',style_replica:'复制常见风格',residual_uncertain:'残差不稳定',
  event_coverage:'事件覆盖不足',support_or_control:'对照或覆盖不足',exposure_coverage:'风格检验覆盖不足',nonpositive_residual:'残差 IC 非正',
  composite_too_few_common_observations:'合成配对不足',too_few_common_observations:'配对不足',composite_different_ic_dates:'合成 IC 日期不一致',
  different_ic_dates:'IC 日期不一致',residual_positive:'残差检验通过',development_thresholds_met:'常规通过'}
const labels:Record<string,string>={size:'市值',liquidity:'流动性',sector:'行业',coverage:'研报覆盖',driver:'原驱动',channel:'仅作用条件',additive:'两项相加',
  reversal5:'五日反转',trend60:'六十日趋势',relative_volume:'相对成交量',volume_dryup:'缩量',volatility:'波动率',
  equivalent_formula:'等价公式',same_development_ranks:'开发组排名一致',within_arm_rank_duplicate:'组内重复排名',
  guidance:'公司业绩预告',filing:'财报披露反应',revision:'机构盈利预期修正',rebuild:'反例重构',single:'单式',blend:'合成',
  replica:'风格复制',net_upper_below_gate:'区间上界低于 5 bp',negative_both_halves:'前后半段 IC 均为负',
  dominated_by_driver:'未胜过原驱动',dominated_by_channel:'未胜过作用条件',dominated_by_additive:'未胜过两项相加'}
const n=(v?:number|null,places=2)=>v==null?'—':v.toFixed(places)
const pct=(v?:number|null)=>v==null?'—':(100*v).toFixed(1)+'%'
const stateLabel:Record<string,string>={failed:'研究中断',running:'进行中',unconfirmed:'等待完整记录',cancelled:'已停止',stopping:'正在停止'}

function GroupEvidence({row}:{row:Group}){
  const c=row.costs
  const checks=[['家族根式',row.stress.scenarios] as const,...Object.entries(row.controls).map(([k,v])=>[labels[k],v.scenarios||[]] as const)]
  return <div className="cr-proof">
    <h3>第 {row.group} 组 · {status[row.status]} · {reasons[row.reason]||row.reason}</h3>
    <p>共同周期 {c.pairs} 个，毛增量 {n(c.gross_bp)} bp，费用增量 {n(c.extra_fees_bp)} bp，净增量 {n(c.net_bp)} bp。买入受阻 {c.blocked} 个仓位，退出信息不完整 {c.bad_exits} 期。</p>
    <p>前后半段分别为 {n(c.early_bp)} 和 {n(c.late_bp)} bp，五日净增量的 95% 区间为 [{n(c.lower_bp)}, {n(c.upper_bp)}] bp。</p>
    <p>六类共同风格解释度 {pct(row.style.r2)}，最相关的风格为 {labels[row.style.dominant||'']||'—'}，残差 RankIC {n(row.style.mean,4)}，{reasons[row.style.reason]||row.style.reason}。</p>
    {row.peers&&<p>前 20 只目标持仓与可比对象的最高重合度为{Object.entries(row.peers).map(([k,v])=>
      labels[k]+' '+pct(v?.overlap)+(v?'（'+v.id+'）':'')).join('、')}。</p>}
    {row.support&&<p>有效事件覆盖 {row.support.names} 只股票、{row.support.dates} 个调仓日，共 {row.support.exposures} 个股票与调仓日组合。</p>}
    {Object.keys(row.structure).length>0&&<div className="ar-table"><table><thead><tr><th>与第 1 组相比</th><th>构成差异</th><th>原 IC 落差</th><th>组内 IC 落差</th><th>结构依赖提示</th></tr></thead>
      <tbody>{Object.entries(row.structure).map(([k,a])=><tr key={k}><td>{labels[k]}</td><td>{pct(a.tv)}</td><td>{n(a.gap,4)}</td><td>{n(a.within_gap,4)}</td><td>{a.signal==null?'证据不足':a.signal?'有':'未见'}</td></tr>)}</tbody></table></div>}
    <div className="ar-table"><table><thead><tr><th>交易对照</th><th>买卖费率 bp</th><th>开盘买入</th><th>增量 bp</th><th>95% 区间</th><th>未退出</th><th>判定</th></tr></thead>
      <tbody>{checks.flatMap(([k,rows])=>rows.map(x=><tr key={k+x.extra_bp+x.entry}><td>{k}</td>
        <td>{3+x.extra_bp} / {13+x.extra_bp}</td><td>第 {x.entry} 日</td><td>{n(x.mean_bp)}</td><td>[{n(x.low_bp)}, {n(x.high_bp)}]</td>
        <td>{x.locked}</td><td>{status[x.status]}</td></tr>))}</tbody></table></div>
    <small>相对家族根式的额外交易压力检验为“{status[row.stress.status]}”，仅作诊断。重构及事件假说还须在两种加费情景中超过每项简化对照至少 5 bp，区间下界大于零，且期末已退出。</small>
  </div>
}

function TrialEvidence({t,jump}:{t:Trial,jump:(id:string)=>void}){
  const [focus,setFocus]=useState(t.trigger?String(t.trigger.stock_group):'1')
  const groups=[...t.groups.map(g=>[String(g.group),g] as const),...Object.entries(t.checks)]
  const current=groups.find(([k])=>k===focus)?.[1]||t.groups[0]
  return <>
    <div className="ar-flex"><h3>{t.name}</h3><small>{sources[t.route]} · {t.window} 日 · {t.id}</small></div>
    <p>{t.prediction}</p>
    <details><summary>基础驱动表达式与分配依据</summary>
      <code>{t.expression}</code>
      <p>{t.basis==='consensus'?'两个开发组通过得 1 分，三个通过得 2 分，同机制不同窗口只计最高分。':'仅第 1 组通过时得分，同机制不同窗口只计一次。'}保留固定探索轮次。</p>
      {Object.entries(t.prior).map(([k,r])=><p key={k}>{sources[k]}已尝试 {r.attempts} 次，累计 {r.credit} 分。</p>)}
    </details>
    {t.trigger&&<div className="cr-trigger">
      <p>来自第 {t.trigger.stock_group} 组的反例 · {t.trigger.observation}。原判定为{reasons[t.trigger.failed_gate]||t.trigger.failed_gate}，本次{t.retest?.recovered?'在该组通过':'仍未在该组通过'}。</p>
      <button onClick={()=>jump(t.trigger!.source)}>查看原假说 {t.trigger.source} <ArrowRight size={14}/></button></div>}
    {!!t.skipped.length&&<details><summary>本轮评估前跳过 {t.skipped.length} 项</summary>
      {t.skipped.map((v,i)=><p key={i}>{labels[v.match]}　{v.candidate_id}　{v.evidence?.map(x=>'第 '+x.group+' 组'+(labels[x.reason]||x.reason)).join('、')} {v.source?.slice(0,10)}</p>)}</details>}
    <div className="ar-table"><table><thead><tr><th>样本</th><th>五日净增量 bp</th><th>单式 IC</th><th>合成 IC</th><th>诊断提示</th><th>判定</th></tr></thead>
      <tbody>{groups.map(([k,g])=><tr key={k} className={focus===k?'cr-selected':''}><td><button onClick={()=>setFocus(k)}>
        {k==='later'?'后段复核':Number(k)>=15?'验证 '+k:'开发 '+k}</button></td><td>{n(g.costs.net_bp)}</td><td>{n(g.ic,4)}</td><td>{n(g.blend,4)}</td>
        <td>{g.flags.join('、')||'—'}</td><td>{status[g.status]}</td></tr>)}</tbody></table></div>
    <GroupEvidence row={current}/>
  </>
}

function PairedResults({data,version,choose}:{data:Comparison,version:string,choose:(key:string)=>void}){
  const current=data.versions[version]
  if(!current)return null
  const pairs=data.comparisons
  const total=pairs.at(-1)
  const decision=total?.improved==null?'':total.improved?'每个配对种子的双组通过数均有增加':'未能在每个配对种子上增加双组通过数'
  return <div className="cr-compare">
    {total&&decision&&<p><strong>{total.target} 对比 {total.reference}</strong>　{decision}。</p>}
    {current.mechanisms&&<p><strong>{version} 跨种子去重</strong>　双组通过 {current.mechanisms.length} 种机制，其中 {current.joint?.length} 种同时通过后段复核，{current.pressure?.length} 种在两个验证组均通过相对家族根式的额外交易压力检验。</p>}
    {!!pairs.length&&<details><summary>逐个种子核对预算与发现</summary>
      <p>按同一家族、同一位置对照。新增公式数按公式去重，换序不会产生新公式。双组通过数按经济机制去重。</p>
      <div className="ar-table"><table><thead><tr><th>对照</th><th>种子</th><th>各自名额</th><th>更换提案</th><th>新增公式</th><th>双组通过数</th></tr></thead>
      <tbody>{pairs.flatMap(c=>c.pairs.map(p=><tr key={c.reference+c.target+p.seed}><td>
        <button onClick={()=>choose(c.reference+'-'+p.seed)}>{c.reference}</button> → <button onClick={()=>choose(c.target+'-'+p.seed)}>{c.target}</button>
      </td><td>{p.seed}</td><td>{p.slots}</td><td>{p.changed_positions}</td><td>{p.added_formulas}</td><td>{p.delta==null?'未打开':p.before+' → '+p.after}</td></tr>))}</tbody></table></div>
    </details>}
    {!!Object.keys(current.routes).length&&<details><summary>{version} 的重构和事件检验</summary>
      <p>合并本版本各个种子的提案。每条提案分别检验三个开发组，常规通过后仍需检查风格、持仓重合与简化对照。最后一列按提案计数。</p>
      <div className="ar-table"><table><thead><tr><th>来源</th><th>提案</th><th>组次</th><th>事件覆盖达标</th><th>常规通过</th><th>全部筛选通过</th><th>跨组通过</th></tr></thead>
        <tbody>{Object.entries(current.routes).map(([k,r])=><tr key={k}><td>{labels[k]}</td>
          <td>{r.slots}</td><td>{r.groups}</td><td>{k==='rebuild'?'—':r.supported}</td><td>{r.ordinary}</td><td>{r.passed}</td><td>{r.consensus}</td></tr>)}</tbody></table></div>
      <small>本版本累计在回测前拦截了 {current.memory_blocks} 次历史反证，涉及 {current.distinct_blocked} 个不同的公式。拦截不占提案名额。</small>
    </details>}
  </div>
}

export function CohortResults({data}:{data:CohortDetail}){
  const [arm,setArm]=useState(''),[id,setId]=useState(''),[filter,setFilter]=useState('all')
  if(!data.summary||!data.trials||!data.verified)return null
  const s=data.summary
  const keys=Object.keys(s.arms)
  const active=keys.includes(arm)?arm:keys.at(-1)!
  const stats=s.arms[active]
  const trials=data.trials[active]
  const list=trials.filter(t=>filter==='all'||filter===t.route||(filter==='frozen'&&stats.selected.includes(t.id))
    ||(filter==='skipped'&&t.skipped.length))
  const trial=list.find(x=>x.id===id)||list.find(x=>stats.selected.includes(x.id))||list[0]
  const switches=(key:string)=>{setArm(key);setId('');setFilter('all')}
  return <>
    <section><div className="ar-flex"><h2><ShieldCheck size={18}/> 已核验 · {s.slots} 次研究提案</h2>
      <small>{s.opened?'候选冻结后已检查第 15、16 组与后段样本':'未打开验证组'} · {s.memory.blocked} 个既往反证</small></div>
      <p>先比较相同种子下的双组通过数。每个经济机制只冻结一个代表，换窗口不会重复增加发现数。</p>
      <div className="ar-table"><table><thead><tr><th>版本 · 种子</th><th>提案</th><th>不同机制</th><th>跨组通过</th><th>冻结</th><th>双组通过</th><th>后段通过</th><th>每百次双组发现</th></tr></thead>
        <tbody>{keys.map(k=>{const a=s.arms[k];return <tr className={k===active?'cr-selected':''} key={k}>
          <td><button onClick={()=>switches(k)}>{k} · {versions[k.split('-')[0]]}</button></td><td>{a.slots}</td><td>{a.mechanisms}</td><td>{a.consensus}</td>
          <td>{a.selected.length}</td><td>{a.passed?.length??'—'}</td><td>{a.history?.length??'—'}</td><td>{n(a.per100)}</td></tr>})}</tbody>
      </table></div>
      {data.comparison&&<PairedResults data={data.comparison} version={active.split('-')[0]} choose={switches}/>}
      <small>重复种子共享历史行情。{data.prior_use?'本工作区此前已经打开过这些验证组。':''}本研究没有独立前向验证或入池权限。</small>
      <details><summary>数据覆盖与时点</summary>
        {data.panels?.map(p=><p key={p.bucket}>第 {p.bucket} 组共 {p.eligible} 个合格股票日，行业 {p.observations.sector}，市值 {p.observations.market_cap}，业绩预告 {p.observations.guidance}，财报披露 {p.observations.filing}，可比盈利预期 {p.observations.revision}（含方向为零的记录）。</p>)}
        <p>事件在公开日期后的首个交易日使用。每股收益修正只比较同公司、同机构和相同年度的两次预测。财报使用实际披露日。</p></details>
    </section>
    <section><div className="ar-flex"><h2>{active} · 候选与反证</h2><label>筛选提案
      <select value={filter} onChange={e=>{setFilter(e.target.value);setId('')}}>
        <option value="all">全部</option><option value="frozen">已冻结</option><option value="rebuild">反例重构</option><option value="event">事件假说</option><option value="skipped">含跳过记录</option>
      </select></label></div>
      <p>重构 {stats.rebuilt} 次，其中 {stats.recovered} 次通过原失效组，{stats.rebuilt_consistent} 次达到跨组要求。记忆拦截 {stats.memory_blocks} 次。事件假说跨组通过 {stats.event_consistent} 次。</p>
      <div className="cr-list"><label>查看候选<select value={trial?.id||''} onChange={e=>setId(e.target.value)}>
        {list.map(t=><option key={t.id} value={t.id}>{t.id.split('-').at(-1)} · {t.name} · {t.window} 日 · {status[t.consensus]}{stats.passed?.includes(t.id)?' · 双组通过':''}</option>)}
      </select></label><small>符合筛选的有 {list.length} 项</small></div>
      {trial?<TrialEvidence key={trial.id} t={trial} jump={v=>{setFilter('all');setId(v)}}/>:<p>此组没有符合筛选条件的候选。</p>}
    </section>
  </>
}

export function CohortResearch({ids,active,runId,select,request,refresh}:Props){
  const [version,setVersion]=useState('v2.23'),[budget,setBudget]=useState(10),[pair,setPair]=useState('263,269')
  const [only,setOnly]=useState(true),[busy,setBusy]=useState(false),[error,setError]=useState('')
  const [data,setData]=useState<CohortDetail>()
  const target=runId||ids[0]
  const [reload,setReload]=useState(0)
  useEffect(()=>{
    let dropped=false,timer:number
    async function read(){
      if(!target)return
      try{
        const out=await request<CohortDetail>('/'+encodeURIComponent(target))
        if(dropped)return
        if(out.id!==target)throw Error('研究编号不一致')
        setData(out);setError('')
        if(['running','stopping','unconfirmed'].includes(out.state))timer=window.setTimeout(read,4500)
      }catch(e){if(!dropped){setError(String(e));setData(undefined)}}
    }
    void read()
    return ()=>{dropped=true;window.clearTimeout(timer)}
  },[target,active,reload,request])
  const shown=data?.id===target?data:null
  const seeds=pair.split(',').map(Number)
  const slots=budget*4*seeds.length*(version==='compare'?Object.keys(versions).length:1)
  async function submit(cancel=false){
    setBusy(true)
    try{
      const job=cancel?await request<{id:string}>('/cancel',{id:target}):await request<{id:string}>('',{mode:'cohort',version,seeds,budget,development_only:only})
      select(job.id);refresh();setError('');setReload(x=>x+1)
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <div className="cr">
    <section><div className="ar-flex"><h2>跨股票样本检验</h2>
      <label>历史实验<select value={target||''} onChange={e=>select(e.target.value)}>
        {target&&!ids.includes(target)&&<option value={target}>{target}</option>}
        {!ids.length&&!target&&<option value="">尚无实验</option>}
        {ids.map(k=><option key={k} value={k}>{k.replace('autoresearch_v2_cohort_','')}</option>)}</select></label></div>
      <div className="cr-flow"><div><strong>1　开发与诊断</strong>第 1、2、3 组，2019 至 2020 年</div>
        <div><strong>2　冻结候选</strong>至少两组通过，每种机制只留一个</div>
        <div><strong>3　独立股票检验</strong>第 15、16 组均须通过，再单列后段结果</div></div>
      <details open={!target}><summary>配置新实验</summary>
        <div className="ar-config">
          <label>研究版本<select value={version} onChange={e=>setVersion(e.target.value)}>{Object.entries(versions).map(([k,v])=><option key={k} value={k}>{k} · {v}</option>)}<option value="compare">五个版本等预算对照</option></select></label>
          <label>每家族提案数<select value={budget} onChange={e=>setBudget(Number(e.target.value))}>{[5,10,15,20].map(n=><option key={n}>{n}</option>)}</select></label>
          <label>种子<select value={pair} onChange={e=>setPair(e.target.value)}>{['263','263,269','277,281','283,293'].map(k=><option key={k}>{k}</option>)}</select></label>
        </div>
        <label className="cr-check"><input type="checkbox" checked={only} onChange={e=>setOnly(e.target.checked)}/>仅开发和积累失败记忆，保持验证组关闭</label>
        {version==='compare'&&<p>同一家族和种子使用相同预算，每版 {budget*4*seeds.length} 次提案。五个版本全部冻结后才可打开验证组。{seeds.length<2?'仅一个种子时不判定配对改善。':''}</p>}
        <div className="ar-flex"><p>4 个家族，共 {slots} 次提案，{slots*3} 次开发组评估。离线运行，无模型调用。</p>
          <button className="ar-start" disabled={!!active||busy} onClick={()=>submit()}><Play size={15}/>开始跨组研究</button></div>
        {!only&&<small>这次会在冻结后打开独立股票组。重复打开会削弱它作为新样本的证据价值。</small>}
      </details>
    </section>
    {!!error&&<p role="alert">{error} <button onClick={()=>setReload(x=>x+1)}>重试读取</button></p>}
    {target&&!shown&&!error&&<p role="status">正在核验研究记录…</p>}
    {shown&&!shown.verified&&<section><div className="ar-flex"><h2>{stateLabel[shown.state]} · {shown.phase}</h2>
      {shown.state==='running'&&<button disabled={busy} onClick={()=>submit(true)}><Square size={15}/>停止</button>}</div>
      <p>完成 {shown.progress} / {shown.total} 次提案。未完成核验时不显示发现数。</p></section>}
    {shown?.verified&&<CohortResults data={shown} key={shown.id}/>}
  </div>
}
