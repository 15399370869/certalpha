import { useState } from 'react'
import { Panel, PanelHead } from './ui'
import { NextHypotheses, type NextResearch } from './NextHypotheses'
import { SignalSimilarity, type Similarity } from './SignalSimilarity'

const routes = {llm:'大模型',random_dsl:'随机 DSL',template:'规则模板'}
type Route = keyof typeof routes
type Counts = {passed:number;unique:number;positive:number;failed:number}
type Metrics = Record<'rankic'|'icir'|'net'|'sharpe'|'drawdown'|'turnover', number|null>
type Bound = {mean:number;lower:number;upper:number;n:number;decision:string}
type Interval=Pick<Bound,'mean'|'lower'|'upper'>
type Increment = {next_step?:string} & ({run:string;status:'blocked';reason:string;signals?:Record<'residual'|'double_sort'|'prediction',Interval>} | {
  attribution?:{basis:string;gross:number;saved:number;net:number;cost_driven:boolean}|null
  audit?:{prediction:Bound;net:Bound;scope:Bound;total:Bound;substitute:Bound;residual:Bound;double_sort:Bound;decision:string;risk_ok:boolean;turnover_change:number;drawdown_change:number}
  run:string;status:'computed';arms:{baseline:Metrics;augmented:Metrics};delta:Metrics;min_common:number
  windows:{start:string;end:string;available:string;n:number;rankic:number|null}[]
  inference:{ci_lower?:number;ci_upper?:number;n:number}
})
export type Study = {id:string;error:string}|{
  id:string
  next_research?:NextResearch
  hypothesis_error?:string
  attempts:{route:Route;seed:number;ordinal:number;status:string;role?:string;hypothesis?:string;experiment_id?:string;expression?:string;screen_ic?:number;screen_icir?:number;family?:string;error?:string;reason?:string;failures?:string[];validation?:{rankic:number|null;n:number}}[]
  plan:{mode:string;budget:number;seeds:number[];costs:string;screen_start:string;screen_end:string;test_start:string;end:string;retry_of?:string;cash_warmup?:boolean
    web?:{hypothesis:string};allocations?:number[];increment_rules?:{min_bp:number;min_rankic:number}
    proposal_review?:{similarity?:Similarity}
    candidates:{name:string;run:string;direction_source:string;direction:number}[];pool:{id:string;expression:string}[]}
  summary:{routes:Record<Route,Counts&{attempts:number;seeds:(Counts&{seed:number})[]}>
    paired:Record<'random_dsl'|'template',{wins:number;losses:number;ties:number;mean:number}>}
  increments:Increment[];data:{workflow?:{industry:string;generation:{family:string;attempt:number;error?:string;seconds:number}[]};thresholds:{min_abs_rankic:number;min_icir:number;min_coverage:number}}
}
const fields: [keyof Metrics,string,boolean][] = [
  ['rankic','RankIC',false],['icir','ICIR',false],['net','累计净收益',true],
  ['sharpe','年化夏普',false],['drawdown','最大回撤幅度',true],['turnover','累计换手（倍）',false],
]
function fmt(v?:number|null, pct=false, delta=false) {
  if(v==null || !Number.isFinite(v)) return '—'
  return (delta && v>0?'+':'')+(pct?(100*v).toFixed(2)+(delta?' 个百分点':'%'):v.toFixed(4))
}
function IncrementTable({row}:{row:Increment}) {
  if(row.status==='blocked') return <p className="break-words text-warn">未完成 · {row.reason}</p>
  const w=row.windows
  const ci=row.inference
  return <>
    <div className="overflow-x-auto">
      <table className="w-full whitespace-nowrap text-right tabular-nums">
        <thead className="bg-panel2 text-muted"><tr>{['指标','原池','加入后','变化'].map(v=><th key={v} className="p-2 first:text-left">{v}</th>)}</tr></thead>
        <tbody>{fields.map(([k,label,pct])=><tr key={k} className="border-t border-line">
          <th className="p-2 text-left font-normal">{label}</th><td className="p-2">{fmt(row.arms.baseline[k],pct)}</td>
          <td className="p-2">{fmt(row.arms.augmented[k],pct)}</td><td className="p-2 font-medium">{fmt(row.delta[k],pct,true)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="text-xs text-muted">共同信号每日最少 {row.min_common} 只 · 回撤变化为正表示回撤加深。{ci.ci_lower != null ? `配对 ΔRankIC 的 HAC 95% 区间 [${fmt(ci.ci_lower)}, ${fmt(ci.ci_upper)}]，未校正候选搜索。`:'区间证据不足。'}</p>
    <details className="text-xs"><summary className="cursor-pointer text-brand">20 日滚动增量 · {w.filter(x=>x.rankic!=null&&x.rankic>0).length} / {w.length} 窗为正</summary>
      <p className="text-muted">按标签成熟日展示。相邻窗口重叠，不能当作独立试验。</p>
      <div className="max-h-44 overflow-y-auto tabular-nums">{w.slice().reverse().map(x=><p key={x.end}>{x.start} 至 {x.end} · {x.available} 可用 · 有效 {x.n} 日 · ΔRankIC {fmt(x.rankic)}</p>)}</div>
    </details>
  </>
}
function OperatorGuide({s}:{s:Exclude<Study,{error:string}>}) {
  const gen=s.attempts.filter(a=>a.status==='generation_failed')
  const failed=s.attempts.filter(a=>a.status==='evaluation_failed')
  const passes=s.attempts.filter(a=>a.status==='screened')
  const blocked=s.increments.filter(a=>a.status==='blocked')
  const w=s.data.workflow
  const unique=new Set(passes.map(a=>a.expression)).size
  const next=failed.length?'03 · 核对数据与公式异常，失败记录不能当作预筛淘汰。':
    !passes.length?'04 · 零通过，停止本批晋级。保留失败记录，新假设另行登记。':
    !s.increments.length?'05 · 核对候选去重及基准重合情况，尚无配对结果。':
    blocked.length?'05–07 · 存在证据缺口，先核对组合账本与共同样本。':
    s.increments.some(a=>a.status==='computed'&&!a.audit)?'05–07 · 仅有历史配对结果，补查独立信息、范围影响和净增量区间。':
    s.increments.some(a=>a.status==='computed'&&a.audit?.decision==='review')?'08 · 复核稳健性与多重检验。独立终审和前向验证仍待确认。':
    '05–07 · 未满足全部增量要求。核对下方区间和风险，不得自动晋级。'
  return <div className="space-y-2 rounded-lg border border-line bg-panel2 p-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="font-semibold">研究任务导航</h4>
      <a className="text-brand underline" href={'/mining-checklist.html?study='+encodeURIComponent(s.id)} target="_blank" rel="noopener">打开十步复核清单 ↗</a>
    </div>
    <p>{next}</p>
    <p className="text-xs text-muted">已分配 {s.attempts.filter(a=>a.status!=='unallocated').length} · 生成失败 {gen.length} · 计算失败 {failed.length} · 预筛通过 {passes.length} 次 · 不同通过公式 {unique} 条 · 配对阻断 {blocked.length}</p>
    {w&&<div className="grid gap-2 sm:grid-cols-2">
      {[...new Set(s.attempts.map(a=>a.family))].map(f=>{
        const group=s.attempts.filter(a=>a.family===f)
        const scored=group.filter(a=>a.status==='screened'||a.status==='rejected')
        const accepted=scored.filter(a=>a.status==='screened')
        return <div key={f} className="rounded border border-line p-2 text-xs">
          <b>{f}</b>
          <p>评分 {scored.length} 次 · 去重 {new Set(scored.map(a=>a.expression)).size} 条 · 通过 {new Set(accepted.map(a=>a.expression)).size} 条</p>
          <p>{group.every(a=>a.status==='unallocated')?'本轮未分配名额':accepted.length?'对照来源　'+[...new Set(accepted.map(a=>routes[a.route]))].join('、'):'停止本方向晋级'}</p>
        </div>
      })}
    </div>}
    {!!gen.length&&<p className="text-warn">01 · 下次生成前复核失败槽位及响应。生成失败不计入有效公式。</p>}
    {w&&<><p>{w.industry}</p><details><summary className="cursor-pointer text-brand">请求回执与耗时</summary>
      {w.generation.map(g=><p key={g.family+g.attempt}>{g.family} · 第 {g.attempt} 次 · {g.error||'收到响应'} · {g.seconds} 秒</p>)}</details></>}
    <details><summary className="cursor-pointer text-brand">逐条检查公式、评分和原因</summary>
      {s.attempts.filter(a=>a.status!=='unallocated').map(a=><p key={a.route+a.seed+'-'+a.ordinal} className="break-all border-t border-line py-1 text-xs">
        {a.role&&<span className="block">{a.role} · {a.experiment_id?.slice(0,12)}　{a.hypothesis}</span>}
        {a.family} {routes[a.route]} · {a.seed} / {a.ordinal+1}　{a.expression}　{a.status==='screened'?'预筛通过':a.failures?.join('，')||a.reason||a.error||a.status}　RankIC {fmt(a.screen_ic)} · ICIR {fmt(a.screen_icir)}
      </p>)}</details>
  </div>
}
export function ResearchComparison({studies}:{studies:Study[]}) {
  const [id,setId]=useState(()=>new URLSearchParams(window.location.search).get('study')||'')
  if(!studies.length) return <a className="text-sm text-brand" href="/mining-checklist.html">尚无实验记录，打开十步复核清单登记新假设</a>
  const s=id?studies.find(x=>x.id===id):studies[0]
  if(!s)return <p className="text-warn">指定实验尚未发布或编号无效。<button onClick={()=>setId('')}>查看最近实验</button></p>
  const download=()=>{
    const link=document.createElement('a')
    link.href=URL.createObjectURL(new Blob([JSON.stringify(s,null,2)],{type:'application/json'}))
    link.download=s.id+'.json'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }
  return <Panel>
    <PanelHead title="多种子对照与因子池增量" sub="开发期复测 · 不授予独立样本外资格"/>
    <div className="space-y-4 p-4 text-sm leading-6">
      <div className="flex flex-wrap items-center gap-2">
        <select className="max-w-full rounded border border-line bg-panel p-1 text-xs" value={s.id} aria-label="选择对照实验" onChange={e=>setId(e.target.value)}>
          {studies.map(x=><option key={x.id}>{x.id}</option>)}
        </select>
        {!('error' in s)&&<button onClick={download} className="text-xs text-brand">下载方案、逐次结果和指纹</button>}
      </div>
      {'error' in s?<p className="text-warn">{s.error}</p>:<>
        <OperatorGuide s={s}/>
        {s.hypothesis_error&&<p className="text-warn">{s.hypothesis_error}</p>}
        {s.next_research&&s.next_research.source.study===s.id&&<NextHypotheses key={s.id} report={s.next_research}/>}
        {s.plan.web&&<p className="break-all">登记假设　{s.plan.web.hypothesis}</p>}
        {s.plan.proposal_review?.similarity&&<details><summary className="cursor-pointer text-sm text-brand">查看登记时的信号查重</summary>
          <SignalSimilarity key={s.id} data={s.plan.proposal_review.similarity}/>
        </details>}
        {s.plan.retry_of && <p className="break-all text-xs text-muted">本次只复核组合增量。提案、预算和预筛结果沿用 {s.plan.retry_of}，不重复计入实验次数。</p>}
        <p>沪深 300 历史成分 · {s.plan.screen_start} 至 {s.plan.screen_end} 预筛 · {s.plan.test_start} 至 {s.plan.end} 后续评价</p>
        <p className="text-xs text-muted">{s.data.workflow?'各方向独立一批。模型在登记的公式菜单内选参，与菜单随机抽取和固定模板对照，不能据此判断自由生成能力。':s.plan.mode==='archive'?'DeepSeek 历史提案无放回分组，随机 DSL 与模板按种子重新生成。分组复测不能证明模型独立生成能力。':'各批独立请求模型，种子控制本地随机生成和提示编号，模型采样不保证可复现。'}每路线每组最多 {s.plan.budget} 次。失败与重复保留在分母，未分配名额不计入分母，按组内规范公式去重。</p>
        <div className="overflow-x-auto"><table className="w-full whitespace-nowrap text-right text-sm tabular-nums">
          <thead className="bg-panel2 text-muted"><tr>{['路线','尝试','失败','预筛通过','组内去重合计','后续正向','正向占预算'].map(k=><th key={k} className="p-2 first:text-left">{k}</th>)}</tr></thead>
          <tbody>{(Object.keys(routes) as Route[]).map(k=>{
            const a=s.summary.routes[k]
            return <tr className="border-t border-line" key={k}><th className="p-2 text-left">{routes[k]}</th>
              {[a.attempts,a.failed,a.passed,a.unique,a.positive,fmt(a.positive/a.attempts,true)].map((v,i)=><td className="p-2" key={i}>{v}</td>)}</tr>
          })}</tbody></table></div>
        <p className="text-xs text-muted">后续正向要求预筛通过、后续至少 20 个有效信号日且方向调整后的平均 RankIC 大于零。该计数不代表显著性或可交易收益。</p>
        <details className="text-xs"><summary className="cursor-pointer text-brand">核对各组预算与配对差</summary>
          {s.plan.seeds.map((seed,i)=><p key={seed}>种子 {seed} · {s.plan.allocations?.[i]===0?'未分配':(Object.keys(routes) as Route[]).map(k=>`${routes[k]} ${s.summary.routes[k].seeds[i].positive}/${s.plan.allocations?.[i]??s.plan.budget}`).join(' · ')}</p>)}
          {(['random_dsl','template'] as const).map(k=><p key={k}>大模型相对{routes[k]} · 平均差 {fmt(s.summary.paired[k].mean,true,true)} · {s.summary.paired[k].wins} 胜 {s.summary.paired[k].ties} 平 {s.summary.paired[k].losses} 负</p>)}
        </details>
        {s.attempts.some(a=>a.status==='screened') && <details className="text-xs">
          <summary className="cursor-pointer text-brand">通过预筛的公式在后续时段表现如何？</summary>
          {s.attempts.filter(a=>a.status==='screened').map(a=><div className="my-2" key={a.route+a.seed+'-'+a.ordinal}>
            <p>{routes[a.route]} · 种子 {a.seed} · 第 {a.ordinal+1} 次 · RankIC 从 {fmt(a.screen_ic)} 到 {fmt(a.validation?.rankic)} · 后续有效 {a.validation?.n} 日</p>
            <code className="break-all">{a.expression}</code>
          </div>)}
        </details>}
        <div className="border-t border-line pt-4"><h4 className="font-semibold">加入候选后，组合表现如何变化？</h4>
          <p className="break-words text-xs text-muted">原池 {s.plan.pool.map(x=>x.id).join('、')} · 因子截面分位数等权 · 前 30 只等权 · 5 日调仓 · {s.plan.costs}。已有候选与基准池涉及历史筛选，结果仅作条件比较。</p></div>
        {s.plan.cash_warmup && <p className="text-xs text-warn">补充情景 · 前 20 个交易日空仓预热，停牌缺值保留，两组均从评价起日计算表现。常规预热结果请查看原实验。</p>}
        {s.plan.increment_rules&&<p className="text-xs text-muted">A0 为原策略，A 缩至共同股票，B 在共同范围加入候选，C 换成简单替代公式。无额外缺值回退。复核区间按 {s.attempts.length} 个名额 × 7 项比较校正。预测增量下界须高于 {s.plan.increment_rules.min_rankic}，日均净增量下界须高于 {s.plan.increment_rules.min_bp} bp，回撤与累计换手均不得高于原策略。仅作开发期筛查。</p>}
        <div className="grid min-w-0 gap-5 xl:grid-cols-2">{s.increments.map((row,i)=>{
          const c=s.plan.candidates[i]
          return <section className="min-w-0 space-y-2" key={row.run}>
            <h5 className="font-medium">{c.name}</h5>
            <p className="text-xs text-muted">{c.direction_source==='original'?'沿用原方向':'原方向缺失，本次另设情景'} · {c.direction===1?'高分买入':'低分买入'}</p>
            <IncrementTable row={row}/>
            {row.status==='computed'&&row.attribution&&<div className="rounded border border-line p-3 text-xs">
              <b>累计净收益归因 · {row.attribution.basis}</b>
              <p>毛收益变化 {fmt(row.attribution.gross,true,true)}</p>
              <p>节省成本 {fmt(row.attribution.saved,true,true)}</p>
              <p>净收益变化 {fmt(row.attribution.net,true,true)}</p>
              {row.attribution.cost_driven&&<p className="text-warn">成本节约抵消了毛收益降幅，独立预测能力需另行验证。</p>}
            </div>}
            {row.status==='blocked'&&row.signals&&<div className="text-xs">
              <b>仅有信号证据 · 无交易结论</b>
              {(['residual','double_sort','prediction'] as const).map((k,j)=>{
                const x=row.signals![k]
                return <p key={k}>{['条件 RankIC','双排序收益差','预测增量'][j]}　{fmt(x.mean)} [{fmt(x.lower)}, {fmt(x.upper)}]</p>
              })}
            </div>}
            {row.next_step&&<p className="text-xs text-brand">下一步　{row.next_step}</p>}
            {row.status==='computed'&&row.audit&&<div className="text-xs">
              <b>开发期复核 · {row.audit.decision==='review'?'待稳健性复核':row.audit.decision}</b>
              <p>相对 A0 · 回撤幅度变化 {fmt(row.audit.drawdown_change,true,true)} · 换手变化 {fmt(row.audit.turnover_change,false,true)} 倍 · {row.audit.risk_ok?'风险约束满足':'风险约束未满足'}</p>
              {(['residual','double_sort','prediction','net','scope','total','substitute'] as const).map((k,j)=>{
                const q=row.audit![k]
                return <p key={k}>{['条件 RankIC','双排序收益差','预测 B−A','净收益 B−A','范围 A−A0','可实施 B−A0','替代 B−C'][j]}　{fmt(q.mean)} [{fmt(q.lower)}, {fmt(q.upper)}] {j>=3?'bp/日':''} · {k==='scope'?'诊断项':q.decision}</p>
              })}
            </div>}
          </section>
        })}</div>
      </>}
    </div>
  </Panel>
}
