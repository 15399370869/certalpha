import { useEffect, useRef } from 'react'
import type {HistoryRow,ReportSnapshot} from '../lib/api'
import {ObservationLinks} from './ObservationLinks'

type Props={snap:ReportSnapshot; rows:HistoryRow[]; jump:(id:string)=>void}

export function ResearchTrail({snap,rows,jump}:Props){
  const f=snap.factor
  const campaign=snap.campaign
  const pair=snap.branch_feedback?.paired
  const refs=f.params?.observationRefs??f.observationRefs??[]
  const trace=f.params?.costeer as {attempts?:{expression:string;ok:boolean;reason:string}[]}|undefined
  const attempts=Array.isArray(trace?.attempts)?trace.attempts:[]
  const steps=[
    ['假设',f.research_intent||f.hypothesis||'未记录'],
    ['观察',refs.length?refs.length+' 条已引用':'无绑定观察'],
    ['公式开发',attempts.length?'Co-STEER 尝试 '+attempts.length+' 次':'无开发回执'],
    ['定义检查',snap.intent_probe?.reason||'旧记录未提供'],
    ['预筛',snap.evaluated===false?'未完成评价':snap.status==='rejected'?'未通过':snap.status==='success'?'通过':'查看运行状态'],
    ['配对比较',pair?.dates?pair.dates+' 个共同交易日 · '+pair.cells+' 个证券日':'没有可核实的共同样本'],
  ]
  const byId=new Map(rows.map(r=>[r.runId,r]))
  const family=new Set<string>([snap.runId])
  let root=snap.runId
  for(let parent=snap.branch_feedback?.parent_id;parent&&byId.has(parent)&&!family.has(parent);){
    family.add(parent)
    root=parent
    parent=byId.get(parent)?.branch_feedback?.parent_id
  }
  const children=new Map<string,HistoryRow[]>()
  for(const row of rows){
    const id=row.branch_feedback?.parent_id
    if(id)children.set(id,[...(children.get(id)??[]),row])
  }
  const tree:{row:HistoryRow; depth:number}[]=[]
  const stack=[{id:root,depth:0}]
  const seen=new Set<string>()
  while(stack.length){
    const node=stack.pop()!
    const row=byId.get(node.id)
    if(!row||seen.has(node.id))continue
    tree.push({row,depth:node.depth})
    seen.add(node.id)
    for(const child of children.get(node.id)??[])stack.push({id:child.runId,depth:node.depth+1})
  }
  const section=useRef<HTMLElement>(null)
  useEffect(()=>{section.current?.scrollIntoView({block:'nearest'})},[snap.runId])
  return <section ref={section}
      className="rounded-lg border border-line bg-panel p-4 text-sm space-y-3">
    <h3 className="font-semibold">研究过程{snap.demo?' · 演示':''}</h3>
    <ol className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
      {steps.map(([title,value],i)=><li className="border-l-2 border-brand/40 pl-3 min-w-0" key={title}>
        <span className="text-xs text-muted">0{i+1} · {title}</span><p className="break-words">{value}</p>
      </li>)}
    </ol>
    <ObservationLinks refs={refs}/>
    {attempts.length>0&&<details><summary>查看开发与修复记录</summary>
      {attempts.map((a,i)=><div key={i} className="mt-2 break-all text-xs"><code>{a.expression}</code>
        <p>{a.ok?'通过':'未通过'} · {a.reason}</p></div>)}
    </details>}
    {pair?.original_dates&&<p className="text-xs">原有效日期数 {pair.original_dates.join(' → ')} · 证券日 {pair.original_cells?.join(' → ')} · 配对 RankIC 差值 {pair.rankic_delta?.toFixed(6)??'待核实'}</p>}
    {campaign&&<div className="border-t border-line pt-3">
      <p className="font-medium">同类公式 · 已观察 {campaign.observed_tests} 次尝试</p>
      <p className="mt-1">生成记录 {campaign.generated} · 提交 {campaign.submitted} · 已评价 {campaign.evaluated} · 未通过 {campaign.rejected}</p>
      <p>台账登记 {campaign.reservations} · 独立公式 {campaign.unique_formulas} · 本公式此前重复 {campaign.repeat_count} · 家族剩余额度 {campaign.remaining??'未登记'}</p>
      <p>描述性 Bonferroni 校正 p 值 {campaign.descriptive_bonferroni?.toPrecision(4)??'证据不足'}</p>
      <p className="text-xs text-muted">{campaign.note}</p>
    </div>}
    {tree.length>1&&<details open><summary>因子演化 · 当前历史列表中可查的 {tree.length} 个版本</summary>
      {tree.map(({row,depth})=><button type="button" key={row.runId} onClick={()=>jump(row.runId)}
        className="mt-2 block text-left break-all text-xs hover:text-brand" style={{paddingLeft:Math.min(depth,6)*16}}>
        {depth?'↳ ':''}<b className={row.runId===snap.runId?'text-brand':''}>{row.factor?.name||row.runId}</b>
        {row.runId===snap.runId?' · 当前':''} · {row.branch_feedback?.rows.map(r=>r.status).join(' / ')||'基线'}
        <br/><code>{row.factor?.expression}</code>
      </button>)}
    </details>}
    {snap.research_action&&<p className="text-brand">下一步 · {snap.research_action.action}</p>}
  </section>
}
