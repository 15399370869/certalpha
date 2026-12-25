import {useState} from 'react'
import type {IterationPath} from '../lib/api'
import './iteration-tree.css'

type Node = {
  id:string; parent?:string|null; title:string; state:string; detail:string; outcome?:string
  tone?:'good'|'warn'; selected?:boolean; formula?:string
}
type Props = {nodes:Node[]; current:string; jump:(id:string)=>void; summary:string}

export function IterationTree({nodes,current,jump,summary}:Props) {
  const [focus,setFocus]=useState(false)
  const byId=new Map(nodes.map(n=>[n.id,n]))
  const ancestors=new Set<string>()
  let here=byId.get(current)
  while(here&&!ancestors.has(here.id)){
    ancestors.add(here.id)
    here=here.parent?byId.get(here.parent):undefined
  }
  const children=new Map<string,Node[]>()
  const roots:Node[]=[]
  for(const item of nodes){
    if(!item.parent||!byId.has(item.parent))roots.push(item)
    else children.set(item.parent,[...(children.get(item.parent)??[]),item])
  }
  const seen=new Set<string>()
  const ordered:{item:Node;depth:number}[]=[]
  const stack=roots.map(item=>({item,depth:0})).reverse()
  while(stack.length){
    const next=stack.pop()!
    if(seen.has(next.item.id))continue
    seen.add(next.item.id)
    ordered.push(next)
    for(const item of [...(children.get(next.item.id)??[])].reverse())stack.push({item,depth:next.depth+1})
  }
  return <section className="iter-tree" aria-label="因子迭代路径">
    <div className="iter-heading">
      <strong>因子迭代路径</strong>
      {nodes.length>1&&<label><input type="checkbox" checked={focus} onChange={e=>setFocus(e.target.checked)}/> 只看当前路径</label>}
    </div>
    <p>{summary}</p>
    {seen.size<nodes.length&&<p role="alert">部分版本的父子关系无法核对。</p>}
    <ol>{ordered.filter(({item})=>!focus||ancestors.has(item.id)).map(({item:n,depth})=>
      <li key={n.id} style={{marginInlineStart:Math.min(depth,6)*14}} data-linked={ancestors.has(n.id)} data-tone={n.tone}>
        <button type="button" aria-current={n.id===current?'step':undefined} onClick={()=>jump(n.id)}>
          <span className="iter-title"><b>{n.title}</b><span>{n.state}</span>{n.selected&&<em>已选定</em>}{n.id===current&&<em>当前</em>}</span>
          <span>{n.detail}</span>
          {n.formula&&<code>{n.formula}</code>}
          {n.outcome&&<span>{n.outcome}</span>}
        </button>
      </li>
    )}</ol>
  </section>
}

const labels:Record<string,string>={proposed:'已提案',success:'预筛通过',rejected:'未通过',failed:'运行失败',cancelled:'已取消',interrupted:'中断',timeout:'超时'}
const ops={gt:'>',ge:'≥',lt:'<',le:'≤'}
const metric={rankic:'RankIC',icir:'ICIR',turnover:'换手'}
const signed=(n:number)=> (n>0?'+':'')+Number(n.toFixed(6))

export function WorkspacePath({path,current,jump}:{path:IterationPath;current:string;jump:(id:string)=>void}){
  const ids=new Map(path.nodes.map((n,i)=>[n.id,i+1]))
  const nodes:Node[]=path.nodes.map(n=>{
    const facts=n.criteria.map(r=>metric[r.metric]+' 差值 '+ops[r.op]+' '+r.threshold+' '+r.status+
      (r.delta==null?'':'（'+signed(r.delta)+'）')+(r.reason?' · '+r.reason:''))
    if(n.rankic_delta!=null&&!n.criteria.some(c=>c.metric==='rankic'))facts.push('RankIC 变化 '+signed(n.rankic_delta))
    if(n.net_delta!=null)facts.push('模拟净收益变化 '+signed(n.net_delta*100)+' 个百分点')
    if(n.reason)facts.push(n.reason)
    return {id:n.id,parent:n.parent,title:'版本 '+ids.get(n.id)+' · '+n.name,
      state:labels[n.status]||n.status,tone:n.status==='success'?'good':'warn',
      detail:[n.parent?'来自版本 '+ids.get(n.parent):'',n.edit,n.id,n.trial_id!=null?'试验 '+n.trial_id:'',
        n.kind==='revise'?'提案不计预筛预算':n.reservation!=null?'预算登记 #'+n.reservation:'预算待核对'].filter(Boolean).join(' · '),
      formula:n.expression,outcome:facts.join(' · ')}
  })
  return <>
    <IterationTree nodes={nodes} current={current} jump={jump}
      summary={nodes.length+' 个节点 · 已核实探索登记 '+path.reserved+' 次 · '+path.unknown+' 次预筛预算待核对。点击版本查看报告。'}/>
    {path.notices.map(text=><p className="text-xs text-warn" key={text}>{text}</p>)}
  </>
}
