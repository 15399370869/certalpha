import {useState} from 'react'
import {FollowupExperiments,type Root} from './FollowupExperiments'

type Evidence={ref:string;formula:string;observation:string}
type Item={title:string;reason:string;evidence:Evidence[]}
type Proposal=Item & {
  track?:string
  id:string;hypothesis:string;control:string;treatment:string;metric:string;unit:string
  prerequisite:string;support:string;falsify:string;inconclusive:string
}
export type NextResearch={
  roots?:Root[]
  version:string;status:'draft_only';protocol:string[];proposals:Proposal[]
  repairs:(Item & {action:string})[]
  source:{study:string;screening:string[];evaluation:string[];data:string;universe:string
    screen:string;costs:string;panel_sha256:string;result_sha256:string;code_digest:string}
}

function References({item}:{item:Item}){
  return <details className="text-xs">
    <summary className="cursor-pointer text-brand">查看触发证据（{item.evidence.length} 条）</summary>
    <ul className="mt-1 max-h-56 overflow-auto">
      {item.evidence.map(e=><li className="break-all border-t border-line py-2" key={e.ref}>
        <code>{e.ref}　{e.formula}</code><p>{e.observation}</p>
      </li>)}
    </ul>
  </details>
}

export function NextHypotheses({report}:{report:NextResearch}){
  const [index,setIndex]=useState(0)
  const [refId,setRefId]=useState('')
  function select(i:number,ref:string){setIndex(i);setRefId(ref)}
  const {source,proposals,repairs,protocol}=report
  const p=proposals[index]??proposals[0]
  const evidence=p?.evidence.find(e=>e.ref===refId)??p?.evidence[0]
  const download=()=>{
    const link=document.createElement('a')
    link.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
    link.download=source.study+'-hypotheses.json'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }
  return <section aria-label="下一轮可证伪假设" className="min-w-0 space-y-3 rounded-lg border border-line p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="font-semibold">下一轮可证伪假设 · {proposals.length} 组</h4>
      <button className="text-xs text-brand underline" onClick={download}>下载研究草案与证据</button>
    </div>
    <p className="text-xs text-muted">按本次已核验记录生成 · 仅供复核，不自动执行。不同假设可能引用同一条公式。</p>
    {p?<div className="grid min-w-0 items-start gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div className="space-y-1">{proposals.map((card,i)=>
        <button key={card.id} type="button" aria-pressed={card.id===p.id} onClick={()=>select(i,'')}
          className={'block w-full rounded-md border px-3 py-2 text-left text-sm '+(card.id===p.id?'border-brand bg-panel2 text-brand':'border-transparent hover:bg-panel2')}>
          <span className="block text-xs text-muted">{card.track} · {card.evidence.length} 条</span>
          {card.title}
        </button>)}</div>
      <article className="min-w-0 space-y-2" key={p.id}>
        <p className="font-semibold">{p.hypothesis}</p>
        <p className="break-words rounded bg-panel2 p-2 text-xs"><b>本轮观察　</b>
          <code className="break-all">{evidence.formula}</code>　{evidence.observation}</p>
        <References item={p}/>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-2 text-sm">
          <dt className="text-muted">对照组</dt><dd>{p.control}</dd>
          <dt className="text-muted">实验组</dt><dd>{p.treatment}</dd>
          <dt className="text-muted">主指标</dt><dd>{p.metric}{p.unit?'（'+p.unit+'）':''}</dd>
          {p.prerequisite&&<><dt className="text-muted">前提</dt><dd>{p.prerequisite}</dd></>}
          <dt className="text-brand">支持</dt><dd>{p.support}</dd>
          <dt className="text-warn">推翻</dt><dd>{p.falsify}</dd>
          <dt className="text-muted">待定</dt><dd>{p.inconclusive}</dd>
        </dl>
        <p className="text-xs text-muted">草案编号　{p.id}</p>
      </article>
    </div>:<p>本轮没有可据此生成新假设的失败证据。</p>}
    <FollowupExperiments report={report} index={index} refId={refId} select={select}/>
    {!!repairs.length&&<div className="space-y-2 border-t border-line pt-3">
      <h5 className="font-medium">需先补证或修复</h5>
      {repairs.map(item=><div key={item.reason} className="text-xs">
        <p><b>{item.title} · {item.evidence.length} 条　</b>{item.action}</p>
        <References item={item}/>
      </div>)}
    </div>}
    <details className="break-words text-xs text-muted">
      <summary className="cursor-pointer text-brand">下一轮登记要求与来源</summary>
      <ul className="list-disc pl-5">{protocol.map(x=><li key={x}>{x}</li>)}</ul>
      <p className="mt-2">{source.data} · {source.universe} · {source.screen} · {source.costs}</p>
      <p>预筛 {source.screening.join(' 至 ')} · 复测 {source.evaluation.join(' 至 ')}</p>
      <p className="break-all">原实验 {source.study} · 结果指纹 {source.result_sha256}</p>
    </details>
  </section>
}
