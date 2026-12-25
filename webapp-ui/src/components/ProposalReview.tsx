import {SignalSimilarity,type Similarity} from './SignalSimilarity'

export type Review = {
  history:string;failure:string;change:string;refs?:string[]
  expression?:string;answer?:{change:string;why:string}
  lineage?:{ref:string;role:string;same:boolean;experiment_id?:string}[]
  actual?:{expression:string;kind?:string;baseline?:string;window?:number;edit?:{from:number;to:number};horizon?:number;top_n?:number}
}
export type BatchReview = {
  scope:string;omitted:number
  similarity?:Similarity
  budget?:{mode:string;decision:'allow'|'blocked';reasons:string[];requests:number;slots:number;covered:number;total:number;
    goal:{objective:string;topics:string[]}}
  families:Record<string,Review & {title:string;focus:string[];options:Review[];
    task?:{allowed:string[];limit:number;feedback:{expression:string;diagnoses:string[]}[]}}>
}
export function ThreeQuestions({review}:{review:Review}){
  return <div className="space-y-2 break-words text-sm">
    <div><b>1. 以前试过吗？</b><p>{review.history}</p></div>
    <div><b>2. 当时为什么没通过？</b><p>{review.failure}</p></div>
    <div><b>3. 改了什么，为什么值得再花预算？</b><p>{review.change}</p>
      {review.answer&&<p className="mt-1 border-l-2 border-brand pl-2">模型拟检验的改动　{review.answer.change}<br/>预算理由　{review.answer.why}</p>}
      {review.actual&&<div className="mt-1 rounded bg-bg p-2 text-xs">
        <b>程序核对的方案</b>　{review.actual.kind} <code className="break-all">{review.actual.expression}</code>
        {review.actual.edit&&<span> · 窗口 {review.actual.edit.from} → {review.actual.edit.to} 日</span>}
        {review.actual.baseline&&<p>对照 <code className="break-all">{review.actual.baseline}</code> · 选前 {review.actual.top_n} 只 · 持有 {review.actual.horizon} 日</p>}
      </div>}
    </div>
    {!!review.refs?.length&&<details className="text-xs">
      <summary className="cursor-pointer text-brand">历史证据 · {review.refs.length} 条</summary>
      {review.refs.map(ref=><div className="break-all font-mono" key={ref}>
        {review.lineage?.filter(x=>x.ref===ref).map(x=><span className="font-sans" key={x.ref}>{x.role}{x.same?' · 同一假设文本':''}　</span>)}
        {ref.includes('/')?<a className="underline" href={'?page=history&study='+encodeURIComponent(ref.split('/')[0])+'#validation'}>{ref}</a>:ref}
      </div>)}
    </details>}
  </div>
}

export function BatchQuestions({review}:{review:BatchReview}){
  const b=review.budget
  return <section className="space-y-3 rounded-lg border border-line p-3" aria-label="提案前三问">
    <h3 className="font-semibold">提案前三问</h3>
    {b&&<div className={b.decision==='blocked'?'ar-warn':'rg-tip'} role="status">
      <strong>{b.decision==='blocked'?'暂停分配预算':'预算检查通过'}</strong>
      <p>{b.mode==='guided'?'记忆辅助探索':b.mode==='blind'?'盲对照':'指定复现'} · {b.goal.objective} · 已试 {b.covered}/{b.total} 条</p>
      {!!b.goal.topics.length&&<p>识别到的条件　{b.goal.topics.join('、')}</p>}
      <p>计划请求 {b.requests} 次 · 模型名额 {b.slots} 个 · 随机和模板对照各 {b.slots} 个{b.requests>0&&' · 含临时错误重试最多 '+b.requests*2+' 次请求'}</p>
      {b.reasons.map(s=><p key={s}>{s}</p>)}
      {b.decision==='blocked'&&<a className="text-brand underline" href="?page=history#validation">去验证中心核对证据和后续实验</a>}
    </div>}
    <p className="text-xs text-muted">{review.scope} 只认已核验的记录。{review.omitted>0&&'另有 '+review.omitted+' 份记录无法核验。'}</p>
    {review.similarity&&<SignalSimilarity data={review.similarity}/>}
    {Object.entries(review.families).map(([key,group],i)=>
      <details key={key} open={i===0} className="rounded border border-line p-3">
        <summary className="cursor-pointer text-sm font-semibold">{group.title} · {group.focus.length} 条待核对公式</summary>
        {group.task&&<div className="mt-2 break-words text-xs text-muted">
          {b?.decision==='allow'&&<p>可选公式（最多 {group.task.limit} 条）　{group.task.allowed.join('、')||'本方向不请求模型'}</p>}
          {b?.mode==='guided'&&group.focus.length>0&&<p>可发给模型的诊断　{group.task.feedback.map(f=>f.expression+' '+f.diagnoses.join('、')).join('；')||'无已授权诊断，历史记录仅用于查重。'}</p>}
        </div>}
        <div className="my-2"><ThreeQuestions review={group}/></div>
        {group.options.filter(x=>group.focus.includes(x.expression??'')).map(x=>
          <details className="border-t border-line py-1" key={x.expression}>
            <summary className="cursor-pointer text-xs text-brand"><code>{x.expression}</code> · {x.history}</summary>
            <ThreeQuestions review={x}/>
          </details>)}
      </details>)}
  </section>
}
