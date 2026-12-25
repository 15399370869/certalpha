import type {ObservationRef} from '../lib/api'

export function ObservationLinks({refs,remove}:{refs:ObservationRef[];remove?:(id:string)=>void}){
  return <>{refs.map(r=><details key={r.taskId} className="my-2 rounded border border-line p-2 text-xs">
    <summary>问股观察 · {r.stocks.join(' / ')} · {r.asOf}</summary>
    <div className="break-all">子任务 {r.taskId}<br/>数据版本 {r.dataVersion}<br/>证据指纹 {r.evidenceFingerprint??'缺少来源证据'}<br/>快照 SHA-256 {r.snapshotSha256}</div>
    <a className="text-brand underline" target="_blank" rel="noreferrer" href={'/api/workspace/observations/'+encodeURIComponent(r.taskId)+'?sha256='+encodeURIComponent(r.snapshotSha256)}>查看当时的原始观察</a>
    {remove&&<button type="button" className="ml-3 underline" onClick={()=>remove(r.taskId)}>移除引用</button>}
  </details>)}</>
}
