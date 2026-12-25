import {useState} from 'react'

import {compareCode,type Counts,type Score,type Width,type Phase,type StudyRef,type LayerResult} from './autoResearchEvidence'

const bp=(v?:number)=>v==null?'—':(v>0?'+':'')+(v*10000).toFixed(2)
const ic=(v:number|null)=>v==null?'—':v.toFixed(4)
const count=(v:Counts)=>v.n_pairs+' / '+v.n_scheduled
function conclusion(v:Score){
  if(v.status==='insufficient')return v.reason==='different_ic_dates'?'IC 日期不齐':'证据不足'
  if(v.status==='keep')return '达标'
  return v.reason==='ic_guard_failed'?'IC 未达标':'增量不足'
}
function category(a:Score,b:Score){
  if(a.status==='insufficient'||b.status==='insufficient')return '证据不足'
  if(a.status==='keep')return b.status==='keep'?'两层达标':'仅单因子达标'
  return b.status==='keep'?'仅组合达标':'均未达标'
}
function Metric({v}:{v:Score}){
  return <div><strong>{bp(v.root_net_delta)} {v.root_net_delta!=null&&'bp'}</strong>
    <span>RankIC {ic(v.rank_ic)}</span><small>{conclusion(v)} · {count(v)} 期</small></div>
}
type Props={study:StudyRef,title:(id:string)=>string,jump:(task:string,id:string)=>void}
export function LayerPanel({study,title,jump}:Props){
  const data=study.layers
  const [phase,setPhase]=useState<Phase>('audit')
  const [width,setWidth]=useState<Width>('20')
  const [filter,setFilter]=useState('全部')
  const [all,setAll]=useState(false)
  if(!study.verified)return null
  if(!data||'error' in data)return <p className="ar-layer-note">{data?'双层评价与研究记录未能核对，已隐藏。':'暂无独立的单因子成交评价。'}{study.contract_version==='v2.13'?' 当前判定只看单因子。':' 原报告的净增量来自趋势合成组合。'}</p>
  const entries=Object.entries(data.rows)
  if(!entries.length)return <p>没有可做双层评价的有效修改。</p>
  const hasAudit=entries.some(([,r])=>r.audit)
  const view=hasAudit?phase:'dev'
  const groups=new Map<string,string[]>()
  const parents=new Map(study.rows.map(r=>[r.id,r.code]))
  for(const [id,r] of entries){
    if(!r[view])continue
    const key=r.ast+(view==='dev'?'/'+compareCode(parents.get(r.parent)!):'')
    if(!groups.has(key))groups.set(key,[])
    groups.get(key)!.push(id)
  }
  const rows=[...groups.values()].map(ids=>{
    const record=data.rows[ids[0]], v=record[view]!
    const single=v.single[width],blend=v.blend[width],match=v.matched[width]
    return {ids,single,blend,match,ast:record.ast,group:category(single,blend)}
  })
  const options=['全部','仅单因子达标','仅组合达标','两层达标','均未达标','证据不足']
  const rules=new Set(entries.filter(([id])=>/-[AB]\//.test(id)).map(([,r])=>r.ast))
  const exclusive='模型独有且单式达标'
  if(view==='dev'&&study.contract_version==='v2.8'&&study.generator==='model'&&rules.size)options.push(exclusive)
  function matches(r:typeof rows[number],option:string){
    if(option===exclusive)return !rules.has(r.ast)&&r.single.status==='keep'&&r.ids.some(id=>/-[CDEF]\//.test(id))
    return option==='全部'||r.group===option
  }
  const shown=rows.filter(r=>matches(r,filter))
  const reset=()=>{setFilter('全部');setAll(false)}
  const unique=new Set(rows.map(r=>r.ast)).size
  const n=(which:'single'|'blend')=>rows.filter(r=>r[which].status==='keep').length
  const missing=(which:'single'|'blend')=>rows.filter(r=>r[which].status==='insufficient').length
  return <div className="ar-layers">
    <div className="ar-flex"><h3>单因子发现与组合适配</h3>
      <div className="ar-layer-tools">
        <select aria-label="双层评价阶段" value={view} onChange={e=>{setPhase(e.target.value as Phase);reset()}}>
          <option value="dev">开发期</option><option value="audit" disabled={!hasAudit}>历史复核期</option>
        </select>
        <select aria-label="双层评价持仓数" value={width} onChange={e=>{setWidth(e.target.value as Width);reset()}}>
          <option value="20">Top20</option><option value="50">Top50</option>
        </select>
      </div>
    </div>
    <p>{(view==='dev'?data.search:data.audit).join(' 至 ')} · {unique} 个不同公式{view==='dev'?'，按公式与父式配对去重。':'，只复核原来选定的修改版。'}
      {!hasAudit&&' 没有选定修改版可复核。'}</p>
    <div className="ar-layer-stats">
      <div>单因子发现能力<strong>{n('single')} / {rows.length} 项达标</strong><small>仅用候选公式排名选股 · {missing('single')} 项证据不足</small></div>
      <div>组合适配能力<strong>{n('blend')} / {rows.length} 项达标</strong><small>候选与 60 日趋势排名各半 · {missing('blend')} 项证据不足</small></div>
    </div>
    <div className="ar-flex"><p>相对同口径五日基线的每五日扣费净增量</p>
      <select aria-label="按双层结果筛选" value={filter} onChange={e=>{setFilter(e.target.value);setAll(false)}}>
        {options.map(o=><option key={o} value={o}>{o}（{rows.filter(r=>matches(r,o)).length}）</option>)}
      </select></div>
    {options.includes(exclusive)&&<p>模型组有效回测中，{new Set(rows.filter(r=>matches(r,exclusive)).map(r=>r.ast)).size} 个不同公式单式达标且未在 A、B 规则组的有效回测中出现。仅限本次开发样本。</p>}
    {shown.slice(0,all?undefined:5).map(({ids,single,blend,match,group})=>
      <div key={ids[0]} className="ar-layer-row">
        <div className="ar-layer-name"><button onClick={()=>jump(ids[0].split('/')[0],ids[0])}>{title(ids[0])} ↗</button>
          <small>{group}</small>
          {view==='dev'&&<small>{ids[0]} · 父式第 {data.rows[ids[0]].parent.split('/')[1]} 轮</small>}
          {ids.length>1&&<details><summary>{ids.length} 条来源</summary>{ids.map(id=><button key={id} onClick={()=>jump(id.split('/')[0],id)}>{id}</button>)}</details>}
        </div>
        <div><small>单因子</small><Metric v={single}/></div>
        <div><small>趋势组合</small><Metric v={blend}/></div>
        <div><small>同日合成影响</small><strong>{match.enough?bp(match.change)+' bp':'证据不足'}</strong>
          {match.enough&&<span>{bp(match.single)} → {bp(match.blend)} bp</span>}
          <small>共同 {count(match)} 期</small></div>
      </div>)}
    {!shown.length&&<small>没有符合此条件的评价。</small>}
    {shown.length>5&&<button onClick={()=>setAll(!all)}>{all?'收起明细':'查看全部 '+shown.length+' 项'}</button>}
    <small>各层按自身有效日期评分。同日影响只取单因子、组合及各自基线都有效的日期，计算合成前后的增量变化。</small>
    <details><summary>评价门槛与证据范围</summary><p>两层独立检查本层 RankIC 为正且下降不超过 0.0025，扣费增量至少 5 bp。开发期同时比较父式和五日基线，复核期只比较五日基线。至少 40 期且覆盖 80%，IC 日期须对齐。RankIC 覆盖全截面，切换持仓数只改变成交结果。</p>
      <p>{study.contract_version==='v2.13'?'本次按单因子 Top20 和单式 RankIC 搜索。组合与 Top50 不参与父式决策，':'这是对原有候选的补充诊断。原搜索仍用合成 Top20 收益和两类 IC 共同裁决，'}未选定的候选没有历史复核。达标不代表绝对盈利或正式准入。</p></details>
  </div>
}

export function RoundLayers({layers,id}:{layers?:LayerResult,id:string}){
  if(!layers||'error' in layers||!layers.rows[id])return null
  const row=layers.rows[id]
  return <div className="ar-claim"><strong>本轮双层证据 · 净增量单位为 bp</strong>
    <div className="ar-table"><table><thead><tr><th>阶段与信号</th><th>RankIC</th><th>IC 天数</th><th>较基线</th><th>较父式</th><th>有效期数</th><th>独立评价</th></tr></thead>
    <tbody>{(['dev','audit'] as const).map(p=>row[p]&&(['single','blend'] as const).flatMap(l=>
      (['20','50'] as const).map(k=>{
        const v=row[p]![l][k]
        return <tr key={p+l+k}><td>{p==='dev'?'开发':'复核'} · {l==='single'?'单因子':'组合'} Top{k}</td><td>{ic(v.rank_ic)}</td><td>{v.n_ic}</td>
          <td>{bp(v.root_net_delta)}</td><td>{p==='dev'?bp(v.parent_net_delta):'不适用'}</td><td>{count(v)}</td><td>{conclusion(v)}</td></tr>
      })))}</tbody></table></div>
    {!row.audit&&<small>本轮没有进入原研究的历史复核。</small>}
  </div>
}

