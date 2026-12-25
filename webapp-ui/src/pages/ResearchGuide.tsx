import {ResearchLog} from './ResearchLog'
import {useState} from 'react'
import {ArrowRight, BookOpen, Check, ChevronLeft, ChevronRight} from 'lucide-react'
import type {Row, Study, Jump} from './AutoResearch'
import './research-guide.css'

const goals:Record<string,string>={
  reversal:'短期反转看最近跌得多的股票，接下来是否更容易回升。',
  trend:'趋势动量看最近涨得好的股票，接下来能否延续涨势。',
  volume:'成交量研究交易活跃程度与随后涨跌的关系。',
  low_vol:'低波动研究价格起伏较小的股票，随后表现是否更好。'
}
const stageNames=['建立原版','逐轮试改','锁定版本','换一段历史复查']
const intent=[
  '先用未经修改的选股规则算一次成绩。以后每次改动都和它比，才知道改动有没有用。',
  '每次只改一个地方，再用相同的股票和日期模拟交易。既看扣掉费用后多赚了多少，也看排名靠前的股票后来是否表现更好。',
  '每条研究路线选定一个版本。如果没有改进就沿用原版。先锁定再复查，可以避免看完答案再改规则。',
  '把锁定的版本放到另一段历史行情中，和同期原版比较。这样能发现只在前一段时间碰巧表现好的改动。'
]
const round=(id?:string)=>id?.split('/')[1]
const comparison=(value:number)=>value===0?'持平':(value>0?'多':'少')+(Math.abs(value)*100).toFixed(4)+' 个百分点'
const source=(row:Row)=>row.origin==='reserve'?'备用规则':row.origin==='model'?'模型提案':row.origin==='rule'?'预设规则':''
const outcomes:Record<string,string>={baseline:'原版',keep:'保留',discard:'淘汰',failed:'失败',insufficient:'证据不足',unchanged:'沿用原版'}
const plain:Record<string,string>={
  '后半段 IC 下降':'同一种选股方法，到了后半段时间，排名和后来涨跌的关系变弱了。',
  '上轮单式 IC 改善，组合净贡献下降':'单独看，选股排名更准了，但和趋势信号一起使用时，扣费后表现反而变差。',
  '合成后 IC 下降':'把两个信号放在一起后，选股排名和后续涨跌的关系变弱了。',
  '预留探索，不宣称已有诊断支持':'这一轮是计划里的主动尝试，没有已有数据表明它更好。',
  '信号记忆长度与兑现期限可能不匹配':'计算分数时参考的天数可能不合适，试着换一个时间范围。',
  '波动率可能区分不同信号兑现环境':'这条规则可能只在价格波动较大或较小时有用。',
  '极端排序或短期噪声可能拖累净贡献':'少数极端分数或短期波动可能拖累扣费后表现。',
  '趋势共变可能抵消信号':'原规则和趋势信号可能互相抵消。'
}
function explainObservation(row:Row){
  const r=row.contract, note=r?.anomaly||row.hypothesis
  if(!note)return '没有记录修改动机，无法判断为什么做这项尝试。'
  const horizon=note.match(/^(\d+) 日预测 IC 高于五日/)
  if(horizon){
    const evidence=r?.evidence
    const a=evidence?.['horizons.'+horizon[1]], b=evidence?.standalone
    const values=a&&b&&typeof a==='object'&&typeof b==='object'&&a.mean!=null&&b.mean!=null?
      ' 排名相关性分别为 '+a.mean.toFixed(4)+' 和 '+b.mean.toFixed(4)+'。':''
    return '原先的股票排名和随后 '+horizon[1]+' 日涨跌的关系，比和随后 5 日更紧密。'+values
  }
  return plain[note]||note.replace('组 IC 更高','组，排名与后续涨跌的关系更强')
}
function decisionText(key:string|undefined,fallback:string){
  const text:Record<string,string>={
    net_gain_below_minimum:'扣费后，每五日平均收益需要比原版和修改前的版本都多至少 0.05 个百分点，本轮没有全部达到。',
    ic_guard_failed:'单独使用时，股票排名与后续涨跌的相关性不够好，或比原先下降过多。',
    composite_ic_guard_failed:'与趋势信号合用后，股票排名与后续涨跌的相关性没有达到要求。',
    development_thresholds_met:'扣费收益和选股排名两项都过关，仍要换一段时间复查。',
    too_few_common_observations:'两个版本能放在一起比较的交易周期太少。'
  }
  return text[key??'']||fallback
}

export function ResearchGuide({s,jump,describe,edit}:{s:Study,jump:Jump,describe:(id:string)=>string,edit:(r:Row)=>string}){
  const [tab,setTab]=useState<number|null>(null)
  const count=s.tasks.length
  const originals=s.rows.filter(r=>r.id.endsWith('/0')&&r.decision?.status==='baseline').length
  const changes=s.rows.filter(r=>!r.id.endsWith('/0'))
  const decided=changes.filter(r=>r.decision)
  const kept=decided.filter(r=>r.decision?.status==='keep').length
  const failed=decided.filter(r=>r.decision?.status==='failed').length
  const locked=Object.values(s.selected), checked=locked.filter(x=>x.audit)
  const pass=checked.filter(x=>x.audit?.status==='keep')
  const done=s.verified
  const stage=done||checked.length||s.stage==='冻结后复核'?3:count&&locked.length===count?2:changes.length?1:0
  const picked=tab??stage
  const pending=changes.length-decided.length
  const summary=[
    count?originals+' / '+count+' 条已计算':'等待研究方案',
    decided.length+' 次结束 · '+kept+' 次保留',
    locked.length+' / '+count+' 条已选定',
    checked.length?checked.length+' 条已复查'+(done?'，'+pass.length+' 条通过':'，待核验'):'尚无复查记录'
  ]
  const ranges=[s.search?.join(' 至 '),s.search?.join(' 至 '),'',s.audit_dates?.join(' 至 ')]
  const detail=[
    '每条路线都从自己的原版开始。不同的起点编号用来重复试验，同一公式重复出现不能算多次发现。',
    '上限 '+count*s.budget+' 次。'+(pending?pending+' 次还没有结果。':'')+failed+' 次失败。保留只表示值得继续比较。',
    locked.length?'已选版本中有 '+locked.filter(x=>x.candidate.endsWith('/0')).length+' 条沿用了原版。只有最终选定的版本才进入复查。':'目前没有选定记录，逐轮保留的版本还可能被替换。',
    done?'沿用原版 '+checked.filter(x=>x.audit?.status==='unchanged').length+' 条，修改后未通过 '+checked.filter(x=>x.audit?.status==='discard').length+' 条，证据不足 '+checked.filter(x=>x.audit?.status==='insufficient').length+' 条。记录核验只检查一致性，历史成绩不能保证未来收益。':'还不能下完整结论。只有复查完成且记录核验通过后，才能汇总通过数量。'
  ]
  const sample=[s.rows.find(r=>r.id.endsWith('/0')),changes.at(-1),
    s.rows.find(r=>r.id===locked[0]?.candidate),s.rows.find(r=>r.id===(pass[0]||checked.find(x=>!x.candidate.endsWith('/0'))||checked[0])?.candidate)][picked]
  const paused=s.state==='cancelled'||s.state==='stopping'||s.stage==='已中止'
  const title=paused?'研究已暂停或停止':done?(pass.length?'有 '+pass.length+' 条研究路线通过历史复查':'目前没有新版本通过历史复查'):
    s.state==='unconfirmed'?'运行状态待确认，以下为已写入的记录':s.state==='failed'?'运行中断，已保存的记录仍可查看':'当前进度 · '+stageNames[stage]
  return <div className="rg">
    <div className="rg-head"><h2>{title}</h2><button onClick={()=>setTab(null)} disabled={tab===null}>跟随进度</button></div>
    <p>这次要看，调整选股规则后，扣掉买卖费用的收益能否超过原版。每条路线独立比较，结果只用于研究。</p>
    <div className="rg-steps" role="group" aria-label="分步查看研究过程">
      {stageNames.map((name,i)=>{
        const complete=[count>0&&originals===count,done||stage>1,count>0&&locked.length===count,done&&checked.length===count&&count>0][i]
        return <button key={name} aria-pressed={i===picked} onClick={()=>setTab(i===stage?null:i)}>
          <span className="rg-num">{complete?<Check size={16} aria-label="已完成"/>:i+1}</span>
          <span><b>{name}</b><small>{summary[i]}</small></span>
        </button>
      })}
    </div>
    <div className="rg-explainer">
      <div><b>为什么{stageNames[picked]}？</b><p>{intent[picked]}</p></div>
      <div><b>本次记录</b>{ranges[picked]&&<small>{ranges[picked]}</small>}<p>{detail[picked]}</p>
        {sample&&<button className="rg-link" onClick={()=>jump(sample.id.split('/')[0],sample.id)}>查看这一轮 <ArrowRight size={14}/></button>}</div>
    </div>
    <ResearchLog s={s} jump={jump} describe={describe} edit={edit}/>
    <details><summary><BookOpen size={15}/> 第一次使用？看懂研究里的几个词</summary>
      <div className="rg-glossary">
        <p><b>因子</b>　给股票打分的规则。比如按过去几天的涨跌给股票排序。</p>
        <p><b>分支与种子</b>　分支是一条独立研究路线。种子是随机起点的编号，方便重复试验。</p>
        <p><b>基线与父版</b>　基线是最初的规则。父版是本轮从哪个版本改来，未必是上一轮。</p>
        <p><b>净增量</b>　两种规则在同一段时间扣费后平均收益的差。5 个基点（bp）等于 0.05 个百分点。</p>
        <p><b>排名相关性（IC）</b>　看排在前面的股票后来是否通常涨得更好。正值代表同向，不能直接当收益率。</p>
        <p><b>合成</b>　把待测规则与趋势信号一起使用。组合有改善，不代表新规则单独使用也有效。</p>
      </div>
    </details>
  </div>
}

export function RoundGuide({s,row,rows,explain,edit,select}:{s:Study,row:Row,rows:Row[],explain:string,edit:string,select:(id:string)=>void}){
  const idx=rows.indexOf(row), task=row.id.split('/')[0], base=row.id.endsWith('/0')
  const d=row.decision, frozen=s.selected[task], target=frozen?.candidate===row.id, audit=target?frozen.audit:undefined
  const r=row.contract, metric=d?.root_net_delta
  const author=source(row)||(s.generator==='rules'||['A','B'].includes(task.split('-').at(-1)!)?'本地规则':'来源未记录')
  const evidence=Object.entries(r?.evidence||{}).filter(([,v])=>typeof v==='number'||v?.mean!=null)
  const why=explainObservation(row)
  const next=rows[idx+1]
  const result=!d?'这轮还没有写入结果。':d.status==='failed'?'本轮失败，没有可以比较的成绩。':
    d.status==='insufficient'?'本轮证据不足，不能判断优劣。':base?'原版用作后续比较的起点。':
    d.status==='keep'?'本轮达到开发期保留要求。':'本轮未达到保留要求。'
  const follow=target?(audit?(audit.status==='unchanged'?'沿用最初的规则，没有新版本可验证。':
    (s.verified?'历史复查':'暂存复查记录')+' · '+(audit.status==='keep'?'通过':audit.status==='discard'?'未通过':'证据不足')+
    (audit.root_net_delta!=null?'，较同期原版每五日平均净收益'+comparison(audit.root_net_delta):'')+'。'):
    '已选定本版，还没有复查结果。'):frozen?'本路线最终选定第 '+round(frozen.candidate)+' 轮。':
    next?'下一条记录是第 '+round(next.id)+' 轮。':s.state==='running'?'等待系统写入下一条记录。':'尚未记录本路线的最终选择。'
  return <div className="rg-round">
    <div className="rg-nav">
      <button disabled={idx<1} onClick={()=>select(rows[idx-1].id)}><ChevronLeft size={15}/>上一轮</button>
      <select aria-label="查看轮次" value={row.id} onChange={e=>select(e.target.value)}>
        {rows.map(x=><option key={x.id} value={x.id}>第 {round(x.id)} 轮 · {x.decision?outcomes[x.decision.status]||'已记录':'等待结果'}{frozen?.candidate===x.id?' · 最终选定':''}</option>)}
      </select>
      <button disabled={!next} onClick={()=>select(next.id)}>下一轮<ChevronRight size={15}/></button>
    </div>
    <ol>
      <li><b>研究什么</b><div>{goals[task.split('-')[0]]} {base?'先建立原版，供后面比较。':row.parent?'本轮从第 '+round(row.parent)+' 轮改起。':'没有记录起始版本。'}</div></li>
      <li><b>为什么这样做</b><div>{base?'固定一个比较起点，避免每次都换标准。':why}
        {task.endsWith('-F')&&!base&&<p className="ar-warn">这是对照试验，诊断来自另一个因子，不能当作本因子的发现。</p>}
        {r&&row.hypothesis&&why!==row.hypothesis&&<p>待验证的猜想是，{plain[row.hypothesis]||row.hypothesis}</p>}
        {evidence.length>0&&<small>依据来自修改前的 {evidence.length} 项观察，可展开下方原始数据核对。</small>}</div></li>
      <li><b>实际做了什么</b><div>{base?'记录原始选股规则。':row.edit?author+' · '+edit:'还没有记录有效改动。'}
        {row.origin==='reserve'&&<small>模型提案未被采用，改由备用规则给出修改。</small>}
        {row.edit&&<p>{editMeaning(row.edit)}</p>}
        {row.test&&<small>按本轮预期检查，{verdict(row.test.status)}。</small>}</div></li>
      <li><b>结果怎么样</b><div>{result} {decisionText(d?.reason,explain)}
        {metric!=null&&<p>与原版相比，{s.contract_version==='v2.13'?'单因子 Top20':'趋势合成组合'}每五日平均净收益{comparison(metric)}。</p>}
        {d?.parent_net_delta!=null&&row.parent&&!row.parent.endsWith('/0')&&<p>与直接修改前的版本相比，平均净收益{comparison(d.parent_net_delta)}。</p>}
        {d?.n_pairs!=null&&<small>有 {d.n_pairs} 个共同周期可比{d.n_scheduled!=null?'，计划 '+d.n_scheduled+' 个':''}。</small>}</div></li>
      <li><b>接下来呢</b><div>{follow} {frozen?.stop_label}
        {frozen&&!target&&rows.some(x=>x.id===frozen.candidate)&&<button className="rg-link" onClick={()=>select(frozen.candidate)}>查看最终选定版 <ArrowRight size={14}/></button>}</div></li>
    </ol>
  </div>
}

function verdict(key:string){
  return ({supported:'达到预期',refuted:'未达到预期',inconclusive:'证据不足'} as Record<string,string>)[key]||'未能判定'
}
function editMeaning(edit:string){
  const field=edit.split('=')[0]
  return ({window:'改变用多少天的行情给股票打分。',smooth:'让连续几天的信号一起参与打分，减少单日波动的影响。',
    condition:'调整在什么行情条件下使用信号。',curve:'改变极端分数在组合中的影响。',modifier:'调整如何扣除其他信号的影响。'} as Record<string,string>)[field]||'具体计算方式见下方公式。'
}
