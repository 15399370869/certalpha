import { GenerationModelSelect } from '../components/GenerationModelSelect'
import {useEffect, useState} from 'react'
import {BookOpen, Download, Play} from 'lucide-react'
import './inquiry.css'

type Props={
  catalog:{topics?:string[];active:string|null;provider:{model:string;fingerprint:string}|null}
  request:<T>(path?:string,body?:object)=>Promise<T>
  refresh:()=>void; select:(id:string)=>void; runId:string; ready:boolean; readError:string
}
type Entry={kind:string;at:string;hash:string;data:Record<string,unknown>}
type Coverage={labels:string[];days:number;eligible:number;threshold:number;minima:number[]}
type Study={coverage_check?:{cells:Coverage[];at:string};id:string;state:string;verified:boolean;events:Entry[]}
type Observation={label:string;definition:string;high:number;low:number;days:number}
type Plan={question:string;mechanism:string;basis:string;alternative:string;distinguish:string;stronger:string
  control:string;evidence:string;rival:string;baseline:string;weight:string;complement:boolean}
type Value={mean:number|null;days:number;expected?:number}
type Result={effect:Value&{status:string;halves:Value[]};imbalance?:Value;strata?:Value[]
  economic?:{status:string;reason:string;n_pairs:number;n_scheduled:number;root_net_delta?:number;child_ic?:number;composite_child_ic?:number}
  control?:Result}
const families:Record<string,string>={reversal:'短期反转',trend:'趋势动量',volume:'成交量',low_vol:'低波动'}
const states:Record<string,string>={running:'研究中',stopped:'已停止',failed:'执行异常',done:'已结束',unconfirmed:'缺少结束记录'}
const names:Record<string,string>={CLARIFY:'补充指标定义',RUN:'绑定数据与研究协议',OBSERVE:'读取发现期数据',EVIDENCE:'记录分组观察',REQUEST:'请求模型',
  RECEIPT:'模型回执',REGISTER:'登记假说和否证条件',PRIMARY:'主实验',CONTROL_PLAN:'登记补充对照',
  CONTROL:'分层对照',NO_CONTROL:'不追加实验',LOCK:'锁定研究设计',HISTORY:'历史复核',END:'结束研究',HALT:'停止研究',ERROR:'执行异常'}
const verdicts:Record<string,string>={supports:'两段均符合预期',contradicts:'两段均不支持预期',mixed:'方向不稳定',insufficient:'证据不足'}
const economic:Record<string,string>={keep:'通过开发门槛',discard:'未通过门槛',insufficient:'配对证据不足'}
const reasons:Record<string,string>={net_gain_below_minimum:'净增量不足',ic_guard_failed:'单式 IC 未达标',
  composite_ic_guard_failed:'合成 IC 未达标',different_ic_dates:'IC 日期不一致',too_few_common_observations:'共同样本不足'}
const sample='短期反转在放量时更强，能否用价格波动的差异解释？'
const fmt=(v?:number|null)=>v==null?'未记录':v.toFixed(5)
const clock=(s:string)=>new Date(s).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false})
const dateOf=(id:string)=>id.replace(/^autoresearch_v2_topic_(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z_.*/,(_,y,m,d,h,i,s)=>clock(y+'-'+m+'-'+d+'T'+h+':'+i+':'+s+'Z'))
function download(study:Study){
  const url=URL.createObjectURL(new Blob([JSON.stringify(study,null,2)],{type:'application/json'}))
  const a=document.createElement('a')
  a.href=url;a.download=study.id+'.json';a.click()
  window.setTimeout(()=>URL.revokeObjectURL(url),2000)
}

function Findings({title,value}:{title:string;value:Result}){
  const {effect:e,economic:d}=value
  const why=d&&reasons[d.reason]
  return <div className="iq-finding">
    <h4>{title} <span>{verdicts[e.status]}</span></h4>
    <div className="iq-metrics">
      <span>预期强组 − 弱组<b>{fmt(e.mean)}</b></span>
      {e.halves.map((x,i)=><span key={i}>{i?'后':'前'}半段 · {x.days}/{x.expected} 天<b>{fmt(x.mean)}</b></span>)}
    </div>
    {value.imbalance&&<p>两组竞争变量的平均排名差（高组 − 低组）　{value.imbalance.mean==null?'未记录':(value.imbalance.mean*100).toFixed(2)+' 个百分点'}</p>}
    {value.strata&&<p>控制变量低层与高层的差值分别为 {value.strata.map(x=>fmt(x.mean)).join('、')}。</p>}
    {d&&<p>选股效果 · {economic[d.status]}{why&&'，'+why}　共同周期 {d.n_pairs}/{d.n_scheduled}
      {d.root_net_delta!=null&&<>　五日平均扣费净增量 {(d.root_net_delta*10000).toFixed(2)} bp　单式 IC {fmt(d.child_ic)}　合成 IC {fmt(d.composite_child_ic)}</>}</p>}
  </div>
}

function Report({s}:{s:Study}){
  const read=<T,>(key:string)=>s.events.find(e=>e.kind===key)?.data as T|undefined
  const info=read<{question:string;family:string;model:string;measurement?:string;rules?:Record<string,string>;panel:string;execution:string;blend:string}>('RUN')
  const obs=read<{observations:Record<string,Observation>}>('EVIDENCE')?.observations
  const coverage=s.coverage_check?.cells||read<{coverage?:Coverage[]}>('EVIDENCE')?.coverage
  const link=read<{previous:string;reason:string}>('CLARIFY')
  const plan=read<Plan>('REGISTER')
  const main=read<Result>('PRIMARY'),control=read<Result>('CONTROL'),audit=read<Result>('HISTORY')
  const note=read<{reason:string}>('CONTROL_PLAN')||read<{reason:string}>('NO_CONTROL')
  const latest=s.events.at(-1)
  const previous=String(latest?.data.reason??'').match(/autoresearch_v2_topic_\w+$/)?.[0]
  return <section aria-label="课题研究记录" className="iq-report">
    <div className="iq-line"><span>{states[s.state]} · {s.verified?'账本链核对通过':'尚未核验'}</span>
      <a href={'?page=autoresearch&runId='+s.id}>本次课题链接</a>
      <button disabled={!s.verified} onClick={()=>download(s)}><Download size={14}/>导出记录</button></div>
    <h2>{info?.question||'正在准备课题'}</h2>
    {info&&<small>{families[info.family]}　{info.model}　{s.events[0]&&clock(s.events[0].at)} 北京时间</small>}
    <div className="iq-summary" role="status">
      {main&&<strong>主实验{verdicts[main.effect.status]}{control&&' · 分层后'+verdicts[control.effect.status]}{audit&&' · 历史复核'+verdicts[audit.effect.status]}</strong>}
      <p>{s.state==='running'?'最近一步 · '+(names[latest?.kind||'']||'准备数据'):String(latest?.data.reason||'未获得完整结束记录，不能判断结果。')}</p>
      {String(latest?.data.reason||'').startsWith('AI 建议停止')&&<small>上述理由为模型判断。尚未登记实验，不能据此认定缺少数据或假说被推翻。</small>}
      {previous&&<a href={'?page=autoresearch&runId='+previous}>打开原始记录</a>}
    </div>
    {link&&<p>首次提案在实验前停止。本次沿用原始观测，补充基线指标定义。 <a href={'?page=autoresearch&runId='+link.previous}>查看首次停止依据</a></p>}
    {obs&&<>
      <h3>为什么研究这个问题</h3>
      {plan&&<p>{plan.basis}</p>}
      <small>2019 年发现期 · 同一交易日按各状态的排名中位数分组，比较基线信号与未来五日收益的 RankIC。</small>
      {info?.measurement&&<details><summary>如何读这些观察</summary><p>{info.measurement}</p></details>}
      <div className="iq-evidence"><div><b>观察变量</b><b>高组</b><b>低组</b><b>共同天数</b></div>
        {Object.entries(obs).map(([key,x])=><div key={key}><span>{x.label}{plan?.evidence===key?' · 主变量':plan?.rival===key?' · 竞争变量':''}</span>
          <span>{fmt(x.high)}</span><span>{fmt(x.low)}</span><span>{x.days}</span></div>)}</div>
    </>}
    {!!coverage?.length&&<div className="iq-source">
      <b>{s.coverage_check?'停止后独立核对 · 未重跑实验':'分层样本核对'}</b>
      <p>按两个变量各自的中位数交叉分四组，每组至少 {coverage[0].threshold} 只股票才计为可用日。</p>
      {coverage.map(x=><p key={x.labels.join()}> {x.labels.join(' × ')}　<strong>{x.eligible} / {x.days} 天可用</strong>　四组各自最少 {x.minima.join('、')} 只</p>)}
      <small>组序为低低、低高、高低、高高。样本量只说明能否设计对照，不能证明经济机制。
        {s.coverage_check&&' 本次核对时间 '+clock(s.coverage_check.at)+'，模型当时没有收到这项补充核对。'}</small>
    </div>}
    {plan&&<>
      <h3>AI 提出的可检验问题</h3><p>{plan.question}</p>
      <div className="iq-explain"><div><b>主解释</b><p>{plan.mechanism}</p></div><div><b>竞争解释</b><p>{plan.alternative}</p></div></div>
      <h3>什么结果会推翻预期</h3><p>{plan.distinguish}</p>
      <p>登记时预期<strong>{plan.stronger}</strong>的 RankIC 更高。若两段差值都不为正，则方向不成立。对照变量为{plan.control}。</p>
      <details><summary>查看实验设计、公式和判据</summary>
        <p>基线公式 <code>{plan.baseline}</code>。经济对照将基线的截面百分位减去 0.5，乘以 <code>{plan.complement?'1 − ':''}rank({plan.weight})</code> 后重新排名。</p>
        {Object.values(obs||{}).map(x=><p key={x.label}>{x.label}　<code>{x.definition}</code></p>)}
        {Object.values(info?.rules||{}).map(v=><p key={v}>{v}</p>)}
      </details>
    </>}
    {main&&<Findings title="2020 年 · 主实验" value={main}/>}
    {note&&<p><b>{control?'为什么追加一次对照':'对照决定'}</b>　{note.reason}</p>}
    {control&&<Findings title="控制竞争变量后" value={control}/>}
    {audit&&<Findings title="2021 年 · 原方案历史复核" value={audit}/>}
    {audit?.control&&<Findings title="历史复核 · 分层对照" value={audit.control}/>}
    {info?.panel&&<div className="iq-source"><p>{info.panel} · CSMAR 按日成员，证券代码除以 17 余 0 的固定子集，预热 120 个自然日。</p>
      <p>经济对照取前 20 只等权，{info.blend}，买入 3 bp，卖出 13 bp。{info.execution}</p><p>{info.rules?.boundary}</p></div>}
    <details className="iq-log"><summary>研究日志 · {s.events.length} 条记录 · 北京时间</summary>
      {s.events.map(({kind,at,data,hash})=><div key={hash}>
        <time>{clock(at)}</time><span>{names[kind]}{kind==='RECEIPT'&&' · '+String(data.model||'未知模型')+' · '+String(data.state)+' · HTTP '+String(data.http??'—')+' · '+String(data.tokens??'—')+' tokens · '+String(data.duration_ms??'—')+' ms'}
          {kind==='ERROR'&&' · '+String(data.error)}</span><code title={hash}>{hash.slice(0,12)}</code>
      </div>)}
    </details>
  </section>
}

export function InquiryDesk({catalog,request,select,runId,ready,readError,refresh}:Props){
  const ids=catalog.topics||[],id=runId||ids[0]||''
  const [questionModel,setQuestionModel]=useState('')
  const [family,setFamily]=useState('reversal'),[question,setQuestion]=useState('')
  const [study,setStudy]=useState<Study>(),[error,setError]=useState(''),[notice,setNotice]=useState('')
  const [busy,setBusy]=useState(false),[pollError,setPollError]=useState(''),[reload,setReload]=useState(0)
  const s=study?.id===id?study:undefined
  useEffect(()=>{
    if(!id)return
    let done=false,timer:number
    async function poll(){
      try{
        const result=await request<Study>('/'+encodeURIComponent(id))
        if(done)return
        if(result.id!==id||!Array.isArray(result.events))throw Error('课题记录不符')
        setStudy(result);setPollError('')
        if(result.state==='running'||result.state==='unconfirmed')timer=window.setTimeout(poll,2500)
      }catch(e){if(!done)setPollError(String(e))}
    }
    void poll()
    return ()=>{done=true;window.clearTimeout(timer)}
  },[id,request,reload])
  async function submit(stop=false){
    setBusy(true);setError('');setNotice('')
    try{
      const job=await request<{id:string;reused?:boolean}>(stop?'/cancel':'',stop?{id}:{
        mode:'inquiry',question:question.trim(),family,provider:catalog.provider?.fingerprint,model:questionModel||undefined})
      if(job.reused)setNotice('这个课题已登记，已打开原始记录，没有再次执行。')
      if(stop)setNotice('已请求停止，将在当前步骤结束后退出。')
      select(job.id);setReload(v=>v+1)
    }catch(e){setError(String(e))}finally{setBusy(false)}
  }
  return <div className="iq-desk">
    <section aria-label="新建课题">
      <div className="iq-line"><h2><BookOpen size={19}/>研究一个问题</h2>
        {catalog.provider?<GenerationModelSelect label="研究模型" value={questionModel} onChange={setQuestionModel}
          disabled={busy||!!catalog.active||s?.state==='running'}/>:<span>{ready?'未启用模型':'读取模型…'}</span>}</div>
      <div className="iq-form">
        <label>研究对象<select value={family} onChange={e=>setFamily(e.target.value)}>{Object.entries(families).map(([k,n])=><option key={k} value={k}>{n}</option>)}</select></label>
        <label>研究问题<input value={question} onChange={e=>setQuestion(e.target.value)} maxLength={140} placeholder={sample}/></label>
        <button className="ar-start" disabled={busy||!ready||!!readError||!!catalog.active||!catalog.provider||question.trim().length<6||s?.state==='running'} onClick={()=>submit()}>
          <Play size={14}/>{catalog.active?'研究进行中':'启动课题'}</button>
      </div>
      <div className="iq-line"><small>可研究相对成交量、价格波动或成交金额代理。只写问题，不附收益和参数。</small>
        <button onClick={()=>{setFamily('reversal');setQuestion(sample)}}>填入示例</button></div>
      <p>AI 先解释依据和竞争假说，再登记一项主实验。只有新证据提示混杂时才追加一次分层对照。最多请求模型两次。</p>
      <small>2019 年发现 · 2020 年检验 · 2021 年历史复核。模型只收到问题、发现期摘要和必要的主实验观察。缺少依据就停止。</small>
      {ready&&!catalog.provider&&<p role="alert">请先在工作台启用模型。这里不会自动转为离线搜索。</p>}
    </section>
    {id&&<div className="iq-line">
      <label>课题记录　<select value={id} onChange={e=>{select(e.target.value);setNotice('')}}>
        {[...new Set([id,...ids])].map(k=><option key={k} value={k}>{dateOf(k)} · {k.slice(-6)}</option>)}
      </select></label>
      {s?.state==='running'&&<button disabled={busy} onClick={()=>submit(true)}>停止研究</button>}
    </div>}
    {(error||readError||pollError)&&<p role="alert">{error||readError||pollError} <button onClick={()=>{setError('');refresh();setReload(v=>v+1)}}>刷新</button></p>}
    {notice&&<p role="status">{notice}</p>}
    {s&&<Report s={s}/>}
  </div>
}
