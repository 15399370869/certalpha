import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { fileURLToPath } from 'node:url'

const server = await createServer({root:fileURLToPath(new URL('.',import.meta.url)),configFile:false,
  server:{middlewareMode:true,hmr:false,ws:false},appType:'custom',optimizeDeps:{noDiscovery:true}})
try {
  const {StudyReport} = await server.ssrLoadModule('/src/pages/AutoResearch.tsx')
  const tasks = ['low_vol-17-B','low_vol-29-B']
  const rows = tasks.flatMap(task => [
    {id:task+'/0',decision:{status:'baseline'}},
    {id:task+'/1',edit:'window=12',decision:{status:'keep',root_net_delta:.001},
      code:{expression:'test',curve:'linear',condition:'none'}},
    {id:task+'/2',decision:{status:'failed',reason:'HTTPError'}}
  ])
  const selected = Object.fromEntries(tasks.map(t=>[t,{candidate:t+'/1',audit:{status:'keep',root_net_delta:.002}}]))
  const study = {id:'example',stage:'探索',generator:'model',state:'done',verified:true,tasks,rows,selected,
    usage:{sent:0,matched:0,failed:0,known:0},budget:2,contrasts:{'E-F':{cycles:35}}}
  const render = patch => renderToStaticMarkup(createElement(StudyReport,{s:{...study,...patch},jump:()=>{}}))
  const done = render({})
  const expanded = render({contract_version:'v2.18', generator:'rules', productivity:{
    assigned:10, evaluated:10, unique:10, per_100:100, insufficient:0, duplicate_formula:0,duplicate_targets:0,
    sources:{model:{},rule:{unique:10},reserve:{}},
    diversity:{separated:8,close:2,unknown:0,allocations:{},blocks:[],separated_by_task:{},
      routing:{source:{attempts:3,separated:2,mechanisms:0},edit:{attempts:7,separated:6,mechanisms:1}},
      mechanism_counts:{source_range:3},mechanism_names:{source_range:'日内分歧'},mechanism_candidates:{}}}})
  for(const text of ['预算用在了哪里','扩展信息','持仓可区分','日内分歧','首次覆盖前留空']){
    assert.ok(expanded.includes(text),text)
  }
  const novelty = render({contract_version:'v2.15', generator:'rules', productivity:{
    assigned:4, evaluated:4, unique:3, per_100:75, insufficient:1, duplicate_formula:0,duplicate_targets:0,
    sources:{model:{},rule:{unique:3},reserve:{}},
    diversity:{separated:3,close:0,unknown:1,allocations:{},blocks:[],separated_by_task:{},
      novelty:{screened:3,reasons:{component_not_beaten:1,novelty_inconclusive:1,development_thresholds_met:1},
        deferred:['example'],component_tests:12}}}})
  for(const text of ['初筛通过 3 个，最终保留 1 个','成分增量不足淘汰 1 个','证据不足暂缓 1 个','附加 12 项成分比较']){
    assert.ok(novelty.includes(text),text)
  }
  const branches = ['low_vol-17-E','low_vol-29-E']
  const failed = {budget:11,tasks:branches,rows:branches.flatMap(t=>[
    {id:t+'/0',decision:{status:'baseline'}},
    ...[1,2,3].map(i=>({id:t+'/'+i,decision:{status:'failed',reason:'HTTPError'}}))
  ]),selected:Object.fromEntries(branches.map(t=>[t,{
    candidate:t+'/0',spent:3,stop:'failed_streak',stop_label:'暂停该分支'
  }]))}
  assert.doesNotMatch(render(failed),/轮未使用/)
  const early = render({...failed,stop_policy:{version:'branch-stop/v1',failures:3,windows:4,discards:5,insufficient:3}})
  assert.match(early,/2 个分支提前停止 · 16 轮未使用/)
  assert.match(early,/暂停该分支/)
  assert.doesNotMatch(done,/轮未使用/)
  const {WorkspacePath} = await server.ssrLoadModule('/src/components/IterationTree.tsx')
  const node={id:'a',name:'原版',kind:'prescreen',edit:'基线',expression:'rank(close)',status:'rejected',criteria:[]}
  const path=renderToStaticMarkup(createElement(WorkspacePath,{path:{nodes:[node,
    {...node,id:'b',parent:'a',name:'修订',edit:'窗口 5 → 10 日',reservation:12,
      criteria:[{metric:'rankic',op:'gt',threshold:0,delta:-.01,status:'被否证'}]}],
    notices:[],reserved:1,unknown:1},current:'b',jump:()=>{}}))
  for(const token of ['来自版本 1','预算登记 #12','被否证','已核实探索登记 1 次','只看当前路径'])assert.ok(path.includes(token),token)
  for(const part of ['2 个分支通过历史复核，去重后 1 个公式','4 / 4 次尝试已结束','收到 2 次回测判断',
    '模型服务请求失败 2 次','共同周期 35 期，证据不足','20.00 bp','回看窗口 2 次']){
    assert.ok(done.includes(part),part)
  }
  const changed = rows.map(r=>r.id===tasks[1]+'/1'?{...r,code:{...r.code,curve:'clip'}}:r)
  assert.match(render({rows:changed}),/去重后 2 个公式/)
  const shared = ['low_vol-17-A','low_vol-17-C','low_vol-29-E']
  const overlap = {tasks:shared,rows:shared.map(t=>({...rows[1],id:t+'/1'})),selected:{},verified:false,state:'running'}
  assert.match(render(overlap),/开发期保留 3 次，去重后 1 个公式/)
  assert.match(render(overlap),/模型组保留 1 个不同公式，其中 1 个也被规则组保留/)
  assert.match(render({...overlap,rows:[...overlap.rows,{...rows[1],id:'low_vol-29-E/2',code:{...rows[1].code,curve:'clip'}}]}),/模型组保留 2 个不同公式，其中 1 个也被规则组保留/)
  assert.doesNotMatch(render({...overlap,generator:'rules'}),/模型组保留/)
  assert.doesNotMatch(render({...overlap,rows:[{...rows[1],code:undefined}]}),/去重后 0 个公式/)
  const limited={contract_version:'v2.8',contrasts:{'E-F':{cycles:64,low_coverage:['E'],mean_bp:99}}}
  assert.match(render(limited),/E 组有效回执不足 90%/)
  assert.doesNotMatch(render(limited),/99\.00 bp/)
  const coverage=matched=>render({...limited,arms:{E:{attempts:40},F:{attempts:40}},
    review:{arms:{E:{matched},F:{matched:40}}},contrasts:{'E-F':{cycles:70,mean_bp:11}}})
  assert.doesNotMatch(coverage(35),/11\.00 bp/)
  assert.match(coverage(36),/11\.00 bp/)
  const negative=render({selected:Object.fromEntries(tasks.map(t=>[t,{candidate:t+'/1',audit:{status:'discard',root_net_delta:-.0011}}]))})
  assert.match(negative,/2 个分支在复核期都低于同期基线/)
  assert.match(negative,/10\.00 bp<\/td><td>-11\.00 bp/)
  assert.doesNotMatch(render({rows:[]}),/去重后/)
  const live={verified:false,selected:{},state:'running',rows:[rows[0],{id:tasks[0]+'/1'}]}
  assert.match(render(live),/0 \/ 4 次尝试已结束/)
  assert.match(render(live),/尚无历史复核结论/)
  assert.match(render({...live,state:'cancelled'}),/研究已停止/)
  assert.match(render({...live,state:'failed'}),/记录未核验/)
  assert.doesNotMatch(render({verified:false,state:'failed'}),/个分支通过历史复核/)
  assert.match(render({tasks:[],rows:[],selected:{},verified:false,state:'running'}),/尚无历史复核结论/)
  assert.match(render({selected:{[tasks[0]]:{candidate:tasks[0]+'/0',audit:{status:'unchanged'}}},
    tasks:[tasks[0]]}),/所有分支都沿用基线/)
  const {ResearchGuide,RoundGuide}=await server.ssrLoadModule('/src/pages/ResearchGuide.tsx')
  const guide=patch=>renderToStaticMarkup(createElement(ResearchGuide,{
    s:{...study,...patch},jump:()=>{},describe:t=>t,edit:()=>''}))
  assert.match(guide({}),/研究日志/)
  assert.match(guide({}),/个版本/)
  assert.match(render({contract_version:'v2.13'}),/单因子 Top20 净收益与单式 RankIC/)
  assert.doesNotMatch(render({contract_version:'v2.13'}),/探索组合净增量|趋势合成 Top20/)
  assert.match(guide({verified:false,state:'failed',activity:[{kind:'RESULT',seq:5,row:rows[1].id}]}),/运行中断/)
  assert.match(guide({verified:false,state:'unconfirmed'}),/运行状态待确认/)
  assert.match(guide({activity:[{kind:'AUDIT',seq:9,row:rows[1].id,task:tasks[0]}]}),/历史复查/)
  const story=(row)=>renderToStaticMarkup(createElement(RoundGuide,{
    s:study,row,rows:[row],select:()=>{},explain:'',edit:'回看 10 日'}))
  const change={id:tasks[0]+'/1',parent:tasks[0]+'/0',edit:'window=10'}
  assert.match(story(change),/还没有写入结果/)
  const review=story({...change,decision:{status:'discard',reason:'net_gain_below_minimum',root_net_delta:.00002}})
  for(const text of ['为什么这样做','实际做了什么','0.0020 个百分点','0.05 个百分点','没有记录修改动机'])assert.ok(review.includes(text),text)
  assert.match(render({selected:{[tasks[0]]:{candidate:tasks[0]+'/1',audit:{status:'discard'}}},
    tasks:[tasks[0]]}),/没有新公式通过历史复核/)
  const {LayerPanel,RoundLayers}=await server.ssrLoadModule('/src/pages/AutoResearchLayers.tsx')
  const {loadLayers}=await server.ssrLoadModule('/src/pages/autoResearchEvidence.ts')
  const code={expression:'a',condition:'none',curve:'linear'}
  const baseCode={...code,expression:'root'}
  const single={status:'keep',rank_ic:.021,root_net_delta:.001,n_pairs:70,n_scheduled:77,n_ic:375}
  const blend={...single,status:'discard',root_net_delta:-.002}
  const match={single:.001,blend:-.002,change:-.003,n_pairs:66,n_scheduled:77,enough:true}
  const both=v=>({20:v,50:v})
  const layer={single:both(single),blend:both(blend),matched:both(match)}
  const id=tasks[0]+'/1',parent=tasks[0]+'/0'
  const data={schema:'certalpha.layers/v1',id:study.id,search:['D'],audit:['A'],tail:'t',
    rows:{[id]:{code,ast:'a',parent,dev:layer,audit:layer}}}
  const sample={...study,search:['D'],audit_dates:['A'],layers:data,layer_tail:'t',
    rows:[{id:parent,code:baseCode},{id,code,parent,decision:{status:'discard'}}]}
  assert.equal(await loadLayers(sample),data)
  assert.equal(await loadLayers({...sample,verified:false}),null)
  for(const patch of [{layer_tail:'wrong'},{search:['X']},{rows:[]},{selected:{}},{id:'wrong'}])
    assert.equal((await loadLayers({...sample,...patch})).error,'invalid_layer_evidence')
  const panel=patch=>renderToStaticMarkup(createElement(LayerPanel,{study:{...sample,...patch},title:()=>id,jump:()=>{}}))
  assert.match(panel({}),/仅单因子达标/)
  assert.match(panel({}),/-30\.00 bp/)
  assert.match(panel({layers:null}),/暂无独立/)
  assert.match(panel({layers:{error:'bad'}}),/已隐藏/)
  assert.equal(panel({verified:false}),'')
  assert.match(renderToStaticMarkup(createElement(RoundLayers,{layers:data,id})),/复核 · 组合 Top50/)
  match.enough=false
  assert.doesNotMatch(panel({}),/-30\.00 bp/)
  console.log('AutoResearch report and independent layer checks passed')
} finally {
  await server.close()
}
