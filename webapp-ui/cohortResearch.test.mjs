import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { fileURLToPath } from 'node:url'

const server = await createServer({root:fileURLToPath(new URL('.',import.meta.url)),configFile:false,
  server:{middlewareMode:true,hmr:false,ws:false},appType:'custom',optimizeDeps:{noDiscovery:true}})
try {
  const {CohortResults} = await server.ssrLoadModule('/src/pages/CohortResearch.tsx')
  const group = group=>({group,status:'keep',reason:'passed',costs:{net_bp:20,lower_bp:-3,upper_bp:28,pairs:80},
    structure:{},style:{r2:.22,reason:'residual_positive'},flags:['统计不稳定'],controls:{},
    stress:{status:'insufficient',scenarios:[]},peers:{single:{id:'root/volume',overlap:.45}}})
  const id='v2.23-269-3'
  const trial={id,route:'rebuild',name:'成交量稳定性',consensus:'keep',window:20,basis:'consensus',
    prior:{explore:{attempts:2,credit:1}},trigger:{source:'v2.23-269-2',stock_group:2,
      observation:'合成 IC 失效',failed_gate:'composite_ic_guard_failed'},retest:{recovered:false},
    skipped:[{match:'equivalent_formula',source:'abcd',evidence:[{group:3,reason:'negative_both_halves'}]}],
    groups:[group(1),group(2),group(3)],checks:{15:group(15),16:group(16),later:group(1)}}
  const arm={slots:80,mechanisms:34,consensus:4,selected:[id],passed:[id],history:[],per100:1.25,
    rebuilt:12,recovered:0,rebuilt_consistent:0,memory_blocks:1,event_consistent:0}
  const compare={versions:{'v2.23':{mechanisms:['x'],joint:[],pressure:[],routes:{}}},
    comparisons:[{reference:'v2.22',target:'v2.23',improved:false,pairs:[
      {seed:263,slots:80,before:1,after:2,delta:1},{seed:269,slots:80,before:2,after:1,delta:-1}]}]}
  const render=(options={})=>renderToStaticMarkup(createElement(CohortResults,{data:{
    verified:true,summary:{opened:true,slots:80,memory:{blocked:1},arms:{'v2.23-269':arm}},
    comparison:compare,trials:{'v2.23-269':[trial]},...options}}))
  const ready=render()
  for(const expected of ['未能在每个配对种子上','跨种子去重','双组通过 1 种机制','第 2 组的反例',
    '查看原假说','前后半段 IC 均为负','45.0%','验证 15','验证 16','后段复核','额外交易压力检验为“暂缓”']){
    assert.ok(ready.includes(expected),expected)
  }
  assert.equal(render({verified:false}),'')
  const closed=render({summary:{opened:false,slots:80,memory:{blocked:0},arms:{'v2.23-269':{
    ...arm,passed:null,history:null,per100:null}}},comparison:undefined,trials:{'v2.23-269':[{...trial,checks:{}}]}})
  assert.ok(closed.includes('未打开验证组'))
  assert.doesNotMatch(closed,/验证 15|验证 16|每个配对种子|后段复核/)
  console.log('Verified cross-stock workbench, closed evidence, paired counts and stress warnings')
} finally {
  await server.close()
}
