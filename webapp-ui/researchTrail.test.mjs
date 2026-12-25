import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { fileURLToPath } from 'node:url'

const server=await createServer({root:fileURLToPath(new URL('.',import.meta.url)),
  server:{middlewareMode:true,hmr:false},appType:'custom',optimizeDeps:{noDiscovery:true}})
try {
  const {ResearchTrail}=await server.ssrLoadModule('/src/components/ResearchTrail.tsx')
  const factor={name:'示例',expression:'rank(close)',params:{}}
  const parent={factor,runId:'p'}
  const snap={kind:'prescreen',status:'rejected',factor,runId:'c',branch_feedback:{
    parent_id:'p',rows:[{status:'被否证'}],paired:{dates:20,cells:599,rankic_delta:0,original_dates:[21,20]}},
    campaign:{observed_tests:2,remaining:0,repeat_count:1,unique_formulas:1,descriptive_bonferroni:null}}
  // The server now supplies iteration_path. Keep the cycle case in the same wire shape.
  const render=(value,rows)=>{
    const nodes=rows.map(row=>({id:row.runId,parent:row.branch_feedback?.parent_id??null,
      kind:'prescreen',status:row.status??'success',name:row.factor.name,expression:row.factor.expression,
      criteria:(row.branch_feedback?.rows??[]).map(rule=>({...rule,metric:'rankic',op:'gt',threshold:0,delta:0}))}))
    const iteration_path={nodes,reserved:2,unknown:0,notices:[]}
    return renderToStaticMarkup(createElement(ResearchTrail,{snap:{...value,iteration_path},jump:()=>{}}))
  }
  const html=render(snap,[parent,snap])
  for(const fragment of ['20 个共同交易日','599 个证券日','因子迭代路径','被否证','家族剩余额度 0','0.000000']){
    assert.ok(html.includes(fragment),fragment)
  }
  assert.ok(render({...snap,campaign:null,branch_feedback:null},[snap]).includes('没有可核实的共同样本'))
  const cycle={...parent,branch_feedback:{parent_id:'c',rows:[]}}
  const cyclic=render(snap,[cycle,snap])
  assert.ok(cyclic.includes('2 个节点'))
  assert.ok(cyclic.includes('部分版本的父子关系无法核对'))
} finally {
  await server.close()
}
