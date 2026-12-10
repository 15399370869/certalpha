import test from 'node:test'
import assert from 'node:assert/strict'
import { splitAnnualBars } from './src/lib/annualBars.ts'
const row=(day,open,close,volume)=>({date:'2026-04-'+day,open,close,high:Math.max(open,close),low:Math.min(open,close),volume})
test('separates date-only disclosure, keeps actual share units and open-close base',()=>{
 const g=splitAnnualBars([row(20,10,12,200),row(22,13,15,400),row(23,16,12,900),row(24,11,10,100)],'2026-04-23')
 assert.deepEqual(g.map(s=>s.label),['披露前','披露当日','披露后'])
 assert.deepEqual([g[0].change,g[0].volume,g[0].average],[50,600,300])
})
test('weekend release creates no fake daily bar',()=>{
 assert.deepEqual(splitAnnualBars([row(24,10,11,1),row(27,11,12,2)],'2026-04-25').map(s=>s.label),['披露前','披露后'])
})
test('rejects missing values and duplicate trading days',()=>{
 assert.throws(()=>splitAnnualBars([row(22,10,11,null)]))
 assert.throws(()=>splitAnnualBars([row(22,10,11,1),row(22,10,11,1)]))
})
