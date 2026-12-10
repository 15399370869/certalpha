import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { changes, overlap, resolveAccount } from './src/lib/holdingOverlap.ts'
const archive = JSON.parse(fs.readFileSync(new URL('./src/data/holdingOverlap20261209.json', import.meta.url),'utf8'))
const day = (positions, nav=100) => ({positions,nav})
const near = (a,b) => assert.ok(Math.abs(a-b)<1e-10, a+' vs '+b)
test('overlap uses NAV including cash, distinguishes missing from cash-only and disjoint',()=>{
  assert.equal(overlap(day({a:33}),day({b:33})),0)
  assert.equal(overlap(day({}),day({a:20})),0)
  assert.equal(overlap(undefined,day({})),null)
  near(overlap(day({a:80}),day({a:80},200)),.4)
})
test('blend before and after, changing allocations, joint reductions, additions and unchanged stocks',()=>{
  const days=[day({a:5,b:4,c:9,z:4}),day({a:2,b:8,d:10,z:4})]
  const rows=changes(days,[1,1]), get=k=>rows.find(r=>r.code===k)
  near(get('a').pre,.05); near(get('a').post,.035); near(get('a').delta,-.015)
  assert.deepEqual(['a','b','c','d','z'].map(c=>get(c).kind),['共同持有且减轻','共同持有且加重','原组合独有','新增','共同持有且持平'])
  near(changes(days,[3,7]).find(r=>r.code==='a').post,.029)
  const r=changes([...days,day({a:10})],[3,7,10]).find(r=>r.code==='a')
  near(r.pre,.029);near(r.post,.0645)
  assert.equal(changes([days[0],undefined],[1,1]),null)
  assert.equal(changes(days,[0,1]),null)
})
test('requires exact or unique expression and refuses conflicting IDs',()=>{
  const accounts={a:{expression:'x'},b:{expression:'y'},c:{expression:'y'}}
  const lookup=(id,expression)=>resolveAccount(accounts,{id,expression})?.id
  assert.equal(lookup('b','y'),'b');assert.equal(lookup('run','x'),'a')
  assert.equal(lookup('a','y'),undefined);assert.equal(lookup('run','y'),undefined)
})
test('six actual rebalance closes and 103285 real account pairs match 9 December ledger',()=>{
  assert.deepEqual(archive.dates,['2026-11-04','2026-11-11','2026-11-18','2026-11-25','2026-12-02','2026-12-09'])
  const accounts=Object.values(archive.accounts)
  for(const a of accounts) assert.deepEqual(Object.keys(a.snapshots).sort(),archive.dates)
  const latest=accounts.map(a=>a.snapshots[archive.asOf])
  const pairs=latest.flatMap((a,i)=>latest.slice(0,i).map(b=>overlap(a,b))).sort((a,b)=>a-b)
  assert.equal(latest.length,455); assert.equal(pairs.length,103285)
  assert.equal(pairs[51642],0);assert.equal(pairs.filter(v=>v===0).length,58940)
  assert.equal(pairs.filter(v=>v>=.9).length,171);near(pairs.at(-1),.9999901212259525)
  const cash=latest.map(a=>a.positions['603358']??0)
  assert.equal(cash.filter(v=>v>0).length,233)
  near(cash.reduce((a,b)=>a+b)/latest.reduce((a,b)=>a+b.nav,0),.017286580526421225)
  near(cash.reduce((a,b,i)=>a+b/latest[i].nav,0)/455,.01655863714062706)
})
