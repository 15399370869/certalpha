import assert from 'node:assert/strict'
import { sortSessions, activityLabel, shouldSendOnEnter } from './chatExperience.ts'
const rows = [
  {id:'a',title:'A',preview:'',created:'2026-10-01 00:00:00',last_activity_at:'2026-11-03 10:00:00'},
  {id:'b',title:'B',preview:'',created:'2026-11-01 00:00:00'},
  {id:'c',title:'C',preview:'',created:''},
]
assert.deepEqual(sortSessions(rows,'recent').map(r=>r.id),['a','b','c'])
assert.deepEqual(sortSessions(rows,'title').map(r=>r.id),['a','b','c'])
assert.equal(sortSessions(rows,'oldest').at(-1).id,'b')
assert.deepEqual(rows.map(r=>r.id),['a','b','c'])
assert.match(activityLabel(rows[0]),/^最近活动/)
assert.match(activityLabel(rows[1]),/^创建于/)
assert.equal(activityLabel(rows[2]),'时间未记录')
assert.equal(shouldSendOnEnter('Enter',false,true,13),false)
assert.equal(shouldSendOnEnter('Enter',false,false,229),false)
assert.equal(shouldSendOnEnter('Enter',true,false,13),false)
assert.equal(shouldSendOnEnter('Enter',false,false,13),true)
console.log('11 assertions passed: activity provenance, immutable sorting, IME and newline guards')
