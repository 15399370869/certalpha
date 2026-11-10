import assert from 'node:assert/strict'
import {buildStrategyTask,emptyStrategyDraft} from './strategyTask.ts'
const draft={...emptyStrategyDraft(), stocks:'600519，000858',date:'2022-04-22',analysisDate:'2022-04-22'}
assert.deepEqual(buildStrategyTask(draft).stocks,['600519','000858'])
assert.equal(buildStrategyTask(draft).as_of,'2022-04-22T08:00:00.000Z')
for(const changes of [{stocks:'600519,600519'},{date:''},{horizon:0},{strategies:[]},{strategies:['bad']},{stocks:'AAPL'}])
  assert.throws(()=>buildStrategyTask({...draft,...changes}))
console.log('Strategy scope validation and timezone checks passed')
assert.equal(buildStrategyTask({...draft,analysisDate:'2022-04-25'}).as_of,'2022-04-25T08:00:00.000Z')
assert.throws(()=>buildStrategyTask({...draft,analysisDate:'2022-04-21'}))
