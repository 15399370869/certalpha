import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { extractExpression, extractExpressions, resolveChatModel } from './chatExpression.ts'
const e = 'rank(-abs(resi(abs(close/delay(close,1)-1),ts_mean(volume,20))))'
assert.equal(extractExpression('名称 `A`\n```python\n'+e+'\n```'),e)
assert.equal(extractExpression('```\nrank(\n -ts_delta(close, 21)\n)\n```'), 'rank(-ts_delta(close,21))')
assert.equal(extractExpression('变量 `close/delay(close,1)-1`\n因子公式：`rank(ts_mean(close,20))`'), 'rank(ts_mean(close,20))')
const long='rank('+Array(40).fill('ts_mean(close,20)').join('+')+')'
assert.equal(extractExpression('`'+long+'`'),long)
assert.equal(extractExpression('这里没有表达式'), null)
assert.equal(extractExpression('`rank(close`'),null)
assert.equal(extractExpression('`p.shift(-1)/p-1`'),null)
assert.deepEqual(extractExpressions('A: `rank(close)`\nB: `rank(volume)`'), ['rank(close)','rank(volume)'])
assert.equal(resolveChatModel('', '', 'mimo-v2.6-flash'),'mimo-v2.6-flash')
assert.equal(resolveChatModel('', 'session-model', 'default'),'session-model')
assert.equal(resolveChatModel('chosen', 'session-model', 'default'),'chosen')
assert.equal(resolveChatModel('', '', ''),undefined)
if (process.argv[2]) {
 const fixture=JSON.parse(readFileSync(process.argv[2], 'utf8'))
 const assistants=fixture.messages.filter(m=>m.role==='assistant')
 assert.ok(extractExpressions(assistants[0].text).length > 0)
 assert.equal(extractExpression(assistants.at(-1).text),null)
 console.log('Real conversation: first reply has expressions; last reply has none.')
}
console.log('PASS expression discovery and model priority regressions')
