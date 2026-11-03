import assert from 'node:assert/strict'
import { answerKind, replyContext, safeSourceUrl } from './answerPresentation.ts'
const user = { role: 'user', text: '为什么没通过', ts: '2026-11-02T10:00:00Z' }
const reply = { role: 'assistant', text: '尚未核验 [1]', ts: '2026-11-02T10:00:05Z' }
const messages = [user, reply]
const source = { n: 1, title: '原始记录', url: 'https://example.com/a', excerpt: '摘录' }
const event = { type: 'sources', ts: '2026-11-02T10:00:02Z', items: [source] }
assert.equal(answerKind(user.text), '问题诊断')
assert.equal(answerKind('IC 是什么意思'), '概念解释')
assert.equal(answerKind('当前进度'), '进展说明')
assert.equal(answerKind('比较因子效果'), '结果分析')
assert.equal(answerKind('生成因子'), '因子假设')
assert.equal(answerKind('你好'), '回答')
assert.deepEqual(replyContext(reply, messages, [event]).sources, [source])
assert.deepEqual(replyContext(reply, messages, [{ ...event, ts: '2026-11-02T09:59:59Z' }]).sources, [])
assert.deepEqual(replyContext(reply, messages, [{ ...event, ts: user.ts }]).sources, [])
assert.deepEqual(replyContext(reply, messages, [{ ...event, ts: '2026-11-02T10:00:06Z' }]).sources, [])
assert.deepEqual(replyContext(reply, messages, [{ ...event, ts: 'invalid' }]).sources, [])
assert.equal(safeSourceUrl('javascript:alert(1)'), undefined)
assert.equal(safeSourceUrl('file:///C:/private'), undefined)
assert.deepEqual(replyContext(reply, messages, [{ ...event, items: [{ ...source, url: 'data:text/html,x' }] }]).sources, [])
assert.deepEqual(replyContext(reply, messages, [event, { ...event, ts: '2026-11-02T10:00:03Z', items: [] }]).sources, [])
console.log('PASS answer routing, per-reply evidence isolation and safe links')
