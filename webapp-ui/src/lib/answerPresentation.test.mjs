import assert from 'node:assert/strict'
import { answerKind, replyContext, replyContexts, safeSourceUrl } from './answerPresentation.ts'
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

// After restarting the workspace the transient events list is empty. Each
// saved question has its own compact source snapshot, without full excerpts.
const first = { n: 1, title: '论文甲', url: source.url, web_read: true }
const saved = { question_index: 0, question_ts: user.ts, events: [{ ...event, items: [first] }] }
const turn = (records, live = []) => replyContexts(messages, live, records).get(reply)
assert.deepEqual(turn([saved]), { question: user.text, sources: [first] })
assert.deepEqual(turn([saved], [event]).sources, [source])
assert.deepEqual(turn([saved], [{ ...event, items: [] }]).sources, [])
assert.deepEqual(turn([{ ...saved, question_index: 1 }]).sources, [])
assert.deepEqual(turn([{ ...saved, question_ts: reply.ts }]).sources, [])
assert.deepEqual(turn([saved, { ...saved, events: [event] }]).sources, [])
assert.deepEqual(turn([{ ...saved, events: [{ ...event, ts: user.ts }] }]).sources, [])
assert.deepEqual(turn([{ ...saved, events: [{ ...event, ts: '2026-11-02T10:00:06Z' }] }]).sources, [])
assert.deepEqual(turn([{ ...saved, events: [{ ...event, items: [{...first, url: 'file:///private'}] }] }]).sources, [])
assert.deepEqual(turn([], [event]).sources, [source])

const user2 = { role: 'user', text: '第二篇呢', ts: '2026-11-02 10:01:00.120' }
const reply2 = { role: 'assistant', text: '第二篇 [1]', ts: '2026-11-02 10:01:02.500' }
const second = { ...first, title: '论文乙', url: 'https://example.com/b' }
const event2 = { ...event, ts: '2026-11-02 10:01:00.465', items: [second] }
const saved2 = { question_index: 2, question_ts: user2.ts, events: [event2, { ...event2, ts: '2026-11-02 10:01:00.530' }] }
const all = [...messages, user2, reply2]
const restored = replyContexts(all, [], [saved2, saved])
assert.deepEqual(restored.get(reply).sources, [first])
assert.deepEqual(restored.get(reply2).sources, [second])
assert.deepEqual(replyContexts(all, [event2], [saved2]).get(reply).sources, [])
assert.deepEqual(replyContexts(all, [], [saved]).get(reply2).sources, [])
console.log('PASS answer routing, per-reply evidence isolation and safe links')
