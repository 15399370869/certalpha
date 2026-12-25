import assert from 'node:assert/strict'
import { test } from 'node:test'
import { api } from './src/lib/api.ts'
import { subscribeChatTurn, retryBackoffNext, retryBackoffSettled } from './src/lib/chatStream.ts'

test('Harness reconnect delays grow up to the configured limit and reset', () => {
  let state = retryBackoffSettled()
  const delays = []
  for (let i=0; i<8; i++) {
    delays.push(state.delayMs)
    state = retryBackoffNext(state, 8000)
  }
  assert.deepEqual(delays,[500,1000,2000,4000,8000,8000,8000,8000])
  assert.equal(state.attempt,8)
  assert.deepEqual(retryBackoffSettled(), {delayMs:500, attempt:0})
})

test('after a carrier loss, old packets, missing baselines and repeated frames never duplicate text', t => {
  t.mock.timers.enable({apis:['setTimeout','Date']})
  const sources = [], views = []
  const old = globalThis.EventSource
  globalThis.EventSource = class {
    constructor(url) { sources.push(this); this.url=url }
    addEventListener() {}
    close() { this.closed=true }
    emit(seq, text, op='append', status='running', turn='T') {
      this.onmessage({data:JSON.stringify({seq,turn,text,op,status})})
    }
  }
  t.after(() => { globalThis.EventSource = old })
  let done = 0
  const dispose = subscribeChatTurn('sid','T',s=>views.push(s),()=>done++)
  assert.equal(sources[0].url,'/api/workspace/chat/sid/stream/T')
  sources[0].emit(1,'甲','replace')
  sources[0].emit(2,'乙')
  sources[0].emit(2,'乙')
  sources[0].onerror()
  assert.equal(views.at(-1).text,'甲乙')
  assert.ok(views.at(-1).reconnecting)
  assert.ok(sources[0].closed)
  t.mock.timers.tick(500)
  sources[0].emit(3,'旧流')
  sources[1].emit(3,'缺基线')
  assert.ok(sources[1].closed)
  t.mock.timers.tick(1000)
  sources[2].emit(4,'甲乙丙','replace')
  sources[2].emit(5,'丁')
  sources[2].emit(5,'意外字段','append','running','other-turn')
  assert.equal(views.at(-1).text,'甲乙丙丁')
  t.mock.timers.tick(2000)
  sources[3].emit(5,'甲乙丙丁','replace')
  sources[3].emit(6,'','append','done')
  assert.equal(done,1)
  assert.equal(views.at(-1).text,'甲乙丙丁')
  dispose()
  sources[3].onerror()
  t.mock.timers.tick(30000)
  assert.equal(sources.length,4)
})

test('lost chat ACK retries one identical receipt, no replay for refusal or unkeyed requests', async t => {
  const calls = []
  const fetch = t.mock.method(globalThis,'fetch',async (url,init) => {
    calls.push([url,init.body])
    if (calls.length===1) throw new TypeError('connection reset')
    return new Response('{"id":"s","status":"running"}')
  })
  const result = await api.chatSend('s','hello','deepseek-v4.1-flash','receipt')
  assert.equal(result.id,'s')
  assert.equal(calls.length,2)
  assert.deepEqual(calls[1],calls[0])
  fetch.mock.mockImplementation(async () => new Response('{"error":"conflict"}',{status:409}))
  await assert.rejects(api.chatSend('s','hello','m','receipt'), /conflict/)
  assert.equal(fetch.mock.callCount(),3)
  fetch.mock.mockImplementation(async () => { throw new TypeError('disconnected') })
  await assert.rejects(api.chatSend('s','hello','m'))
  assert.equal(fetch.mock.callCount(),4)
})

test('receipt and snapshot timeouts use independent deadlines, never extend model latency', async t => {
  const deadlines = []
  t.mock.method(AbortSignal, 'timeout', ms => {
    assert.equal(ms, 15_000)
    const controller = new AbortController()
    deadlines.push(controller)
    return controller.signal
  })
  const sent = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(init.signal, deadlines.at(-1).signal)
    sent.push({url, body:init.body})
    if (sent.length === 1 || sent.length === 3) {
      deadlines.at(-1).abort(new DOMException('test timeout', 'TimeoutError'))
      throw init.signal.reason
    }
    return new Response('{"id":"s","status":"running"}')
  })
  assert.equal((await api.chatSend('s', 'hello', 'flash', 'receipt')).id,'s')
  assert.equal(deadlines.length, 2)
  assert.ok(deadlines[0].signal.aborted && !deadlines[1].signal.aborted)
  assert.deepEqual(sent[0], sent[1])
  await assert.rejects(api.chatSnapshot('s'))
  assert.equal((await api.chatSnapshot('s')).id,'s')
  assert.equal(sent[3].url,'/api/workspace/chat/s')
  assert.equal(deadlines.length,4)
})

test('a saved quote requests one immediate snapshot, not one per delta or reconnection', t => {
  t.mock.timers.enable({apis:['setTimeout','Date']})
  const old = globalThis.EventSource
  const sources=[]
  globalThis.EventSource=class {
    constructor() { sources.push(this) }
    close() {}
    addEventListener() {}
    emit(seq,quoteRevision,op='append',status='running') {
      this.onmessage({data:JSON.stringify({turn:'turn',seq,op,status,quoteRevision,text:''})})
    }
  }
  t.after(()=>{globalThis.EventSource=old})
  let snapshots=0
  const dispose=subscribeChatTurn('s','turn',()=>{},()=>{snapshots++})
  sources[0].emit(0,0,'replace')
  sources[0].emit(1,1)
  sources[0].emit(2,1)
  assert.equal(snapshots,1)
  sources[0].onerror()
  t.mock.timers.tick(500)
  sources[1].emit(2,1,'replace')
  assert.equal(snapshots,1)
  sources[1].emit(3,2)
  assert.equal(snapshots,2)
  sources[1].emit(4,2,'append','done')
  assert.equal(snapshots,3)
  dispose()
})
