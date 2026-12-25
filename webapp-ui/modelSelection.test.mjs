import assert from 'node:assert/strict'
import { test } from 'node:test'
import { api } from './src/lib/api.ts'
import { generationChoices } from './src/lib/generationModels.ts'

test('incomplete settings and missing discovery IDs never break the model list', async t => {
  const now = Date.now()
  const clock = t.mock.method(Date, 'now', () => now)
  const local = t.mock.method(api, 'llmSettings', async () => ({}))
  const remote = t.mock.method(api, 'chatModels', async () => ({current: '', models: []}))
  const empty = generationChoices()
  assert.equal(generationChoices(), empty)
  assert.equal((await empty.settings).current, '')
  assert.deepEqual((await empty.discovered).models, [])
  assert.equal(local.mock.callCount(), 1)
  assert.equal(remote.mock.callCount(), 1)
  clock.mock.mockImplementation(() => now + 61000)
  local.mock.mockImplementation(async () => ({model:'V4', models:['V4.1', 'V4', null, '']}))
  remote.mock.mockImplementation(async () => ({current:'V4', models:['V4', 'another']}))
  assert.deepEqual((await generationChoices().discovered).models, ['V4','V4.1','another'])
  clock.mock.mockImplementation(() => now + 122000)
  remote.mock.mockImplementation(async () => { throw Error('offline') })
  assert.deepEqual((await generationChoices().discovered).models, ['V4','V4.1'])
})

test('the selected ID travels on each generation request, defaults stay unset', async t => {
  const model = 'deepseek-v4.1-flash'
  const sent = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(init.method, 'POST')
    sent.push([url, JSON.parse(init.body)])
    return new Response('{}', { status: 200 })
  })
  const cases = [
    ['chat', choice => api.chatSend('test', 'ok', choice, 'nonce')],
    ['chat/notes', choice => api.askNote('sid', 'msg', { question: 'example' }, choice)],
    ['parent-selection', choice => api.chooseParent('source', 'scope', 'family', 'v', 'goal', choice)],
    ['subagents/stock-analysis', choice => api.analyzeStock('test', {taskId: 'id', snapshotSha256: 'hash'}, choice)],
    ['factor-review', choice => api.independentReview({expression: 'close'}, choice)],
    ['rag/reader/start', choice => api.ragReaderStart('paper.md', 1, choice)],
    ['rag/ingestion-note/start', choice => api.ragIngestionNote('paper.md', choice)],
    ['rag/summarize', choice => api.ragSummarize('paper.md', choice)],
    ['rag/crawl', choice => api.ragCrawl('arxiv', 'topic', '', 5, choice)],
  ]
  for (const [route, send] of cases) {
    await send(model)
    const [path, body] = sent.at(-1)
    assert.equal(path, '/api/workspace/' + route)
    assert.equal(body.model, model, route)
    await send(undefined)
    const { model: _, ...evidence } = body
    assert.deepEqual(sent.at(-1)[1], evidence)
  }
  await api.llmTest({ provider: 'campus', model: 'default', endpoint: 'https://model.example.test' }, model)
  assert.equal(sent.at(-1)[1].model, 'default')
  assert.equal(sent.at(-1)[1].testModel, model)
  await api.chatSetModel('sid', '')
  assert.deepEqual(sent.at(-1), ['/api/workspace/chat/model', {sessionId:'sid', model:''}])
  await api.startRun('ai_generate', {model})
  assert.equal(sent.at(-1)[1].factor.model, model)
  await api.iterateFactor('parent', {model})
  assert.equal(sent.at(-1)[1].factor.model, model)
})
