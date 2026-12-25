import assert from 'node:assert/strict'
import { PAGES, readRoute, routeUrl, writeRoute } from './navigation.ts'

// Retired links reopen the chat workspace and drop stale run identifiers.
const chatAliases = ['home', 'lab', 'evidence', 'usage']
for (const page of PAGES) {
  const route = { page, runId: page === 'task' ? 'ws_20261102_ab12' : null }
  const canonical = chatAliases.includes(page) ? { page:'chat', runId:null } : route
  assert.deepEqual(readRoute(routeUrl('http://localhost:8600/', route)), canonical)
}
for (const page of chatAliases) {
  assert.deepEqual(readRoute('http://localhost:8600/?page=' + page + '&runId=ws_123'), { page:'chat', runId:null })
}
for (const suffix of ['', '?page=unknown', '?page=task', '?page=task&runId=..%2Fsecret']) {
  assert.deepEqual(readRoute('http://localhost:8600/' + suffix), { page: 'chat', runId: null })
}
const stack = ['http://localhost:8600/?page=lab']; let at = 0
const browser = {
  location: { get href() { return stack[at] } },
  history: { state: null,
    pushState(_state, _title, href) { stack.splice(at + 1); stack.push(href); at++ },
    replaceState(_state, _title, href) { stack[at] = href },
  },
}
writeRoute(browser, { page: 'task', runId: 'ws_123' })
assert.equal(stack.length, 2)
assert.deepEqual(readRoute(browser.location.href), { page: 'task', runId: 'ws_123' })
writeRoute(browser, readRoute(browser.location.href), true) // refresh must not add history
assert.equal(stack.length, 2)
writeRoute(browser, { page: 'task', runId: 'ws_123' }) // duplicate click
assert.equal(stack.length, 2)
at-- // back
assert.equal(new URL(browser.location.href).searchParams.get('page'), 'lab')
assert.deepEqual(readRoute(browser.location.href), { page:'chat', runId:null })
at++ // forward
assert.equal(readRoute(browser.location.href).runId, 'ws_123')
writeRoute(browser, { page: 'rag', runId: null })
assert.ok(!browser.location.href.includes('runId'))
assert.ok(routeUrl('http://localhost:8600/?other=1#anchor', { page: 'paper', runId: null }).includes('other=1'))
console.log('Navigation: page round trips, invalid URLs, task ID, reload, duplicate click, back/forward passed')
