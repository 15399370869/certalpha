import assert from 'node:assert/strict'
import { PAGES, readRoute, routeUrl, writeRoute } from './navigation.ts'

for (const page of PAGES) {
  const route = { page, runId: page === 'task' ? 'ws_20261102_ab12' : null }
  assert.deepEqual(readRoute(routeUrl('http://localhost:8600/', route)), route)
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
assert.equal(readRoute(browser.location.href).page, 'lab')
at++ // forward
assert.equal(readRoute(browser.location.href).runId, 'ws_123')
writeRoute(browser, { page: 'rag', runId: null })
assert.ok(!browser.location.href.includes('runId'))
assert.ok(routeUrl('http://localhost:8600/?other=1#anchor', { page: 'paper', runId: null }).includes('other=1'))
console.log('Navigation: page round trips, invalid URLs, task ID, reload, duplicate click, back/forward passed')
