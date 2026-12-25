export const PAGES = ['autoresearch', 'multifactor', 'market', 'home', 'chat', 'lab', 'runs', 'history', 'rag', 'task', 'evidence', 'paper', 'usage'] as const
export type PageId = typeof PAGES[number]
export type WorkspaceRoute = { page: PageId; runId: string | null }

const DEFAULT_ROUTE: WorkspaceRoute = { page: 'chat', runId: null }
export function readRoute(href: string): WorkspaceRoute {
  const params = new URL(href).searchParams
  const page = params.get('page') as PageId | null
  if (!page || !PAGES.includes(page) || ['home', 'lab', 'evidence', 'usage'].includes(page)) return { ...DEFAULT_ROUTE }
  const candidate = params.get('runId')
  const runId = candidate && /^[A-Za-z0-9_.-]{1,160}$/.test(candidate) ? candidate : null
  if (page === 'task' && !runId) return { ...DEFAULT_ROUTE }
  return { page, runId: ['task', 'runs', 'history', 'autoresearch'].includes(page) ? runId : null }
}

export function routeUrl(href: string, route: WorkspaceRoute): string {
  const url = new URL(href)
  if (url.searchParams.get('page') !== route.page && ['#confirmation-queue', '#validation', '#records', '#workspace-main'].includes(url.hash)) url.hash = ''
  url.searchParams.set('page', route.page)
  if (route.runId && ['task', 'runs', 'history', 'autoresearch'].includes(route.page)) url.searchParams.set('runId', route.runId)
  else url.searchParams.delete('runId')
  return url.href
}

/** UI navigation pushes; reload/popstate only normalizes the current entry. */
export function writeRoute(browser: Pick<Window, 'location' | 'history'>, route: WorkspaceRoute, replace = false): WorkspaceRoute {
  const normalized = readRoute(routeUrl(browser.location.href, route))
  const href = routeUrl(browser.location.href, normalized)
  if (href !== browser.location.href) {
    browser.history[replace ? 'replaceState' : 'pushState'](browser.history.state, '', href)
  }
  return normalized
}
