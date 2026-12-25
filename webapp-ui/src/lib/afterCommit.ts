/** Start external work after the current effect flush. Strict Mode replays and
 * superseded renders cancel pending starts. Started work keeps its cleanup. */
export function afterCommit(start: () => void | (() => void)) {
  let cancelled = false
  let cleanup: void | (() => void)
  queueMicrotask(() => {
    if (!cancelled) cleanup = start()
  })
  return () => {
    cancelled = true
    cleanup?.()
  }
}
