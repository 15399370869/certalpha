/*!
 * RetryBackoff from DeepSeek Harness, Copyright (c) 2026 DeepSeek (MIT).
 * https://github.com/deepseek-ai/deepseek-harness/blob/bb6cdc38265d7e445b9ae6e18ff025cc918a9b87/packages/experimental/liveshare/src/owner-gateway/retry-backoff.ts
 * Full license in /LICENSE-DEEPSEEK-HARNESS.txt. The stream lifecycle adapts
 * packages/api/gateway/src/client/remote-stream.ts to browser EventSource.
 */
export interface RetryBackoff {
  /** Delay to wait before the next attempt. */
  readonly delayMs: number
  /** Attempts since the last stable connection. */
  readonly attempt: number
}

/** Delay before the first reconnect in a sequence; also the schedule of one not yet proven stable. */
const INITIAL_RETRY_DELAY_MS = 500

/** Schedule of a connection that has not (yet) proven itself stable. */
export const INITIAL_RETRY_BACKOFF: RetryBackoff = { delayMs: INITIAL_RETRY_DELAY_MS, attempt: 0 }

const RETRY_STABLE_MS = 30_000
const MAX_DELAY_MS = 8000

export function retryBackoffNext(state: RetryBackoff, maxDelayMs: number): RetryBackoff {
  return { delayMs: Math.min(state.delayMs * 2, maxDelayMs), attempt: state.attempt + 1 }
}

/**
 * Schedule for a connection that has proven itself stable.
 * @returns The schedule's first entry, so the next failure is retried promptly.
 */
export function retryBackoffSettled(): RetryBackoff {
  return INITIAL_RETRY_BACKOFF
}


type Frame = {
  turn: string
  seq: number
  op: 'replace' | 'append'
  status: string
  quoteRevision?: number
  text: string
}

export type LiveReply = { text: string; reconnecting: boolean; complete: boolean }

/** A physical reconnect consumes a baseline. It never sends a model request. */
export function subscribeChatTurn(
  sessionId: string, turnId: string,
  changed: (state: LiveReply) => void,
  refreshSnapshot: () => void,
) {
  let source: EventSource | null = null
  let timer: ReturnType<typeof setTimeout> | undefined
  let watchdog: ReturnType<typeof setTimeout> | undefined
  let generation = 0
  let disposed = false
  let backoff = retryBackoffSettled()
  let text = ''
  let seq = -1
  let quoteRevision = 0

  const detach = () => {
    generation++
    clearTimeout(timer)
    clearTimeout(watchdog)
    source?.close()
    source = null
  }
  const open = () => {
    if (disposed || typeof EventSource !== 'function') return
    const current = ++generation
    let acceptedAt: number | null = null
    const active = () => !disposed && current === generation
    const lost = () => {
      if (!active()) return
      detach()
      if (acceptedAt !== null && Date.now() - acceptedAt >= RETRY_STABLE_MS) {
        backoff = retryBackoffSettled()
      }
      changed({ text, reconnecting: true, complete: false })
      timer = setTimeout(open, backoff.delayMs)
      backoff = retryBackoffNext(backoff, MAX_DELAY_MS)
    }
    const alive = () => {
      if (!active()) return
      clearTimeout(watchdog)
      watchdog = setTimeout(lost, 25_000)
    }
    try {
      source = new EventSource('/api/workspace/chat/' + encodeURIComponent(sessionId) +
        '/stream/' + encodeURIComponent(turnId))
    } catch { lost(); return }
    alive()
    source.onerror = lost
    source.addEventListener('ping', alive)
    source.onmessage = ({data}) => {
      if (!active()) return
      let item: Frame
      try { item = JSON.parse(data) } catch { lost(); return }
      if (!item || item.turn !== turnId || !Number.isSafeInteger(item.seq) || item.seq < 0 ||
          typeof item.text !== 'string' || !['append', 'replace'].includes(item.op) ||
          !['running', 'done', 'error', 'stopped', 'stale'].includes(item.status)) {
        lost()
        return
      }
      if (item.status !== 'running') {
        detach()
        if (item.status !== 'done') text = ''
        changed({ text, reconnecting: false, complete: true })
        refreshSnapshot()
        return
      }
      if (acceptedAt === null && item.op !== 'replace') { lost(); return }
      if (item.seq < seq || (item.seq === seq && acceptedAt !== null)) return
      acceptedAt ??= Date.now()
      alive()
      seq = item.seq
      // A new passage is readable before the final model call. A reconnect
      // or a later text frame must not trigger a second snapshot for it.
      const revision = item.quoteRevision ?? 0
      if (Number.isSafeInteger(revision) && revision > quoteRevision) {
        quoteRevision = revision
        refreshSnapshot()
      }
      text = item.op === 'replace' ? item.text : text + item.text
      changed({ text, reconnecting: false, complete: false })
    }
  }
  open()
  return () => { disposed = true; detach() }
}
