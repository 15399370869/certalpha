import { useEffect, useState } from 'react'
import { api, type IntentProbe } from './api'

export function useIntentCheck(factor: Record<string, unknown> | null) {
  const key = factor ? JSON.stringify(factor) : ''
  const [state, setState] = useState<{key: string; value?: IntentProbe; error?: string}>()
  useEffect(() => {
    if (!key) return
    let active = true
    const timer = window.setTimeout(() => api.intentCheck(JSON.parse(key))
      .then(value => { if (active) setState({key, value}) })
      .catch(e => { if (active) setState({key, error: String(e.message || e)}) }), 200)
    return () => {active = false; window.clearTimeout(timer)}
  }, [key])
  return state?.key === key ? state : undefined
}
