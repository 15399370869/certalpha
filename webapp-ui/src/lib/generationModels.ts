import { useEffect, useState } from 'react'
import { api } from './api.ts'

type Choices = { current: string; models: string[]; source?: string }
const empty: Choices = { current: '', models: [] }
function modelIds(current: unknown, models: unknown) {
  const list = [current, ...(Array.isArray(models) ? models : [])]
  return [...new Set(list.filter((m): m is string => typeof m === 'string' && !!m.trim()).map(m => m.trim()))]
}
let cache: { expires: number; settings: Promise<Choices>; discovered: Promise<Choices> } | undefined
const changed = 'certalpha:provider-updated'

export function refreshGenerationModels() {
  cache = undefined
  window.dispatchEvent(new Event(changed))
}

// Several generation controls may share a page. Use one request pair and show the
// configured IDs immediately, even if the gateway omits them or discovery fails.
export function generationChoices() {
  if (!cache || cache.expires < Date.now()) {
    const settings = api.llmSettings().then(s => ({
      current: typeof s.model === 'string' ? s.model.trim() : '',
      models: modelIds(s.model, s.models),
    })).catch(() => empty)
    const discovered = Promise.all([settings, api.chatModels().catch(() => null)]).then(([local, found]) => {
      if (!found) return local
      const current = typeof found.current === 'string' && found.current.trim() || local.current
      const models = [...new Set([...local.models, ...modelIds(current, found.models)])]
      return { current, models, source: found.source }
    })
    cache = { expires: Date.now() + 60000, settings, discovered }
  }
  return cache
}

export function useGenerationModels() {
  const [options, setOptions] = useState<Choices>(empty)
  useEffect(() => {
    let revision = 0
    const refresh = () => {
      const id = ++revision
      const next = generationChoices()
      for (const result of [next.settings, next.discovered]) {
        void result.then(list => { if (id === revision) setOptions(list) })
      }
    }
    refresh()
    window.addEventListener(changed, refresh)
    window.addEventListener('focus', refresh)
    return () => {
      ++revision
      window.removeEventListener(changed, refresh)
      window.removeEventListener('focus', refresh)
    }
  }, [])
  return options
}
