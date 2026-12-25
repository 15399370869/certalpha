import { useEffect, useState } from 'react'

export type IndexItem = {
  id: string; name: string; code: string; start: string; end: string
  blocked?: string[]; currency?: 'USD'
}
type Catalog = { indices: IndexItem[]; source: string; snapshot_sha256: string }

export function useIndexCatalog() {
  const [indices, setIndices] = useState<IndexItem[]>([])
  const [catalogError, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/workspace/index-backtest/catalog', {
      method: 'POST', headers: {'Content-Type':'application/json'}, signal: controller.signal,
      body: JSON.stringify({pit_source:'v1.2', web:true}),
    }).then(async response => {
      if (!response.ok) throw Error('暂时无法加载逐日成分目录')
      const catalog: Catalog = await response.json()
      const domestic = catalog.indices.filter(x => x.currency !== 'USD')
      if (catalog.source !== 'index-pit-v1.2' || new Set(domestic.map(x => x.code)).size !== 10 ||
          domestic.some(x => !x.start || !x.end || !Array.isArray(x.blocked))) {
        throw Error('十指数 v1.2 目录不完整，请刷新后重试')
      }
      if (!controller.signal.aborted) setIndices(catalog.indices)
    }).catch(e => { if (!controller.signal.aborted) setError(String(e.message ?? e)) })
    return () => controller.abort()
  }, [])
  return { indices, catalogError }
}

export function indexNotice(index: IndexItem | undefined, start: string, end: string) {
  if (!index || index.currency === 'USD') return ''
  const gaps = index.blocked?.filter(day => day >= start && day <= end) ?? []
  const window = '日终成分 v1.2 · 联合数据 ' + index.start + ' 至 ' + index.end + '。'
  if (gaps.length) return window + ' 所选区间有 ' + gaps.length + ' 个成分待核日，首日为 ' + gaps[0] + '，请调整区间。'
  if (end > index.end || end < index.start) return window + ' 结束日期超出可用范围，请调整。'
  return window
}
