import type { ChatSessionRow } from './api'

export const ATTACHMENT_ACCEPT = '.txt,.md,.csv,.json,.log,.pdf'
export function shouldSendOnEnter(key: string, shift: boolean, composing: boolean, keyCode: number) {
  return key === 'Enter' && !shift && !composing && keyCode !== 229
}
const stamp = (value?: string | null) => {
  const n = Date.parse((value || '').replace(' ', 'T'))
  return Number.isFinite(n) ? n : 0
}
export function sortSessions(rows: ChatSessionRow[], order: 'recent' | 'oldest' | 'title') {
  return [...rows].sort((a, b) => {
    const difference = order === 'title' ? (a.title || a.preview).localeCompare(b.title || b.preview, 'zh-CN')
      : order === 'oldest' ? stamp(a.created) - stamp(b.created)
      : stamp(b.last_activity_at || b.created) - stamp(a.last_activity_at || a.created)
    return difference || a.id.localeCompare(b.id)
  })
}
export function activityLabel(row: ChatSessionRow) {
  const value = row.last_activity_at || row.created
  if (!stamp(value)) return '时间未记录'
  return `${row.last_activity_at ? '最近活动' : '创建于'} ${value.replace('T', ' ').slice(0, 16)}`
}
