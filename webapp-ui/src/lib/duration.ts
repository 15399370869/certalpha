export function secondsDuration(ms: number): string {
  const s = Math.max(0, Math.ceil(Number.isFinite(ms) ? ms / 1000 : 0))
  return `${s >= 3600 ? `${Math.floor(s / 3600)}小时 ` : ''}${s >= 60 ? `${Math.floor(s / 60) % 60}分 ` : ''}${s % 60}秒`
}
