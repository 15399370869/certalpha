export type HoldingDay = { nav: number; positions: Record<string, number> }
export type Account = { expression: string; snapshots: Record<string, HoldingDay> }
export type Archive = { asOf: string; dates: string[]; accounts: Record<string, Account> }
export type Pick = { id: string; name: string; expression: string; weight: number }
export function resolveAccount(accounts: Archive['accounts'], pick: Pick) {
  const expr = pick.expression.trim()
  if (Object.hasOwn(accounts, pick.id))
    return accounts[pick.id].expression === expr ? { id: pick.id, source: '编号与公式一致' } : null
  const matches = Object.keys(accounts).filter(id => accounts[id].expression === expr)
  return matches.length === 1 ? { id: matches[0], source: '唯一同公式回放账户' } : null
}
export function overlap(a?: HoldingDay, b?: HoldingDay) {
  if (!a || !b) return null
  return Object.entries(a.positions).reduce((total, [s, value]) =>
    total + Math.min(value / a.nav, (b.positions[s] ?? 0) / b.nav), 0)
}
export function changes(days: (HoldingDay | undefined)[], weights: number[]) {
  if (days.length < 2 || days.length !== weights.length || days.some(d => !d)
      || weights.some(w => !Number.isFinite(w) || w <= 0)) return null
  const total = weights.reduce((a,b) => a+b, 0)
  const previous = weights.slice(0,-1).reduce((a,b) => a+b, 0)
  if (!Number.isFinite(total)) return null
  const before: Record<string,number> = {}, after: Record<string,number> = {}
  days.forEach((d,i) => {
    for (const [s,v] of Object.entries(d!.positions)) {
      if (i < days.length-1) before[s] = (before[s] ?? 0) + v/d!.nav * (weights[i]/previous)
      after[s] = (after[s] ?? 0) + v/d!.nav * (weights[i]/total)
    }
  })
  const added = days.at(-1)!.positions
  return Object.entries(after).map(([code,post]) => {
    const pre = before[code] ?? 0, delta = post-pre
    const joint = pre > 0 && (added[code] ?? 0) > 0
    const kind = !pre ? '新增' : !joint ? '原组合独有' : delta > 1e-12 ? '共同持有且加重' :
      delta < -1e-12 ? '共同持有且减轻' : '共同持有且持平'
    return {code, pre, post, delta, kind}
  }).sort((a,b) => b.delta-a.delta || a.code.localeCompare(b.code))
}
