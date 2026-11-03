/** Extract complete expression candidates; this is discovery, not DSL validation. */
export function extractExpressions(text: string): string[] {
  const candidates: { expression: string; score: number; order: number }[] = []
  function add(raw: string, score: number) {
    let expression = raw.trim().replace(/^(?:expression|expr|factor|alpha|表达式|公式)\s*[:=：]\s*/i, '').trim()
    expression = expression.replace(/\s+/g, '')
    // Keep prose, Python statements and incomplete snippets out of the lab.
    if (!/^[A-Za-z0-9_+*/%().,<>=!&|\-]+$/.test(expression)) return
    if (/[A-Za-z_]\w*\./.test(expression)) return
    if (!/[A-Za-z_]\w*\(/.test(expression) || expression.includes('...')) return
    let depth = 0
    for (const char of expression) {
      if (char === '(') depth++
      if (char === ')' && --depth < 0) return
    }
    if (depth !== 0) return
    if (/^(?:rank|zscore|scale)\(/.test(expression)) score += 15
    const existing = candidates.find(c => c.expression === expression)
    if (existing) existing.score = Math.max(existing.score, score)
    else candidates.push({ expression, score, order: candidates.length })
  }
  for (const match of text.matchAll(/```[^\n`]*\n([\s\S]*?)```/g)) add(match[1], 100)
  const withoutFences = text.replace(/```[\s\S]*?```/g, '')
  for (const match of withoutFences.matchAll(/`([^`\n]+)`/g)) {
    const context = withoutFences.slice(Math.max(0, (match.index ?? 0) - 60), match.index)
    add(match[1], /表达式|公式|expression/i.test(context) ? 90 : 50)
  }
  for (const line of withoutFences.split('\n')) add(line.replace(/^[#>*\s]+/, '').trim(), 30)
  return candidates.sort((a,b) => b.score-a.score || a.order-b.order).map(c => c.expression)
}

export function extractExpression(text: string): string | null {
  return extractExpressions(text)[0] ?? null
}

export function resolveChatModel(pending: string, active: string, configured: string): string | undefined {
  return pending.trim() || active.trim() || configured.trim() || undefined
}
