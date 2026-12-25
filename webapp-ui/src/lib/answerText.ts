function parseUnique(source: string): unknown {
  const stack: (Set<string> | null)[] = []
  for (let i = 0; i < source.length; i++) {
    const c = source[i]
    if (c === '{') stack.push(new Set())
    else if (c === '[') stack.push(null)
    else if (c === '}' || c === ']') stack.pop()
    else if (c === '"') {
      const start = i++
      while (i < source.length && source[i] !== '"') { if (source[i] === '\\') i++; i++ }
      if (/^\s*:/.test(source.slice(i + 1))) {
        const key = JSON.parse(source.slice(start, i + 1)) as string
        const keys = stack.at(-1)
        if (keys?.has(key)) throw new Error('duplicate field')
        keys?.add(key)
      }
    }
  }
  return JSON.parse(source)
}

/** Presentation-only recovery. Stored messages and contracts remain untouched. */
export function answerText(original: string): { text: string; notice: string } {
  let source = original.trim()
  const fence = source.match(/^```(?:json)?\s*\n([\s\S]*?)\n```$/)
  if (fence) source = fence[1].trim()
  if (!source.startsWith('{') || !/"action"\s*:/.test(source)) return { text: original, notice: '' }
  let value: unknown
  try { value = parseUnique(source) } catch {
    const out: string[] = []; let inside = false
    for (let i = 0; i < source.length; i++) {
      const c = source[i]
      if (c === '"') inside = !inside
      if (inside && c === '\\' && i + 1 < source.length) {
        const next = source[i + 1]
        const tex = /^\\(?:bar|beta|begin|boldsymbol|mathbf|frac|forall|nu|neq|nabla|right|rho|rangle|mathrm|text|theta|tau|times|tilde|top|underbrace|uparrow)\b/.test(source.slice(i))
        if (!'"\\/bfnrtu'.includes(next) || tex) { out.push('\\\\'); continue }
        out.push(c, next); i++; continue
      }
      out.push(inside && c.charCodeAt(0) < 32 ? JSON.stringify(c).slice(1, -1) : c)
    }
    try { value = parseUnique(out.join('')) } catch { value = null }
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const cmd = value as Record<string, unknown>
    if (cmd.action === 'reply' && typeof cmd.text === 'string' && cmd.text.trim()
        && Object.keys(cmd).every(k => ['action', 'text', 'contract'].includes(k))
        && !/^\s*\{\s*"action"\s*:/.test(cmd.text)) {
      return { text: cmd.text, notice: '已恢复正文展示；完整原文仍可查看。' }
    }
  }
  return { text: '这条回复未能形成可展示的最终回答，请重新发送该请求。', notice: '原始内容已保留，可通过“查看完整原文”检查。' }
}
