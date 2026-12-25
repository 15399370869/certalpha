// Count Unicode code points, matching Python len() on the model-input side.
export const MAX_ATTACHMENT_CHARS = 100_000

export function characterCount(text: string) {
  if (!/[\uD800-\uDBFF]/.test(text)) return text.length
  let count = text.length
  for (const char of text) if (char.length === 2) count--
  return count
}

export function takeText(text: string, limit: number) {
  if (limit <= 0) return ''
  if (text.length <= limit || !/[\uD800-\uDBFF]/.test(text.slice(0, limit))) return text.slice(0, limit)
  let end = 0
  for (const char of text) {
    end += char.length
    if (--limit === 0) break
  }
  return text.slice(0, end)
}
