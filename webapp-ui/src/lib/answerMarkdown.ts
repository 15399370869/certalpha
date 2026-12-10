export type Block =
  | { kind: 'heading'; level: number; text: string }
  | { kind: 'paragraph'; text: string }
  | { kind: 'list'; ordered: boolean; items: string[] }
  | { kind: 'table'; headers: string[]; rows: string[][] }
  | { kind: 'code'; lang: string; text: string }
  | { kind: 'formula'; text: string }
  | { kind: 'quote'; blocks: Block[] }

/** Pipes inside escaped text, code or delimited math are not column separators. */
export function splitCells(line: string): string[] {
  const cells: string[] = []; let cell = ''; let math = ''; let code = ''
  const s = line.trim()
  for (let i = 0; i < s.length; i++) {
    const c = s[i], pair = s.slice(i, i + 2)
    if (!code && (pair === '\\(' || pair === '\\[') && !math) {
      math = pair === '\\(' ? '\\)' : '\\]'; cell += pair; i++; continue
    }
    if (!code && math && s.startsWith(math, i)) {
      cell += math; i += math.length - 1; math = ''; continue
    }
    if (c === '\\' && i + 1 < s.length) {
      cell += s[i + 1] === '|' && !math && !code ? '|' : pair; i++; continue
    }
    if (c === '`' && !math) {
      const run = s.slice(i).match(/^`+/)![0]
      if (!code) code = run; else if (code === run) code = ''
      cell += run; i += run.length - 1; continue
    }
    if (c === '$' && !code && !math) {
      math = pair === '$$' ? '$$' : '$'; cell += math; i += math.length - 1; continue
    }
    if (c === '|' && !code && !math) { cells.push(cell.trim()); cell = '' } else cell += c
  }
  cells.push(cell.trim())
  if (s.startsWith('|')) cells.shift()
  if (s.endsWith('|') && cells.at(-1) === '') cells.pop()
  return cells
}

function isTableDivider(line: string): boolean {
  const cells = splitCells(line)
  return cells.length >= 2 && cells.every(x => /^:?-{2,}:?$/.test(x))
}

export function parseMarkdown(source: string): Block[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n'); const blocks: Block[] = []; let i = 0
  while (i < lines.length) {
    const raw = lines[i]; const line = raw.trim()
    if (!line || /^---+$/.test(line)) { i++; continue }
    const fence = line.match(/^```\s*([\w+-]*)\s*$/)
    if (fence) {
      const code: string[] = []; i++
      while (i < lines.length && !/^```\s*$/.test(lines[i].trim())) { code.push(lines[i]); i++ }
      if (i < lines.length) i++
      blocks.push({ kind: 'code', lang: fence[1] || 'text', text: code.join('\n') }); continue
    }
    const heading = line.match(/^(#{1,6})\s+(.+?)\s*#*$/)
    if (heading) { blocks.push({ kind: 'heading', level: heading[1].length, text: heading[2].trim() }); i++; continue }
    if (/^>\s?/.test(line)) {
      const quote: string[] = []
      while (i < lines.length && /^\s*>/.test(lines[i])) { quote.push(lines[i].replace(/^\s*>\s?/, '')); i++ }
      blocks.push({ kind: 'quote', blocks: parseMarkdown(quote.join('\n')) }); continue
    }
    const open = line.startsWith('$$') ? '$$' : line.startsWith('\\[') ? '\\[' : ''
    if (open) {
      const close = open === '$$' ? '$$' : '\\]'
      const formula = [line.slice(2)]; let end = i
      while (!formula.at(-1)!.endsWith(close) && end + 1 < lines.length && lines[end + 1].trim()
          && !/^\s*(?:#{1,6}\s|```|>|[-*+]\s)/.test(lines[end + 1])) {
        formula.push(lines[++end].trim())
      }
      if (formula.at(-1)!.endsWith(close)) {
        formula[formula.length - 1] = formula.at(-1)!.slice(0, -2)
        blocks.push({ kind: 'formula', text: formula.join('\n').trim() }); i = end + 1; continue
      }
      // Unclosed math stays readable; never consume the following section.
    }
    if (line.includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const headers = splitCells(line); const rows: string[][] = []; i += 2
      while (i < lines.length && lines[i].trim().includes('|')) {
        const row = splitCells(lines[i])
        if (row.length !== headers.length) break // preserve malformed rows as text
        rows.push(row); i++
      }
      blocks.push({ kind: 'table', headers, rows }); continue
    }
    const list = line.match(/^([-*+]\s+|\d+[.)]\s+)/)
    if (list) {
      const ordered = /^\d/.test(list[1]); const items: string[] = []
      while (i < lines.length) {
        const m = lines[i].trim().match(/^([-*+]\s+|\d+[.)]\s+)(.*)$/)
        if (!m || (/^\d/.test(m[1]) !== ordered)) break
        items.push(m[2]); i++
      }
      blocks.push({ kind: 'list', ordered, items }); continue
    }
    const paragraph: string[] = [raw.trim()]; i++
    while (i < lines.length) {
      const next = lines[i].trim()
      if (!next || /^#{1,6}\s+|^```|^>|^---+$/.test(next) || next.startsWith('$$') || next.startsWith('\\[')
          || /^([-*+]\s+|\d+[.)]\s+)/.test(next) || (next.includes('|') && i + 1 < lines.length && isTableDivider(lines[i + 1]))) break
      paragraph.push(next); i++
    }
    blocks.push({ kind: 'paragraph', text: paragraph.join('\n') })
  }
  return blocks
}
