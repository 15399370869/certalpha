// 摄入笔记的 Markdown 解析与合同自检(纯函数, 无 React 依赖, 可单测)
export type Align = 'left' | 'center' | 'right'

export type Block =
  | { t: 'h'; level: 1 | 2 | 3 | 4; text: string }
  | { t: 'p'; text: string }
  | { t: 'quote'; lines: string[] }
  | { t: 'ul' | 'ol'; items: { text: string; level: number }[] }
  | { t: 'table'; head: string[]; rows: string[][]; align: Align[] }
  | { t: 'hr' }
  | { t: 'code'; lang: string; lines: string[] }

const LIST_RE = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/

export function splitRow(line: string): string[] {
  const s = line.trim().replace(/^\|/, '').replace(/\|$/, '')
  const out: string[] = []
  let cur = ''
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i]
    if (ch === '\\' && s[i + 1] === '|') { cur += '|'; i += 1; continue }
    if (ch === '|') { out.push(cur.trim()); cur = ''; continue }
    cur += ch
  }
  out.push(cur.trim())
  return out
}

const isTableSep = (line: string) =>
  /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line)

const isHr = (line: string) => /^([-*_])\1{2,}$/.test(line.trim().replace(/\s/g, ''))

function startsBlock(lines: string[], i: number): boolean {
  const t = lines[i].trim()
  return t.startsWith('```') || /^#{1,4}\s+/.test(t) || isHr(t) || t.startsWith('>')
    || LIST_RE.test(lines[i]) || (t.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1]))
}

export function parseBlocks(text: string): Block[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const blocks: Block[] = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    const t = line.trim()
    if (!t) { i += 1; continue }

    if (t.startsWith('```')) {
      const lang = t.slice(3).trim()
      const buf: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('```')) { buf.push(lines[i]); i += 1 }
      i += 1
      blocks.push({ t: 'code', lang, lines: buf })
      continue
    }

    const h = /^(#{1,4})\s+(.+)$/.exec(t)
    if (h) {
      blocks.push({ t: 'h', level: h[1].length as 1 | 2 | 3 | 4, text: h[2].trim() })
      i += 1
      continue
    }

    if (isHr(t)) { blocks.push({ t: 'hr' }); i += 1; continue }

    if (t.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      const head = splitRow(t)
      const align: Align[] = splitRow(lines[i + 1]).map((c) => {
        const left = c.startsWith(':')
        const right = c.endsWith(':')
        return left && right ? 'center' : right ? 'right' : 'left'
      })
      i += 2
      const rows: string[][] = []
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(splitRow(lines[i]))
        i += 1
      }
      blocks.push({ t: 'table', head, rows, align })
      continue
    }

    if (t.startsWith('>')) {
      const buf: string[] = []
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        buf.push(lines[i].trim().replace(/^>\s?/, ''))
        i += 1
      }
      blocks.push({ t: 'quote', lines: buf })
      continue
    }

    if (LIST_RE.test(line)) {
      const ordered = /^\s*\d+[.)]\s+/.test(line)
      const items: { text: string; level: number }[] = []
      while (i < lines.length && LIST_RE.test(lines[i])) {
        const m = LIST_RE.exec(lines[i]) as RegExpExecArray
        items.push({ text: m[3], level: Math.min(3, Math.floor(m[1].replace(/\t/g, '  ').length / 2)) })
        i += 1
      }
      blocks.push({ t: ordered ? 'ol' : 'ul', items })
      continue
    }

    const para: string[] = []
    while (i < lines.length && lines[i].trim() && !startsBlock(lines, i)) {
      para.push(lines[i].trim())
      i += 1
    }
    if (para.length) blocks.push({ t: 'p', text: para.join(' ') })
  }
  return blocks
}

export type ContractItem = { id: string; label: string; hint: string; re: RegExp; state?: 'ok' | 'weak' | 'missing' }

export const CONTRACT: ContractItem[] = [
  { id: 'meta', label: '元信息', hint: '标题 / 作者 / 来源 / 时间 / 类型', re: /(来源|作者|日期|发布时间|文档角色|期刊|arxiv|doi)/i },
  { id: 'thesis', label: '一句话主旨', hint: '1—2 句讲清文章在讲什么', re: /(主旨|摘要|概述|核心问题|核心发现|一句话|研究问题)/ },
  { id: 'structure', label: '结构脉络', hint: '问题—分析—证据—结论', re: /(结构|脉络|框架|分节|章节|提纲|目录)/ },
  { id: 'concepts', label: '关键概念', hint: '术语、定义与分类', re: /(概念|定义|术语|名词|口径|指标说明)/ },
  { id: 'claims', label: '论点与证据', hint: '论点后必须跟依据', re: /(论点|论据|证据|支撑|实证|检验|假设|识别策略)/ },
  { id: 'data', label: '重要数据', hint: '数字、样本、案例、例外', re: /(数据|样本|案例|统计|回归|系数|表\s*\d|图\s*\d)/ },
  { id: 'conclusion', label: '结论与局限', hint: '结论 / 启示 / 边界', re: /(结论|启示|局限|不足|偏差|适用范围|失效)/ },
  { id: 'doubts', label: '疑点待核实', hint: '原文未展开、需查证项', re: /(待核实|疑点|不确定|未展开|需查证|存疑|待检验)/ },
]

export const TAG_NAMES = ['原文', '作者观点', '数据', 'AI概括', '待核实']
export const LOCATOR_RE = /第\s*\d+\s*页|[（(]见[^）)\n]{0,24}[）)]|p\.\s*\d+|第\s*\d+\s*段|\[\d+\]/g

export type NoteModel = {
  blocks: Block[]
  coverage: ContractItem[]
  covered: number
  chars: number
  tags: Record<string, number>
  tagTotal: number
  locators: number
  toc: { text: string }[]
}

export function summarizeNote(text: string): NoteModel {
  const blocks = parseBlocks(text)
  const headings = blocks.filter((b): b is Extract<Block, { t: 'h' }> => b.t === 'h')
  const headingText = headings.map((h) => h.text).join('\n')
  const chars = text.replace(/\s/g, '').length
  const tags: Record<string, number> = {}
  for (const name of TAG_NAMES) {
    const re = new RegExp(`【\\s*${name}\\s*】`, 'g')
    tags[name] = (text.match(re) ?? []).length
  }
  const tagTotal = Object.values(tags).reduce((a, b) => a + b, 0)
  const locators = (text.match(LOCATOR_RE) ?? []).length
  const coverage = CONTRACT.map((item) => {
    if (item.re.test(headingText)) return { ...item, state: 'ok' as const }
    if (item.re.test(text)) return { ...item, state: 'weak' as const }
    return { ...item, state: 'missing' as const }
  })
  const covered = coverage.filter((c) => c.state !== 'missing').length
  const toc = headings.filter((h) => h.level === 2).slice(0, 14).map((h) => ({ text: h.text }))
  return { blocks, coverage, covered, chars, tags, tagTotal, locators, toc }
}
