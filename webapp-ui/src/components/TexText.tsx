import { useMemo } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#x27;')
}

// Only delimited math is rendered; never guess prose or rewrite algebra.
function renderLatex(expr: string, display: boolean): string {
  try {
    return katex.renderToString(expr, {
      displayMode: display, throwOnError: true, strict: false, trust: false,
      maxExpand: 1000, maxSize: 20,
    })
  } catch {
    return `<code class="answer-math-fallback">${esc(expr)}</code>`
  }
}

/** 把文本拆成 [普通HTML | 公式HTML] 段。 */
function tokenize(text: string): string[] {
  const out: string[] = []
  const re = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$([^$\n]+?)\$/g
  let last = 0
  let m: RegExpExecArray | null
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(esc(text.slice(last, m.index)))
    if (m[1] != null) out.push(renderLatex(m[1], true))        // $$...$$ display
    else if (m[2] != null) out.push(renderLatex(m[2], true))   // \[...\] display
    else if (m[3] != null) out.push(renderLatex(m[3], false))  // \(...\) inline
    else if (m[4] != null) out.push(renderLatex(m[4], false))  // $...$ inline
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(esc(text.slice(last)))
  return out
}

export function TexText({ text, className = '' }: { text: string; className?: string }) {
  const html = useMemo(() => tokenize(text ?? '').join(''), [text])
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
}
