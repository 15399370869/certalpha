// TexText v2 — 书本式数学公式渲染
// 1) 标准包裹: $$...$$ / \[...\] (display) 与 \(...\) / $...$ (inline), 先归一化再 KaTeX 渲染
// 2) 裸公式自动识别: LLM 常输出半 LaTeX(Σ_{k=1}^{20} λ^k), 未包裹也能渲染成书本样式;
//    含中文的混合段按汉字边界切分, 只把数学片段渲染为公式, 中文保持正文
// 3) 归一化: Unicode 希腊/数学符号 → 标准 LaTeX 命令; (A)/(B) → \frac{A}{B}
//    让 \sum_{k=1}^{20} 上下限正上下、分数竖排 —— 日常书本/手写可直接看懂的样式
import { useMemo } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#x27;')
}

// ---------------------------------------------------------------------------
// Unicode 数学符号 → 标准 LaTeX 命令 (LLM 常输出半 LaTeX, KaTeX 只认命令)
// ---------------------------------------------------------------------------
const SYM_MAP: [RegExp, string][] = [
  [/Σ/g, '\\sum '], [/Π/g, '\\prod '], [/∫/g, '\\int '],
  [/λ/g, '\\lambda '], [/μ/g, '\\mu '], [/σ/g, '\\sigma '],
  [/α/g, '\\alpha '], [/β/g, '\\beta '], [/γ/g, '\\gamma '],
  [/δ/g, '\\delta '], [/ε/g, '\\epsilon '], [/θ/g, '\\theta '],
  [/ω/g, '\\omega '], [/η/g, '\\eta '], [/κ/g, '\\kappa '],
  [/ν/g, '\\nu '], [/ξ/g, '\\xi '], [/π/g, '\\pi '], [/τ/g, '\\tau '],
  [/φ/g, '\\phi '], [/ψ/g, '\\psi '], [/ρ/g, '\\rho '],
  [/Δ/g, '\\Delta '], [/Ω/g, '\\Omega '], [/Γ/g, '\\Gamma '],
  [/Θ/g, '\\Theta '], [/Φ/g, '\\Phi '], [/Ψ/g, '\\Psi '], [/Λ/g, '\\Lambda '],
  [/∈/g, '\\in '], [/∉/g, '\\notin '], [/≤/g, '\\le '], [/≥/g, '\\ge '],
  [/≠/g, '\\ne '], [/×/g, '\\times '], [/÷/g, '\\div '], [/±/g, '\\pm '],
  [/∓/g, '\\mp '], [/√/g, '\\sqrt '], [/∞/g, '\\infty '], [/→/g, '\\to '],
  [/·/g, '\\cdot '], [/−/g, '-'], [/≈/g, '\\approx '],
  [/∂/g, '\\partial '], [/∇/g, '\\nabla '], [/∀/g, '\\forall '],
  [/∃/g, '\\exists '], [/∪/g, '\\cup '], [/∩/g, '\\cap '],
  [/∥/g, '\\parallel '], [/⟂/g, '\\perp '], [/∠/g, '\\angle '],
]

/** 半 LaTeX → 标准 LaTeX。顺序敏感: 分数先于符号映射(避免 \frac 内部再被拆)。 */
function normalizeMath(expr: string): string {
  let s = expr.trim()
  // (A) / (B) 整体 → \frac{A}{B} (书本竖排分数; 无嵌套括号的简单形式)
  s = s.replace(/\(([^()]+)\)\s*\/\s*\(([^()]+)\)/g, (_m, a, b) =>
    `\\frac{${a.trim()}}{${b.trim()}}`)
  for (const [re, cmd] of SYM_MAP) s = s.replace(re, cmd)
  // 清理裸命令后的多余空格(保留单空格, 避免 \sum 与 { 粘连解析失败)
  return s
}

// ---------------------------------------------------------------------------
// 数学特征检测
// ---------------------------------------------------------------------------
function looksMathy(s: string): boolean {
  if (!s || s.length < 2) return false
  if (/\\[a-zA-Z]{2,}/.test(s)) return true                       // LaTeX 命令
  if (/[ΣΠ∫λμαβγδεθωηκνξπτρφψρΔΩΓΘΦΨ∈∉≤≥≠×÷±∓√∞→·≈∂∇∀∃∪∩∥∠]/.test(s)) return true  // 数学符号
  // MOM_t / x^{2} / r_{t-5-k} / 5^2; (?!\w*\() 排除函数参数 ts_delta( → 不是下标
  if (/\b[a-zA-Z0-9_]+[_^]\{?[a-zA-Z0-9]+\}?(?!\w*\()/.test(s)) return true
  if (/\d\^\{?[^}\s]+\}?/.test(s)) return true                     // 5^2 / 10^{-3}
  return false
}

function hasCjk(s: string): boolean {
  return /[\p{Script=Han}]/u.test(s)
}

/** 按汉字边界切分: "动量 MOM_t 表示" → ["动量 ", "MOM_t", " 表示"] (数学片段可单独渲染) */
function splitByCjk(s: string): string[] {
  return s.split(/(?=[\p{Script=Han}])|(?<=[\p{Script=Han}])/u)
}

// ---------------------------------------------------------------------------
// 渲染
// ---------------------------------------------------------------------------
function renderLatex(expr: string, display: boolean): string {
  const norm = normalizeMath(expr)
  try {
    return katex.renderToString(norm, {
      displayMode: display, throwOnError: false, strict: false,
    })
  } catch {
    return esc(expr)   // 渲染失败原样转义输出(不破坏正文)
  }
}

/** 渲染一段可能是裸公式的文本: 纯公式(无中文)→display 书本样式; 混合→切分后逐段处理 */
function renderSegment(seg: string): string {
  if (!looksMathy(seg)) return esc(seg)
  if (!hasCjk(seg)) return renderLatex(seg, true)          // 独立公式 → 书本样式(居中大号)
  return splitByCjk(seg).map((p) => looksMathy(p) ? renderLatex(p, false) : esc(p)).join('')
}

/** 把文本拆成 [普通HTML | 公式HTML] 段。 */
function tokenize(text: string): string[] {
  const out: string[] = []
  const re = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$([^$\n]+?)\$/g
  let last = 0
  let m: RegExpExecArray | null
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(renderSegment(text.slice(last, m.index)))
    if (m[1] != null) out.push(renderLatex(m[1], true))        // $$...$$ display
    else if (m[2] != null) out.push(renderLatex(m[2], true))   // \[...\] display
    else if (m[3] != null) out.push(renderLatex(m[3], false))  // \(...\) inline
    else if (m[4] != null) out.push(renderLatex(m[4], false))  // $...$ inline
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(renderSegment(text.slice(last)))
  return out
}

export function TexText({ text, className = '' }: { text: string; className?: string }) {
  const html = useMemo(() => tokenize(text ?? '').join(''), [text])
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
}
