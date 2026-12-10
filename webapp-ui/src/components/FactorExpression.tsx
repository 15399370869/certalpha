// 因子表达式折叠：默认只显示两行，长公式不再把整行撑爆。
import { useState } from 'react'

export function FactorExpression({ expression, threshold = 120, clamp = 2 }: {
  expression: string
  /** 超过该字符数才显示展开按钮，短公式不引入多余操作 */
  threshold?: number
  /** 折叠时显示的行数 */
  clamp?: number
}) {
  const [open, setOpen] = useState(false)
  const text = expression || ''
  if (text.length <= threshold) {
    return <code title={text}>{text}</code>
  }
  return (
    <div className="fx-expr">
      <code
        title={open ? undefined : text}
        className={open ? 'is-open' : ''}
        style={open ? undefined : { WebkitLineClamp: clamp }}
      >
        {text}
      </code>
      <button type="button" className="fx-toggle" aria-expanded={open}
        onClick={() => setOpen(v => !v)}>
        {open ? '收起' : `展开全文（${text.length} 字符）`}
      </button>
    </div>
  )
}
