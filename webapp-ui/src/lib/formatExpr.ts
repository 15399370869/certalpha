// 因子表达式格式化 — 单行 DSL 表达式 ↔ 多行缩进"完整代码"视图
// 用途: 策略代码编辑器显示多行可读代码, 提交时压缩回单行(后端 DSL 编译要求单行表达式)

/** 把单行表达式格式化为多行缩进代码(按括号层级 + 逗号换行)。 */
export function formatExpr(expr: string): string {
  const clean = expr.trim()
  if (!clean) return ''
  const indent = '  '
  let out = ''
  let depth = 0
  for (let i = 0; i < clean.length; i++) {
    const c = clean[i]
    if (c === '(') {
      out += '(\n' + indent.repeat(depth + 1)
      depth++
    } else if (c === ')') {
      depth = Math.max(depth - 1, 0)
      out = out.replace(/[ \t]+$/, '')   // 去掉行尾空白
      out += '\n' + indent.repeat(depth) + ')'
    } else if (c === ',') {
      out += ',\n' + indent.repeat(depth)   // 逗号后参数缩进到当前括号层
    } else {
      out += c
    }
  }
  return out
}

/** 多行代码压缩回单行(DSL 无字符串字面量, 空白压缩安全)。 */
export function compactExpr(code: string): string {
  return code.replace(/\s+/g, ' ').trim()
}

/** 归一化比较: 去掉全部空白, 判断表达式是否等价(忽略格式差异)。 */
export function normalizeExpr(expr: string): string {
  return expr.replace(/\s+/g, '')
}
