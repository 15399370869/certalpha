// 判断表达式是不是“复合因子”：由多段子信号相加/相减而成。
// 规则：二元 +/- 出现 ≥2 次，或在最外层直接把表达式切成两段。
// 单个 rank(...)/ts_mean(...) 的嵌套、以及 -1 * x 这类一元负号仍算单因子。
export function isCompositeExpression(expression: string): boolean {
  const s = (expression || '').trim()
  if (!s) return false
  let depth = 0
  let total = 0
  let topLevel = 0
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (c === '(') depth++
    else if (c === ')') depth = Math.max(0, depth - 1)
    else if ((c === '+' || c === '-') && i > 0) {
      const prev = s[i - 1]
      // 紧跟在左括号/逗号/运算符后的符号是一元正负号
      if ('(,*/+-'.includes(prev)) continue
      total++
      if (depth === 0) topLevel++
    }
  }
  return total >= 2 || topLevel >= 1
}
