export type WeightedFactor = { expression: string; weight: number }

/** Match the account engine: positive inputs here, normalized to sum to one. */
export function normalizeWeights(expressions: string[], values: string[]): WeightedFactor[] {
  if (expressions.length < 1 || expressions.length > 10 || expressions.length !== values.length) throw new Error('公式与权重数量不一致（支持 1–10 个因子）')
  const factors = expressions.map((expression, i) => {
    const raw = values[i].trim()
    const weight = Number(raw)
    if (!expression.trim() || !raw || !Number.isFinite(weight) || weight <= 0) throw new Error('每个权重必须是大于零的有限数字')
    return { expression: expression.trim(), weight }
  })
  const total = factors.reduce((sum, f) => sum + f.weight, 0)
  if (!Number.isFinite(total) || total <= 0) throw new Error('权重之和必须大于零')
  return factors.map(f => ({ ...f, weight: f.weight / total }))
}
