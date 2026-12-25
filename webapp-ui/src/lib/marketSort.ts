export type MarketTab = 'stocks' | 'indices' | 'limit_up' | 'limit_break'
export type MarketSort = { key: string; direction: 'asc' | 'desc' }
type Field = { label: string; key?: string; type?: 'text' | 'number' | 'time' }
const prices: Field[] = [
  { label: '标的', key: 'name', type: 'text' }, { label: '行情日期 / 来源', key: 'date', type: 'text' },
  { label: '状态 / 最近信号', key: 'state', type: 'text' }, { label: '持续天数', key: 'trend_days', type: 'number' },
  { label: '5日涨幅', key: 'return5', type: 'number' }, { label: '20日涨幅', key: 'return20', type: 'number' },
  { label: '量比', key: 'volume_ratio', type: 'number' }, { label: '20日年化波动', key: 'volatility20', type: 'number' },
]
export const marketColumns: Record<MarketTab, Field[]> = {
  stocks: prices, indices: prices,
  limit_up: [{ label: '标的', key: 'name', type: 'text' }, { label: '价格', key: 'last_price', type: 'number' },
    { label: '连板', key: 'continue_day_cnt', type: 'number' }, { label: '涨停时间', key: 'limit_up_time', type: 'time' },
    { label: '封单金额(万元)', key: 'seal_money', type: 'number' }, { label: '开板次数', key: 'open_times', type: 'number' },
    { label: '同花顺原因标签', key: 'limit_up_reason', type: 'text' }],
  limit_break: [{ label: '标的', key: 'name', type: 'text' }, { label: '价格', key: 'last_price', type: 'number' },
    { label: '开板次数', key: 'open_times', type: 'number' }, { label: '首次封板', key: 'first_seal_time', type: 'time' },
    { label: '最后封板', key: 'last_seal_time', type: 'time' }, { label: '成交额(亿元)', key: 'turnover', type: 'number' }],
}
export function marketSortFields(tab: MarketTab): Field[] {
  return [...marketColumns[tab], { label: '证券代码', key: 'code', type: 'text' },
    ...(['stocks', 'indices'].includes(tab) ? [{ label: '最近信号', key: 'signal', type: 'text' as const }] : [])]
}
export function initialDirection(tab: MarketTab, key: string): 'asc' | 'desc' {
  return marketSortFields(tab).find(field => field.key === key)?.type === 'number' ? 'desc' : 'asc'
}
const collator = new Intl.Collator('zh-CN', { numeric: true })
function valueOf(row: object, key: string, type: Field['type']): number | string | null {
  const record = row as Record<string, unknown>
  const value = key === 'code' ? record.code || record.thscode : record[key]
  if (value == null || typeof value === 'boolean') return null
  const text = String(value).trim()
  if (!text || ['—', '--', '-', 'null', 'undefined', 'NaN', 'Infinity', '-Infinity'].includes(text)) return null
  if (type === 'number') {
    const numeric = typeof value === 'number' ? value : Number(text.replaceAll(',', '').replace(/%$/, ''))
    return Number.isFinite(numeric) ? numeric : null
  }
  if (type === 'time') {
    const time = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(text) || /^(\d{2})(\d{2})(\d{2})$/.exec(text)
    if (!time) return null
    const [, hour, minute, second = '0'] = time
    if (+hour > 23 || +minute > 59 || +second > 59) return null
    return +hour * 3600 + +minute * 60 + +second
  }
  return text
}
export function sortMarketRows<T extends object>(rows: readonly T[], tab: MarketTab, sort: MarketSort): T[] {
  const field = marketSortFields(tab).find(item => item.key === sort.key)
  if (!field) return [...rows]
  const direction = sort.direction === 'asc' ? 1 : -1
  return rows.map((row, index) => ({ row, index, value: valueOf(row, sort.key, field.type) }))
    .sort((a, b) => {
      if (a.value === null || b.value === null) return a.value === b.value ? a.index - b.index : a.value === null ? 1 : -1
      const difference = typeof a.value === 'number' && typeof b.value === 'number'
        ? a.value - b.value : collator.compare(String(a.value), String(b.value))
      return difference * direction || a.index - b.index
    }).map(item => item.row)
}
