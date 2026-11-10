import type { StrategyTaskParameters } from './api'

export const strategyChoices = [
  ['reversal_20', '20 日反转'], ['low_volatility_60', '60 日低波动'], ['trend_ma20', '20 日趋势观察'],
] as const
export interface StrategyDraft { stocks: string; date: string; analysisDate: string; time: string; horizon: number; strategies: string[] }
export const emptyStrategyDraft = (): StrategyDraft => ({ stocks: '', date: '', analysisDate: '', time: '16:00', horizon: 5, strategies: ['reversal_20'] })
export function buildStrategyTask(d: StrategyDraft): StrategyTaskParameters {
  const stocks = d.stocks.split(/[,，\s]+/).filter(Boolean)
  if (!stocks.length || stocks.length > 4 || new Set(stocks).size !== stocks.length || stocks.some(c => !/^[036]\d{5}$/.test(c)))
    throw new Error('请输入 1–4 个不重复的六位 A 股代码')
  if (!/^\d{4}-\d{2}-\d{2}$/.test(d.date) || !/^([01]\d|2[0-3]):[0-5]\d$/.test(d.time)) throw new Error('请选择信号交易日和分析时间')
  const signalDay = new Date(`${d.date}T00:00:00Z`)
  if (!Number.isFinite(signalDay.getTime()) || signalDay.toISOString().slice(0,10) !== d.date) throw new Error('信号交易日无效')
  if (!/^\d{4}-\d{2}-\d{2}$/.test(d.analysisDate)) throw new Error('请选择分析日期；它与行情交易日可不同')
  const analysisDay = new Date(`${d.analysisDate}T00:00:00Z`)
  if (!Number.isFinite(analysisDay.getTime()) || analysisDay.toISOString().slice(0,10) !== d.analysisDate || d.analysisDate < d.date)
    throw new Error('分析日期须有效且不能早于信号交易日')
  const asOf = new Date(`${d.analysisDate}T${d.time}:00+08:00`)
  if (!Number.isFinite(asOf.getTime())) throw new Error('分析时点无效')
  if (!Number.isInteger(d.horizon) || d.horizon < 1 || d.horizon > 252) throw new Error('持有期须为 1–252 个交易日')
  if (!d.strategies.length || new Set(d.strategies).size !== d.strategies.length || d.strategies.some(k => !strategyChoices.some(([id]) => id === k)))
    throw new Error('请选择有效策略')
  return { stocks, signal_date: d.date, as_of: asOf.toISOString(), horizon_sessions: d.horizon, strategies: d.strategies }
}
