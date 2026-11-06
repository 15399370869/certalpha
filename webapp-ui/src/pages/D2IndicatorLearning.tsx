import { useState } from 'react'
type Metric={rankic:number|null;icir:number|null;valid_ic_days:number;diagnostic_net_return:number|null;mean_two_way_turnover:number;return_status:string}
type Scope={start:string;end:string;latest_input:string;stock_count:number;factor_count:number;active_factor_count:number;cost_bps:number;source:string}
export type IndicatorLearning={schema:'d2-factor-indicators/v1';error?:string;published_at:string;scope:Scope;validation:{latest_observed_stocks:number};frozen_d2:{metrics:Metric};factors:{factor_id:string;active:boolean;coverage:number;metrics:Metric;latest_finite_stocks:number}[];historical:{scope:Scope;frozen_d2:{metrics:Metric}};historical_ledger:{summary:{status:string;net_return:number|null;unresolved_valuation_days:number;mean_two_way_turnover:number|null;unresolved_valuations:{date:string;stock:string;reason:string}[]};otc_price_evidence?:{observed_days:number;unknown_days:number;total_days:number;source_page:string}|null;explained_original_gaps:number;original_gaps:number;factor_accounts:number;factor_accounts_complete:number}}
export function isIndicator(data:unknown):data is IndicatorLearning{return !!data&&typeof data==='object'&&'schema' in data&&data.schema==='d2-factor-indicators/v1'}
const num=(n:number|null|undefined)=>n==null?'待验证':n.toFixed(4)
const pct=(n:number|null|undefined)=>n==null?'待验证':`${(n*100).toFixed(2)}%`
export function D2IndicatorLearning({data}:{data:IndicatorLearning}){
 const [query,setQuery]=useState(''),[page,setPage]=useState(0)
 if(data.error)return <section role="alert" className="rounded-xl border border-bad p-4">D2 活动报告核验失败：{data.error}</section>
 const rows=data.factors.filter(f=>f.factor_id.toLowerCase().includes(query.toLowerCase())),pages=Math.max(1,Math.ceil(rows.length/25)),at=Math.min(page,pages-1),ledger=data.historical_ledger
 const unresolved=[...new Set(ledger.summary.unresolved_valuations.map(r=>r.stock))]
 return <section className="space-y-4 rounded-xl border border-line p-4" aria-label="D2 最新因子报告">
 <h2 className="font-semibold">D2 活动报告 · 最新因子指标</h2>
 <p className="text-sm">行情截至 {data.scope.latest_input} · {data.validation.latest_observed_stocks}/{data.scope.stock_count} 只股票有最新行情 · {data.scope.active_factor_count}/{data.scope.factor_count} 个活动因子</p>
 <p className="text-sm text-muted">成熟标签评价：{data.scope.start} 至 {data.scope.end}。冻结 D2 权重，Top20，每侧成本 {data.scope.cost_bps} bps；最新行情与历史 CSMAR 按各自来源计算。</p>
 <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr>{['口径','RankIC','ICIR','双边换手','成本后收益'].map(t=><th className="p-2" key={t}>{t}</th>)}</tr></thead><tbody>
 <tr className="border-t border-line"><td className="p-2">最新段 · 理想化诊断</td><td>{num(data.frozen_d2.metrics.rankic)}</td><td>{num(data.frozen_d2.metrics.icir)}</td><td>{pct(data.frozen_d2.metrics.mean_two_way_turnover)}</td><td>{pct(data.frozen_d2.metrics.diagnostic_net_return)}</td></tr>
 <tr className="border-t border-line"><td className="p-2">2024–2025 · 研究持仓账本</td><td>{num(data.historical.frozen_d2.metrics.rankic)}</td><td>{num(data.historical.frozen_d2.metrics.icir)}</td><td>{pct(ledger.summary.mean_two_way_turnover)}</td><td>{pct(ledger.summary.net_return)}</td></tr>
 </tbody></table></div>
 <p className="text-sm text-warn">历史原始缺口已解释 {ledger.explained_original_gaps}/{ledger.original_gaps}；{ledger.factor_accounts_complete}/{ledger.factor_accounts} 个因子账本通过估值连续性检查。{unresolved.length?`冻结组合仍有未解决证券 ${unresolved.join('、')}，完整收益待验证。`:'冻结组合研究账本连续。'} 账本采用分数复权单位，尚未纳入整手、冲击和成交量限制。</p>
 {ledger.otc_price_evidence&&<p className="text-sm text-muted">老三板价格证据：{ledger.otc_price_evidence.observed_days}/{ledger.otc_price_evidence.total_days} 日有成交汇总价格，{ledger.otc_price_evidence.unknown_days} 日为未知。附带成交量、金额和流动性／代表性标记；日线末笔价格不等同于主板连续竞价证据，也不代表本组合可按该价格退出。无当日成交证据时不沿用旧价，股份换算未核实前不换算净值。</p>}
 <label className="block text-sm">查找因子<input value={query} onChange={e=>{setQuery(e.target.value);setPage(0)}} className="ml-3 min-h-11 rounded border border-line bg-panel px-3" placeholder="输入因子 ID"/></label>
 <div className="overflow-x-auto"><table className="w-full min-w-[750px] text-left text-sm"><thead className="bg-panel2"><tr>{['因子','活动名单','RankIC','ICIR','有效 IC 日','换手','诊断净收益','最新覆盖'].map(t=><th className="p-2" key={t}>{t}</th>)}</tr></thead><tbody>{rows.slice(at*25,(at+1)*25).map(f=><tr key={f.factor_id} className="border-t border-line"><td className="break-all p-2 font-mono text-xs">{f.factor_id}</td><td>{f.active?'调入':'调出'}</td><td>{num(f.metrics.rankic)}</td><td>{num(f.metrics.icir)}</td><td>{f.metrics.valid_ic_days}</td><td>{pct(f.metrics.mean_two_way_turnover)}</td><td>{pct(f.metrics.diagnostic_net_return)}</td><td>{f.latest_finite_stocks}/{data.scope.stock_count}</td></tr>)}</tbody></table></div>
 <div className="flex items-center justify-end gap-3 text-sm"><button disabled={!at} onClick={()=>setPage(at-1)} className="min-h-11 rounded border border-line px-3 disabled:opacity-40">上一页</button><span>{at+1}/{pages}</span><button disabled={at+1>=pages} onClick={()=>setPage(at+1)} className="min-h-11 rounded border border-line px-3 disabled:opacity-40">下一页</button></div>
 <p className="text-xs text-muted">活动报告发布时间 {data.published_at}。历史区间已暴露，生产门禁仍受独立数据与执行证据约束。</p>
 </section>
}
