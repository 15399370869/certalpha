import { useEffect, useState } from 'react'
import { Download, RefreshCw } from 'lucide-react'
import { api, type ValidationData, type ValidationRecord } from '../lib/api'
import { useWorkspace } from '../state'
import { Btn, Panel, PanelHead } from './ui'
import { HistoryForwardValidationPanel } from './HistoryForwardValidationPanel'
import { PortfolioEvaluationPanel } from './PortfolioEvaluationPanel'
import { ResearchComparison } from './ResearchComparison'

const routes = [['llm', '大模型'], ['random_dsl', '随机 DSL'], ['template', '规则模板']]

function Comparison({ data }: { data: ValidationData['benchmark'] }) {
  if (!data) return <p role="alert" className="text-sm text-warn">等预算对照明细缺失或与摘要不一致，暂不展示比较结果。</p>
  return <Panel>
    <PanelHead title="等预算挖掘对照" sub={`开发实验 · ${data.generated_at} · 每次生成失败与重复尝试都计入分母`} />
    <div className="overflow-x-auto">
      <table className="w-full whitespace-nowrap text-right text-sm tabular-nums">
        <thead className="bg-panel2 text-xs text-muted"><tr>
          {['生成方式', '尝试', '预筛通过', '通过率', '通过的不同表达式', '待修订', '开发终态通过'].map(title =>
            <th key={title} className="px-4 py-3 font-medium first:text-left">{title}</th>)}
        </tr></thead>
        <tbody>{routes.map(([key, label]) => {
          const s = data.stats[key]
          return <tr key={key} className="border-t border-line">
            <th scope="row" className="px-4 py-3 text-left font-medium">{label}</th>
            {[s.n_attempts, s.pre_screen_pass, (100*s.pre_screen_pass/s.n_attempts).toFixed(2)+'%',
              s.pre_screen_unique_expressions, s.needs_revision, s.passed].map((v,i) => <td key={i} className="px-4">{v}</td>)}
          </tr>
        })}</tbody>
      </table>
    </div>
    <div className="space-y-2 px-4 py-3 text-xs leading-5 text-muted">
      <p>按表达式文本去重。该实验未开启独立封存评价，AI 的样本外有效因子发现率与组合增量均待验证。</p>
      <details><summary className="cursor-pointer text-brand">核对预算与明细指纹</summary>
        <p>{data.profile}</p>
        {routes.map(([key, label]) => {
          const s = data.stats[key]
          return <p key={key}>{label} · 重复 {s.duplicate_attempts} · 生成失败 {s.generation_failed} · 评价失败 {s.evaluation_failed}</p>
        })}
        <p className="break-all font-mono">SHA-256 · {data.source.sha256_after_lf_normalization}</p>
      </details>
    </div>
  </Panel>
}

function exportDraft(row: ValidationRecord) {
  const file = new Blob([JSON.stringify(row.draft, null, 2)], {type:'application/json'})
  const link = document.createElement('a')
  link.href = URL.createObjectURL(file)
  link.download = row.runId + '-confirmation-draft.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function Dossier({ row, data }: { row: ValidationRecord; data: ValidationData }) {
  const { openTask } = useWorkspace()
  const [review, setReview] = useState<'forward' | 'portfolio' | null>(null)
  const period = row.window
  const confirmation = row.confirmation
  const net = row.checks?.net
  const comparison = net?.comparison
  const design = row.checks?.design
  const search = row.checks?.search
  const overlaps = period?.overlaps.map(pair => pair.join(' 至 ')).join('、')
  const level = ['来源待核对', 'L1 · 预筛通过', 'L2 · 严格确认已核验'][row.level]
  return <div className="min-w-0 space-y-4">
    <Panel>
      <div className="space-y-4 p-5 text-sm leading-6">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0"><h3 className="break-words text-base font-semibold">{row.name}</h3>
            <button className="break-all font-mono text-xs text-brand" onClick={() => openTask(row.runId)}>{row.runId} ↗</button></div>
          <span className="text-sm font-medium text-brand">{level}</span>
        </div>
        <code className="block break-all rounded-md bg-panel2 px-3 py-2 text-xs">{row.expression}</code>
        {row.ref && <div className="grid grid-cols-2 gap-3 border-y border-line py-3 tabular-nums sm:grid-cols-3">
          <div><p className="text-xs text-muted">开发期 RankIC</p>{row.rankic?.toFixed(5) ?? '缺失'}</div>
          <div><p className="text-xs text-muted">开发期 ICIR</p>{row.icir?.toFixed(4) ?? '缺失'}</div>
          <div><p className="text-xs text-muted">股票池</p>{row.universe || '未登记'}</div>
        </div>}
        {row.checks && <section className="space-y-1">
          <h4 className="font-semibold">预筛设定</h4>
          <p>预测方向 · {row.checks.direction === 1 ? '高分买入' : row.checks.direction === -1 ? '低分买入' : '未登记，不能按结果回填'}</p>
          <p className="text-xs text-muted break-words">{design
            ? `标签 ${design.label_horizon_days} 日 · 每 ${design.rebalance_days} 日调仓 · 每 ${design.signal_update_days} 日更新 · ${design.smoothing.method === 'none' ? '无平滑' : design.smoothing.window+' 日均线'} · 等权前 ${design.selection.top_n} · ${design.cost_assumption_ref}`
            : '缺少完整交易设计'}</p>
          {search ? <details className="text-xs text-muted">
            <summary className="cursor-pointer">截至本次预筛，同范围累计登记 {search.ids.length} 项 · 仅开发期检验</summary>
            <p className="break-all">{search.ids.join('、')}</p>
            <p className="break-all">清单指纹 {search.sha256}</p>
            <p>BH q 值 {search.fdr?.toFixed(4) ?? '待核验'} · Bonferroni p 值 {search.bonferroni?.toFixed(4) ?? '待核验'} · DSR {search.dsr?.toFixed(4) ?? '待核验'} · PBO {search.pbo?.toFixed(4) ?? '待核验'}</p>
          </details> : <p className="text-xs text-muted">无事前候选清单，无法核对搜索范围</p>}
        </section>}
        {net && <section>
          <h4 className="font-semibold">开发期组合累计净收益 <span className="ml-2 tabular-nums">{(100*net.value).toFixed(2)}%</span></h4>
          <p className="text-xs text-muted">{net.start} 至 {net.end} · 成交账本复算{!net.benchmark && ' · 缺同日基准，超额收益待核对'}</p>
          {comparison && <div className="mt-2 space-y-1 tabular-nums">
            <p>{comparison.name} {(100*comparison.value).toFixed(2)}% · 累计收益差 {comparison.excess > 0 ? '+' : ''}{(100*comparison.excess).toFixed(2)} 个百分点</p>
            <p className="text-xs text-muted">{comparison.match === 'historical' ? '事后匹配' : '随报告保存'} · {comparison.source}</p>
            {comparison.warning && <p className="text-xs text-warn">{comparison.warning}</p>}
            <details className="text-xs text-muted"><summary className="cursor-pointer">基准输入指纹</summary><code className="break-all">{comparison.input_sha256}</code></details>
          </div>}
        </section>}
        {!!row.checks?.gaps.length && <section className="space-y-1">
          <h4 className="font-semibold">开发阶段检验缺口</h4>
          {row.checks.gaps.map(g => <p className="text-xs leading-5" key={g.tests.join()}>
            <span className="text-warn">{g.tests.join('、')}</span> · {g.reason}</p>)}
        </section>}
        <section>
          <h4 className="font-semibold">严格确认</h4>
          <p>{row.level === 2 ? '已核对来源、冻结合同、发布记录和封存结果。' :
            confirmation?.reason || (confirmation?.contracts.some(c => c.available) ? '已登记可用合同，提交时核验版本与独立授权。' : '待核对预筛来源。')}</p>
          {confirmation?.contracts.map(c => <p className="break-words text-xs text-muted" key={c.contract_sha256}>
            {c.title} · {c.reason} {c.missing.join('、')}</p>)}
          {row.draft && row.level < 2 && <p className="my-2 text-xs text-muted">草稿采用严格时点股票池协议，已绑定原报告和公式。登记前需复核假设方向、独立区间、数据版本、失败判据及授权材料。</p>}
          <div className="mt-3 flex flex-wrap gap-2">
            {row.draft && row.level < 2 && <Btn onClick={() => exportDraft(row)}><Download size={14}/>下载确认合同草稿</Btn>}
            {row.queued && <a className="rounded border border-line px-3 py-1.5 text-xs text-brand" href="?page=runs#confirmation-queue">查看待确认队列 →</a>}
          </div>
        </section>
        {row.related.length > 0 && <section className="space-y-2">
          <h4 className="font-semibold">同公式确认记录</h4>
          {row.related.map(run => <div key={run.runId} className="border-l-2 border-line pl-3 text-xs leading-5">
            <button className="text-brand" onClick={() => openTask(run.runId)}>{run.runId} ↗</button>
            <p>{run.verified ? '已绑定本次预筛并通过' : '未核实本次预筛的确认通过证据'} · {run.status}</p>
            <p className="break-words text-muted">{run.reason}</p>
            {!!run.missing.length && <p className="break-all text-warn">全检缺项 · {run.missing.join('、')}</p>}
          </div>)}
        </section>}
        <section className="space-y-1 border-t border-line pt-3">
          <h4 className="font-semibold">独立样本外资格 · 待核验</h4>
          <p>开发区间 {period?.start ? period.start+' 至 '+period.end : '待补全'}</p>
          <p className="text-xs text-muted">{row.provider}</p>
          <p>严格确认默认起点 {data.holdoutStart}{period?.reaches_confirmation && ' · 开发数据已触及该区间'}</p>
          <p>前向回放保护区间 {data.protected.map(pair => pair.join(' 至 ')).join('、')}</p>
          {overlaps && <p className="text-warn">开发数据与回放保护区间重叠 {overlaps}，这部分已用于开发。</p>}
          <p className="text-xs text-muted">还需核查历史访问、候选选择和标签成熟时间。回放记录与真实前向信号分别评价。</p>
        </section>
        {row.issues.map(issue => <p className="text-warn" key={issue}>{issue}</p>)}
        {row.ref && <>
          <details className="text-xs"><summary className="cursor-pointer text-brand">来源与版本指纹</summary>
            <div className="mt-2 break-all font-mono leading-5">公式 {row.ref.ast_hash}<br/>协议 {row.ref.protocol_hash || '待补全'}<br/>报告 SHA-256 {row.ref.report_sha256}</div>
          </details>
          <div className="flex flex-wrap gap-2">
            <Btn onClick={() => setReview(review === 'forward' ? null : 'forward')}>前向验证记录</Btn>
            <Btn onClick={() => setReview(review === 'portfolio' ? null : 'portfolio')}>组合成本与统计检验</Btn>
          </div>
        </>}
      </div>
    </Panel>
    {review === 'forward' && <HistoryForwardValidationPanel runId={row.runId}/>}
    {review === 'portfolio' && <PortfolioEvaluationPanel runId={row.runId}/>}
  </div>
}

export function ValidationCenter() {
  const [data, setData] = useState<ValidationData>()
  const [error, setError] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(() => {
    const p = new URLSearchParams(location.search)
    return p.get('runId') || p.get('candidate') || ''
  })
  useEffect(() => {
    let active = true
    api.validationCenter().then(result => { if (active) setData(result) }).catch(() => { if (active) setError(true) })
    return () => {active = false}
  }, [refresh])
  const records = data?.records ?? []
  const list = records.filter(r => [r.name,r.runId,r.expression].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const current = list.find(r => r.runId === selected || r.ref?.ast_hash === selected) ?? (!selected ? list[0] : undefined)
  return <div className="space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p className="text-sm">{data ? `预筛通过记录 ${records.length} 次 · 仍在队列 ${records.filter(r => r.queued).length} 次 · 已核验严格确认 ${records.filter(r => r.level === 2).length} 次` : error ? '验证记录读取失败，请重试。' : '正在核对报告与登记记录…'}</p>
      <Btn onClick={() => {setError(false); setData(undefined); setRefresh(n => n+1)}}><RefreshCw size={13}/>刷新证据</Btn>
    </div>
    {data && <>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(260px,32%)_minmax(0,1fr)]">
        <Panel>
          <div className="p-3"><input className="w-full rounded border border-line bg-bg px-3 py-2 text-sm" type="search"
            aria-label="查找预筛候选" placeholder="名称、公式或运行编号" value={query}
            onChange={event => {setQuery(event.target.value); setSelected('')}}/></div>
          <div className="max-h-72 overflow-y-auto lg:max-h-[65vh]">
            {list.map(r => <button key={r.runId} aria-pressed={current === r}
              onClick={() => setSelected(r.runId)}
              className={`block w-full border-t border-line px-4 py-3 text-left text-sm hover:bg-panel2 ${current === r ? 'bg-brand/10 text-brand' : ''}`}>
              <span className="block break-words font-medium">{r.name}</span>
              <span className="mt-1 block break-all font-mono text-xs text-muted">{r.runId}</span>
              <span className="text-xs">{r.queued ? '待确认 · ' : ''}{['来源待核对','预筛通过','确认已核验'][r.level]}</span>
            </button>)}
          </div>
        </Panel>
        {current ? <Dossier key={current.runId} row={current} data={data}/> : <p className="p-4 text-sm text-muted">暂无匹配的预筛记录。{selected && <button className="text-brand" onClick={() => setSelected('')}>查看全部候选</button>}</p>}
      </div>
      <ResearchComparison studies={data.studies??[]}/>
      <Comparison data={data.benchmark}/>
    </>}
  </div>
}
