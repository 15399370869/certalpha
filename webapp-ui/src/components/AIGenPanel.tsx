import { GenerationModelSelect } from './GenerationModelSelect'
import { ThreeQuestions } from './ProposalReview'
import { afterCommit } from '../lib/afterCommit'
// AI 生成因子面板 — 真实 LLM API(DeepSeek 兼容) + 原理闸门 + 生成代码可编辑
// 纪律: 未配置 API Key → 明确报错(离线生成仍可用); 失败显式呈现, 绝不假装成功
import { useEffect, useRef, useState } from 'react'
import { Bot, ExternalLink, Play } from 'lucide-react'
import { api, type LlmSettings, type RunRecord, type IterationReferences, type ParentSelection } from '../lib/api'
import { compactExpr, formatExpr, normalizeExpr } from '../lib/formatExpr'
import { useWorkspace } from '../state'
import { Btn, Panel, PanelHead, Spinner, StatusBadge } from '../components/ui'
import { PrincipleExplainCards } from './PrincipleExplainCards'
import { SourceLinks } from './SourceLinks'
import { useIntentCheck } from '../lib/useIntentCheck'
import { IntentStatus } from './IntentStatus'
import { rankicPlan, ruleText } from '../lib/branchRules'
import type { BranchRule } from '../lib/api'
import { ParentStudyArchive } from './ParentStudyArchive'
import { EvidenceGradeBadge } from './EvidenceGradeBadge'

type Status = 'idle' | 'running' | 'done' | 'failed'

// 数据源能力合同回读 (用户贴文方案 P0-7, 2026-10-06)
type FactorCapability = {
  data_source: string; generatable: string[]; mounted: string[]
  n_generatable: number; families: string[]; family_labels: Record<string, string>
  subfamilies: string[]; text: string; hash: string; csmar_installed: boolean
}

function ReferenceMetrics({ row }: {row: IterationReferences['cases'][number]}) {
  if (!row.metric_start || !row.metric_end) return null
  return <p className="text-xs text-muted">有效指标区间 {row.metric_start} 至 {row.metric_end} · RankIC {row.rankic ?? '未记录'} · ICIR {row.icir ?? '未记录'}</p>
}

import { StyleComparison } from './StyleComparison'

export function AIGenPanel({ onGoChat, parentRef, onReturn, observations }: { observations?:import("../lib/api").ObservationRef[]; onGoChat: () => void; parentRef?: string; onReturn?: (text: string) => void }) {
  const { launch } = useWorkspace()
  const [settings, setSettings] = useState<LlmSettings | null>(null)
  const [status, setStatus] = useState<Status>('idle')
  const [run, setRun] = useState<RunRecord | null>(null)
  const [err, setErr] = useState('')
  const [code, setCode] = useState('')
  const [model, setModel] = useState('')
  // 生成参数 (贴文 P0-7): 数据源/研究家族/基本面子类/股票池
  const [memoryMode,setMemoryMode] = useState<'retrieve'|'branch'>(parentRef ? 'branch' : 'retrieve')
  const [genDs, setGenDs] = useState(parentRef ? 'csmar' : 'static')
  const [requestedIntent,setRequestedIntent] = useState('')
  const [windowText,setWindowText] = useState('')
  const [genFamily, setGenFamily] = useState('auto')
  const [genSubfamily, setGenSubfamily] = useState('auto')
  const [genUniverse, setGenUniverse] = useState('hs300')
  const [cap, setCap] = useState<FactorCapability | null>(null)

  const [refs, setRefs] = useState<{key: string; data?: IterationReferences; error?: string} | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [selected, setSelected] = useState('')
  const refsKey = JSON.stringify([genDs, genUniverse, genFamily, refresh])
  useEffect(() => {
    let active = true
    api.iterationReferences(genDs, genUniverse, genFamily === 'auto' ? '' : genFamily)
      .then(data => { if (active) setRefs({key: refsKey, data}) })
      .catch(e => { if (active) setRefs({key: refsKey, error: String(e.message || e)}) })
    return () => { active = false }
  }, [refsKey, genDs, genUniverse, genFamily])
  const preview = refs?.key === refsKey ? refs.data : undefined
  const parents = preview?.cases.filter(c => c.eligible_parent) ?? []
  const branch = memoryMode === 'branch'
  const [goal, setGoal] = useState('')
  const [receipt, setReceipt] = useState<ParentSelection | null>(null)
  const [choosing, setChoosing] = useState(false)
  const [choiceError, setChoiceError] = useState('')
  const generation = useRef(0)
  const version = preview?.version
  useEffect(() => afterCommit(() => {
    const seq = ++generation.current
    setReceipt(null); setSelected(''); setGoal(''); setChoiceError(''); setChoosing(false)
    if (version && parentRef && branch) {
      setChoosing(true)
      api.latestParentSelection(version).then(({receipt:r}) => {
        if (generation.current === seq && r?.reference_version === version) {
          setReceipt(r); setSelected(r.selected_parent ?? ''); setGoal(r.goal)
        }
      }).catch(() => {}).finally(() => {if (generation.current === seq) setChoosing(false)})
    }
    return () => {generation.current = Math.max(generation.current, seq + 1)}
  }), [version, parentRef, branch, refsKey])
  const pickParent = async () => {
    if (!version) return
    const seq = ++generation.current
    setChoosing(true); setChoiceError(''); setReceipt(null); setSelected('')
    try {
      const r = await api.chooseParent(genDs, genUniverse, genFamily === 'auto' ? '' : genFamily, version, goal, model || undefined)
      if (generation.current === seq && r.reference_version === version) {
        setReceipt(r); setSelected(r.selected_parent ?? ''); setGoal(r.goal)
      }
    } catch(e) {if (generation.current === seq) setChoiceError((e as Error).message)}
    finally {if (generation.current === seq) setChoosing(false)}
  }
  const parent = parents.find(c => c.run_id === selected) ?? (!parentRef ? parents[0] : undefined)
  const [custom, setCustom] = useState<{id:string; cap:string}|null>(null)
  const actualBranch = run?.factor.params?.branch as {parent_run_id?: string; criteria?:BranchRule[]; expected_metric?:unknown; falsifier?:string; edit?: {operator: string; from: number; to: number}} | undefined
  const actualParent = run?.iteration_references?.cases.find(c => c.run_id === actualBranch?.parent_run_id)

  // 数据源变化 → 回读能力合同(与提示词、编译预检同一事实源)
  useEffect(() => afterCommit(() => {
    let dead = false
    setCap(null)
    api.factorCapability(genDs).then((d) => { if (!dead) setCap(d) }).catch(() => {})
    return () => { dead = true }
  }), [genDs])

  useEffect(() => {
    api.llmSettings().then((d) => {
      setSettings(d)
    }).catch(() => setSettings(null))
  }, [])

  // 轮询 AI 生成任务
  useEffect(() => {
    if (status !== 'running' || !run) return
    const t = window.setInterval(async () => {
      try {
        const fresh = await api.run(run.runId)
        setRun(fresh)
        if (fresh.status !== 'running' && fresh.status !== 'queued') {
          window.clearInterval(t)
          if (fresh.status !== 'success' || !fresh.factor.expression) {
            setStatus('failed')
            setErr(fresh.stderr || fresh.result?.reason || 'AI 生成失败')
          } else {
            setStatus('done')
            setCode(fresh.factor.expression ? formatExpr(fresh.factor.expression) : '')
            setErr('')
          }
        }
      } catch { /* 单次轮询失败忽略 */ }
    }, 2000)
    return () => window.clearInterval(t)
  }, [status, run])

  const generate = async () => {
    if (!preview || (branch && !parent)) return
    setErr('')
    setStatus('running')
    setRun(null)
    try {
      const factor = {
        id: `ai_${crypto.randomUUID().replaceAll('-', '')}`, name: 'AI 候选', expression: '',
        family: genFamily === 'auto' ? '' : genFamily, hypothesis: '', mechanism: '', model,
        // 透传(贴文 P0-7/P0-8): 后端据此组装提示词并把同一数据源保留到预筛
        data_source: genDs, universe: genUniverse, memory_mode: memoryMode, reference_version: preview.version,
        ...(branch && parent ? {selected_parent: parent.run_id} : {}),
        ...(branch && receipt?.selected_parent === parent?.run_id && receipt?.reference_version === preview.version
          ? {selection_receipt: receipt.id} : {}),
        ...(requestedIntent.trim() ? {research_intent:requestedIntent.trim()} : {}),
        ...(windowText ? {expected_window:Number(windowText)} : {}),
        target_family: genFamily === 'auto' ? '' : genFamily,
        subfamily: genFamily === 'fundamental' && genSubfamily !== 'auto' ? genSubfamily : '',
      } as RunRecord['factor']
      const rec = parentRef ? await api.iterateFactor(parentRef, factor, observations) : await api.startRun('ai_generate', factor)
      setRun(rec)
    } catch (e) {
      setStatus('failed')
      setErr(String((e as Error).message ?? e))
    }
  }

  const check = useIntentCheck(status === 'done' && run && code.trim() ? {...run.factor, expression: compactExpr(code)} : null)
  const runEdited = async (kind: 'prescreen' | 'confirm') => {
    if (!run || !code.trim()) return
    const expression = normalizeExpr(code) === normalizeExpr(run.factor.expression) ? run.factor.expression : compactExpr(code)
    const params = {...run.factor.params}
    if (normalizeExpr(expression) !== normalizeExpr(run.factor.expression)) { delete params.branch; delete params.costeer }
    if (params.branch && kind==='prescreen' && custom?.id===run.runId) {
      params.branch={...actualBranch,...rankicPlan(custom.cap)}
    }
    await launch(kind, { ...run.factor, params, expression })
  }

  const principle = run?.factor.principle as Record<string, unknown> | undefined

  return (
    <Panel>
      <PanelHead
        title={parentRef ? "根据历史实验生成候选" : "AI 生成因子"}
        right={
          settings?.has_key ? (
            <span className="rounded border border-ok/40 px-2 py-0.5 text-xs text-ok">API Key 已配置</span>
          ) : (
            <span className="rounded border border-line px-2 py-0.5 text-xs text-muted">未配置 API Key</span>
          )
        }
      />
      <div className="space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-center gap-3">
          <Btn variant="primary" onClick={generate} disabled={status === 'running' || !preview || (branch && !parent)}>
            <Bot size={14} /> {status === 'running' ? '生成中…' : '用真实 LLM 生成候选'}
          </Btn>
          <GenerationModelSelect label="选择生成模型" value={model} disabled={choosing || status === 'running'}
            onChange={m => { setModel(m); setReceipt(null) }} />
          {settings?.has_key && settings.temperature != null && (
            <span className="font-mono text-xs text-muted">T={settings.temperature}</span>
          )}
          <a href="#" onClick={(e) => { e.preventDefault(); onGoChat() }}
            className="inline-flex items-center gap-1 text-xs text-brand underline-offset-2 hover:underline">
            <ExternalLink size={12} /> 到「AI 对话」页右上 ⚙ 配置 API
          </a>
        </div>
        {/* 生成参数: 研究家族/数据源/股票池 (用户贴文方案 P0-7, 2026-10-06) */}
        <fieldset disabled={status === 'running'} className="flex min-w-0 flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1 text-xs text-muted">
            历史实验的使用方式
            <select value={memoryMode} onChange={e=>setMemoryMode(e.target.value as 'retrieve'|'branch')}
              aria-label="历史实验的使用方式" className="rounded border border-line bg-bg px-2 py-1.5 text-xs">
              <option value="retrieve">参考同范围实验，提出新假设</option>
              <option value="branch">继承父实验，只修改一个窗口</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">
            研究家族
            <select value={genFamily}
              onChange={(e) => { setGenFamily(e.target.value); setGenSubfamily('auto') }}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="研究家族">
              {['auto', 'fundamental', 'momentum', 'reversal', 'lowvol', 'volume', 'price_volume', 'liquidity', 'event'].map((f) => (
                <option key={f} value={f}>{f === 'auto' ? '自动(按知识库)' : f}</option>
              ))}
            </select>
          </label>
          {genFamily === 'fundamental' && (
            <label className="flex flex-col gap-1 text-xs text-muted">
              基本面子类
              <select value={genSubfamily} onChange={(e) => setGenSubfamily(e.target.value)}
                className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="基本面子类">
                {['auto', ...(cap?.subfamilies ?? ['value', 'quality', 'growth', 'earnings', 'balance', 'cashflow', 'investment'])].map((s) => (
                  <option key={s} value={s}>{s === 'auto' ? '自动' : s}</option>
                ))}
              </select>
            </label>
          )}
          <label className="flex flex-col gap-1 text-xs text-muted">
            数据源
            <select value={genDs} onChange={(e) => setGenDs(e.target.value)}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="数据源">
              <option value="static">静态本地(static)</option>
              <option value="csmar">CSMAR</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">
            股票池
            <select value={genUniverse} onChange={(e) => setGenUniverse(e.target.value)}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="股票池">
              <option value="hs300">HS300</option>
              <option value="a500">中证A500（2024-09-23起）</option>
              <option value="zz1000">ZZ1000</option>
              <option value="all">全市场</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">候选研究意图
            <input value={requestedIntent} maxLength={256} onChange={e=>setRequestedIntent(e.target.value)} placeholder="例如：近期下跌股优先的价格反转" className="rounded border border-line bg-bg p-2" />
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">期望回看天数（可选）
            <input type="number" min="1" max="1024" value={windowText} onChange={e=>setWindowText(e.target.value)} className="w-24 rounded border border-line bg-bg p-2" />
          </label>
        </fieldset>
        <section aria-label="本轮参考实验" aria-live="polite" className="space-y-2 rounded border border-line p-3 text-sm">
          <div className="flex items-center justify-between gap-2">
            <strong>{branch ? '本轮要修改的父因子' : '本轮参考的历史因子'}</strong>
            <button type="button" disabled={status === 'running'} onClick={() => setRefresh(n => n+1)} className="text-xs text-brand">刷新参考列表</button>
          </div>
          {refs?.key === refsKey && refs.error ? <p role="alert">参考列表读取失败。{refs.error}</p> : !preview ? <p>正在读取历史实验…</p> : <>
            <p className="text-xs text-muted">匹配范围 · {preview.scope.source.toUpperCase()} · {preview.scope.universe === 'hs300_snapshot' ? '沪深300静态快照' : preview.scope.universe.toUpperCase()} · 相同预筛协议与筛选规则 · 标签可用日截至 {preview.cutoff}</p>
            {preview.policy && <p className="text-xs text-muted">当前实验版本 {preview.policy.workspace} · 按选股方向计算 IC · 已核对交易成本口径</p>}
            {preview.notice && <p className="rounded bg-bg p-2 text-xs">{preview.notice}</p>}
            {preview.proposal_review&&<details className="rounded bg-bg p-2"><summary className="cursor-pointer">提案前三问 · 当前检索范围</summary>
              <ThreeQuestions review={preview.proposal_review}/></details>}
            {branch && preview.common_sample && <section className="rounded border border-line p-3 space-y-2 text-xs" aria-label="父因子共同样本">
              <strong>选择前核对共同样本</strong>
              <p className={preview.common_sample.status==='aligned'?'text-muted':'text-warn'}>{preview.common_sample.note}</p>
              {preview.common_sample.metrics && <>
                <p>{preview.common_sample.start} 至 {preview.common_sample.end} · {preview.common_sample.dates} 个交易日 · {preview.common_sample.cells} 个证券日</p>
                <div className="overflow-x-auto"><table className="w-full text-right tabular-nums">
                  <thead><tr><th className="text-left">实验</th><th>原 RankIC</th><th>共同 RankIC</th><th>共同 ICIR</th></tr></thead>
                  <tbody>{preview.cases.map(row=>{
                    const metric=preview.common_sample?.metrics?.[row.run_id]
                    return <tr key={row.run_id} className="border-t border-line"><td className="text-left py-1">{row.name}{!row.eligible_parent && '（仅对照）'}</td>
                      <td>{row.rankic?.toFixed(5)??'—'}</td><td>{metric?.rankic.toFixed(5)??'—'}</td><td>{metric?.icir?.toFixed(4)??'—'}</td></tr>
                  })}</tbody>
                </table></div>
              </>}
              {preview.common_sample.style && <StyleComparison data={preview.common_sample.style} cases={preview.cases} baseline={parent?.run_id}/>}
            </section>}
            {branch ? <>
              {parents.length ? <>
                {parentRef && <div className="space-y-2">
                  <label className="block text-xs">研究目标（可选）
                    <input className="mt-1 block w-full rounded border border-line bg-bg p-2" maxLength={500}
                      disabled={choosing || status === 'running'} value={goal}
                      placeholder="比较可复核的历史证据，选一个适合单窗口迭代的父因子"
                      onChange={e => {setGoal(e.target.value);setReceipt(null);setSelected('')}} />
                  </label>
                  <Btn onClick={pickParent} disabled={choosing || status === 'running'}>{choosing ? '读取或比较候选中…' : '让 Co-STEER 选择父因子'}</Btn>
                  {choiceError && <p role="alert" className="text-bad">{choiceError}</p>}
                  {receipt && <div className="space-y-1 rounded border border-line p-2">
                    <strong>{receipt.selected_parent ? 'Co-STEER 推荐 · '+receipt.candidates.find(c => c.run_id===receipt.selected_parent)?.name : 'Co-STEER 建议暂不选择'}</strong>
                    {receipt.verified_note && <p className="rounded bg-bg p-2">{receipt.verified_note}</p>}
                    <p>复核方法 · {receipt.next_test}</p>
                    {receipt.falsifier && <p>{receipt.falsifier}</p>}
                    <details><summary>逐项比较（{receipt.candidates.length}）</summary>{receipt.candidates.map((c,i) =>
                      <p key={c.run_id} className="mt-2"><b>{c.name}</b> · {c.run_id}<code className="block break-all">{c.expression}</code>{receipt.comparisons[i]}</p>)}
                      <small>{receipt.engine} {receipt.version} · {receipt.model} · 回执 {receipt.id}</small></details>
                  </div>}
                </div>}
                <label className="block">选择父实验
                  <select className="mt-1 block w-full rounded border border-line bg-bg p-2" disabled={choosing || status === 'running'} value={parent?.run_id ?? ''} onChange={e => {setSelected(e.target.value);setReceipt(null)}}>
                    <option value="" disabled>可由 Co-STEER 推荐，也可手动指定</option>
                    {parents.map(c => <option key={c.run_id} value={c.run_id}>{c.name} · {c.run_id}</option>)}
                  </select>
                </label>
                {parent && <>
                <p className="text-xs text-muted">{parent.family} · {parent.status === 'success' ? '预筛通过' : '预筛未通过'} · 实验编号 {parent.run_id}</p>
                <div>父因子原始表达式</div><code className="block break-all rounded bg-bg p-2">{parent.expression}</code>
                <ReferenceMetrics row={parent} />

                <p className="text-xs text-muted">子因子只改一个回看窗口，沿用此实验的方向与交易设计。</p>
                </>}
              </> : <p>当前范围没有可修改的父因子。可更换范围，或切换到“参考同范围实验，提出新假设”。</p>}
            </> : <p className="text-xs text-muted">{preview.cases.length ? '以下实验为新假设提供参考，本轮不指定父因子。' : '当前范围没有匹配的历史实验。本轮可以生成新假设，没有历史因子可供参考。'}</p>}
            {preview.cases.length > 0 && <details key={memoryMode} open={!branch}>
              <summary>同范围参考实验（{preview.cases.length}）</summary>
              <ul>{preview.cases.map(c => <li key={c.run_id} className="mt-2 border-t border-line pt-2">
                <span>{c.name} · {c.family} · {c.status === 'success' ? '预筛通过' : '预筛未通过'}</span>
                <small className="block text-muted">实验编号 {c.run_id}</small><code className="block break-all">{c.expression || '记录未提供表达式'}</code>
                <ReferenceMetrics row={c} />
                {c.attribution_ready === false && <small>归因不完整，仅供选股 IC 参考</small>}

              </li>)}</ul>
            </details>}
          </>}
        </section>
        {parentRef && <ParentStudyArchive />}
        {cap && genFamily === 'fundamental' && (
          <div className="rounded border border-line bg-panel2/50 px-3 py-2 text-xs leading-relaxed text-muted">
            本轮将强制生成 fundamental 族：表达式必须至少引用一个基本面字段。
            {cap.data_source === 'static' && ' 注意：静态财务历史含重述偏差，结果按 provisional 研究证据处理。'}
            {cap.data_source === 'csmar' && !cap.csmar_installed && (
              <span className="text-bad"> CSMAR 数据未安装，暂不能生成可运行的 CSMAR 基本面候选。</span>
            )}
            {!cap.generatable.some((f) => ['roe', 'pe_ttm', 'pb', 'ps', 'gross_margin', 'net_profit', 'bps'].includes(f)) && (
              <span className="text-bad"> 当前数据源无基本面字段，生成将被能力合同拒绝，请切换数据源。</span>
            )}
          </div>
        )}
        {!settings?.has_key && (
          <p className="text-xs leading-relaxed text-muted">
            未配置 API Key 时本面板不可用 —— 离线候选生成与回测不受影响。
          </p>
        )}
        {run?.proposal_review&&<div className="space-y-2 rounded border border-line p-3"><b>本次提案前三问</b><ThreeQuestions review={run.proposal_review}/></div>}
        {status === 'running' && <Spinner text="正在核对历史尝试、失败原因和预算理由，再提出候选并检查原理…" />}
        {status === 'failed' && (
          <div className="rounded border border-bad/30 bg-bad/5 px-4 py-3 text-sm text-bad">
            {err}
          </div>
        )}

        {status === 'done' && run && (
          <div className="space-y-3 rounded-lg border border-line bg-panel2/40 p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-semibold">{run.factor.name}</span>
              <StatusBadge status={run.status} kind={run.kind} />
            </div>
            <p className="text-xs leading-relaxed text-muted">
              {run.factor.hypothesis}（机制: {run.factor.mechanism || '—'}）
              {run.factor.economic_rationale && ` — ${run.factor.economic_rationale}`}
            </p>
            <div>
              <EvidenceGradeBadge grade={run.factor.evidence_grade} />
            </div>
            {/* 检索线索；是否构成文献证据由 evidence_grade 与确证合同判定 */}
            {run.factor.kb_docs && run.factor.kb_docs.length > 0 && (
              <p className="text-[11px] leading-relaxed text-warn">下列内容是检索线索，不等同于已核验原文引用，也不会单独提升证据等级。</p>
            )}
            <SourceLinks sources={run.factor.kb_docs} />
            {actualBranch && <fieldset className="space-y-1 text-sm"><legend>运行前登记的父子比较</legend>
              <p>{typeof actualBranch.expected_metric==='string' ? actualBranch.expected_metric : JSON.stringify(actualBranch.expected_metric)} · {actualBranch.falsifier}</p>
              <p>{actualBranch.criteria?.map(ruleText).join('；') || '原预期没有可计算的差值判据'}</p>
              <label><input type="checkbox" checked={custom?.id===run.runId} onChange={e=>setCustom(e.target.checked?{id:run.runId,cap:''}:null)}/> 改为检验 RankIC 提高</label>
              {custom?.id===run.runId && <label className="block">同时限制日均单边换手增幅（百分点，可留空） <input type="number" min="0" step="any" className="border" value={custom.cap} onChange={e=>setCustom({...custom,cap:e.target.value})}/></label>}
            </fieldset>}
            {actualParent && <div className="rounded border border-line p-2 text-sm">
              <strong>实际继承的父因子 · {actualParent.name}</strong>
              <small className="block text-muted">{actualParent.run_id}</small>
              <code className="block break-all">{actualParent.expression}</code>
              {actualBranch?.edit && <span>窗口改动 · {actualBranch.edit.operator} 从 {actualBranch.edit.from} 变为 {actualBranch.edit.to}</span>}
            </div>}
            {run.iteration_references && !actualParent && <details><summary>生成时的参考实验（{run.iteration_references.cases.length}）</summary>
              {run.iteration_references.cases.map(c => <div key={c.run_id}>{c.name} · {c.run_id}<code className="block break-all">{c.expression}</code></div>)}
            </details>}
            {Boolean(run.factor.params?.costeer) && <details><summary>Co-STEER 表达式开发记录</summary><pre className="whitespace-pre-wrap break-all text-xs">{JSON.stringify(run.factor.params?.costeer,null,2)}</pre></details>}
            {/* 生成代码(可编辑) */}
            <div>
              <div className="mb-1 text-xs font-medium text-muted">AI 生成的因子代码（可直接修改）</div>
              <textarea
                value={code}
                onChange={(e) => setCode(e.target.value)}
                rows={3}
                spellCheck={false}
                className="w-full rounded border border-line bg-bg px-3 py-2 font-mono text-sm text-brand/90 focus:border-brand"
                aria-label="AI 生成的因子代码"
              />
              <IntentStatus check={check} />
              {err && <p role="alert">{err}</p>}
              <div className="mt-2 flex flex-wrap gap-2">
                {onReturn && <Btn disabled={!code.trim()} onClick={() => onReturn(
                  `迭代候选 · ${run.factor.name}（生成记录 ${run.runId}，${normalizeExpr(code) !== normalizeExpr(run.factor.expression) ? '公式已手动修改，' : ''}尚待验证）\n${normalizeExpr(code) === normalizeExpr(run.factor.expression) ? run.factor.expression : compactExpr(code)}`
                )}>带回挖因子草稿</Btn>}
                <Btn variant="primary" onClick={() => runEdited('prescreen').catch(e=>setErr(e.message))} disabled={!check?.value?.allowed}>
                  <Play size={13} /> 运行预筛/回测
                </Btn>
                <Btn onClick={() => runEdited('confirm').catch(e=>setErr(e.message))} disabled={!check?.value?.allowed}>
                  修改后运行严格确认
                </Btn>
              </div>
            </div>
            {/* 三维原理讲解(数学/经济/金融) */}
            {(() => {
              const ex = run.factor.explain as
                { math?: string; econ?: string; finance?: string; source?: string } | undefined
              return ex?.math ? <PrincipleExplainCards explain={ex} /> : null
            })()}

            {/* 生成留痕 */}
            <pre className="overflow-x-auto whitespace-pre-wrap rounded border border-line bg-bg p-3 font-mono text-[11px] leading-relaxed text-muted">
              {run.stdout}
            </pre>
            {principle && (
              <p className="text-xs text-muted">
                原理闸门: 机制 <span className="text-ink">{String(principle.mechanism || '—')}</span>
                ｜ 对齐度 <span className="text-ink">{String(principle.alignment ?? '—')}</span>
                ｜ 数学合理性 <span className="text-ink">{String(principle.math_sanity ?? '—')}</span>
                {principle.critic_used ? '' : '（离线轨: 仅数学检查）'}
              </p>
            )}
          </div>
        )}
      </div>
    </Panel>
  )
}
