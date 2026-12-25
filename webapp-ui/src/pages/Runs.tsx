import { afterCommit } from '../lib/afterCommit'
// 回测进程页 — 聚宽式布局: 左侧策略编辑器(表达式/完整代码双模式 + 策略库) / 右侧回测控制 + 指标条 + 实时图文 + 日志Tab
// 正式收益指标只取成交账本，旧描述性净值不得回填。
import { FailureTraceCard } from '../components/FailureTraceCard'
import { rankicPlan } from '../lib/branchRules'
import { BranchFeedbackCard } from '../components/BranchFeedbackCard'
import { useIntentCheck } from '../lib/useIntentCheck'
import { IntentStatus } from '../components/IntentStatus'
import { Calendar, Database, FileCode2, FolderOpen, Play, Star, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { api } from '../lib/api'
import { compactExpr, formatExpr, normalizeExpr } from '../lib/formatExpr'
import { useWorkspace } from '../state'
import { BacktestChart } from '../components/BacktestChart'
import { PortfolioEvaluationPanel } from '../components/PortfolioEvaluationPanel'
import { Btn, Empty, MetricCard, Panel, PanelHead, Spinner, StatusBadge } from '../components/ui'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'
import { PrescreenSettings } from '../components/PrescreenSettings'
import { PendingConfirmations } from '../components/PendingConfirmations'
import type { BudgetPreview, PrescreenOptions } from '../lib/api'


const fmt = (v: number | null | undefined, d = 2, pct = false) => {
  if (v == null || Number.isNaN(v)) return '—'
  return pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(d)
}

/** 从 CertAlpha 导出的完整策略代码里解析回原始因子表达式标记。
 *  标记行: `# CertAlpha 因子表达式: rank(...) ;; ts_delta(...)` */
function extractExprMarker(code: string): string | null {
  const m = code.match(/#\s*CertAlpha 因子表达式:\s*(.+)/)
  if (!m) return null
  const parts = m[1].split(';;').map((s) => s.trim()).filter((s) => s && s !== '(无)')
  return parts.length ? parts[0] : null
}

interface StrategyRow { name: string; size: number; lines: number; updated: string }

export function RunsPage() {
  const { runs, activeRun, activeRunId, launch, pendingCode, setPendingCode } = useWorkspace()
  const [selected, setSelected] = useState<string | null>(activeRunId)
  const [code, setCode] = useState('')
  const [expressionDraft, setExpressionDraft] = useState<string | null>(null)
  const [fullCode, setFullCode] = useState('')   // 完整策略代码(独立保存, 切换模式不丢失)
  const [name, setName] = useState('')
  const [codeMode, setCodeMode] = useState<'expr' | 'full'>('expr')  // 表达式 / 完整策略代码
  const [strategies, setStrategies] = useState<StrategyRow[]>([])
  const [showLib, setShowLib] = useState(false)
  const [favStrats, setFavStrats] = useState<string[]>([])   // 收藏的策略名
  const [onlyFavStrat, setOnlyFavStrat] = useState(false)
  const [prescreenOptions, setPrescreenOptions] = useState<PrescreenOptions>({ preset: 'default' })
  const [prescreenValid, setPrescreenValid] = useState(false)
  const [rerunKind, setRerunKind] = useState<'prescreen' | 'confirm'>('prescreen')
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')
  const [dataSource, setDataSource] = useState<'static' | 'csmar'>('static')
  const [universe, setUniverse] = useState('zz1000')
  const [logTab, setLogTab] = useState<'stdout' | 'stderr'>('stdout')
  const [notice, setNotice] = useState('')
  const loadStrategies = useCallback(() => {
    api.strategies().then((d) => setStrategies(d.strategies)).catch(() => setStrategies([]))
  }, [])
  const loadFavStrats = useCallback(() => {
    api.favorites().then((d) => setFavStrats(d.favorites.strategies ?? [])).catch(() => {})
  }, [])

  useEffect(() => { loadStrategies(); loadFavStrats() }, [loadStrategies, loadFavStrats])

  const toggleFavStrat = async (sname: string) => {
    try {
      const d = await api.favoriteToggle('strategy', sname)
      if (d.ok) setFavStrats(d.favorites.strategies ?? [])
    } catch (e) { setNotice(`收藏失败: ${String((e as Error).message ?? e)}`) }
  }

  // 选中跟随激活项: 渲染期派生(消 set-state-in-effect); 本页无其他 setSelected 交互点, 与原 effect 语义等价
  const activeId = activeRun?.runId ?? null
  const [prevActiveId, setPrevActiveId] = useState<string | null>(activeId)
  if (activeId !== prevActiveId) {
    setPrevActiveId(activeId)
    if (activeId) setSelected(activeId)
  }
  if (!selected && runs.length && !activeRunId && !pendingCode && !code) setSelected(runs[0].runId)  // 初始选择: 渲染期初始化(同值时 React 自动 bail-out)

  const run = activeRunId ? activeRun : runs.find(r => r.runId === selected) ?? null

  // 两种编辑区分别保存，只有尚未编辑过的表达式才从代码标记初始化。
  const switchMode = (mode: 'expr' | 'full') => {
    if (mode === codeMode) return
    if (mode === 'full') {
      setExpressionDraft(code)
      setCode(fullCode)
    } else {
      setFullCode(code)
      const marked = extractExprMarker(code)
      setCode(expressionDraft ?? (marked ? formatExpr(marked) : ''))
    }
    setCodeMode(mode)
  }

  const [loadedRunId, setLoadedRunId] = useState<string | null>(null)
  if (run && run.runId !== loadedRunId) {
    setLoadedRunId(run.runId)
    setExpressionDraft(null)
    const previousCode = codeMode === 'full' ? code : fullCode
    const marker = extractExprMarker(previousCode)
    setFullCode(marker && normalizeExpr(marker) === normalizeExpr(run.factor.expression ?? '') ? previousCode : '')
    setCode(run.factor.expression ? formatExpr(run.factor.expression) : '')
    setName(run.factor.name || '')
    setCodeMode('expr')
    setPrescreenOptions(run.factor.prescreen_options ?? { preset: 'default' })
    setDataSource(run.factor.data_source === 'csmar' ? 'csmar' : 'static')
    setUniverse(run.factor.universe || 'zz1000')
    setStartDate(run.dateRange?.start || run.factor.start_date || '')
    setEndDate(run.dateRange?.end || run.factor.end_date || '')
  }

  // 接收 AI 对话生成的完整回测代码 → 编辑器完整显示(需求: 对话代码进回测进程页)
  useEffect(() => {
    if (pendingCode) {
      // oxlint-disable-next-line react/set-state-in-effect -- 消费跨组件 context 事件(pendingCode 来自 WorkspaceProvider), React 禁止渲染期更新其他组件状态, 该消费只能留在 effect
      setCode(pendingCode.code)
      setFullCode(pendingCode.code)
      setExpressionDraft(null)
      setName(pendingCode.name || '对话生成策略')
      setCodeMode('full')
      setNotice(`已载入 AI 对话生成的完整回测代码(${pendingCode.code.split('\n').length} 行) — 可编辑/另存/重命名`)
      setPendingCode(null)
    }
  }, [pendingCode, setPendingCode])

  // 回测日期必填校验: 用户必须显式选择起止日期, 禁止默认日期运行
  const requireDates = (): boolean => {
    if (!startDate || !endDate) {
      setNotice('⚠️ 请先选择回测日期区间（起始日期 ~ 结束日期）再运行 — 回测区间必须由你显式指定, 不使用默认日期')
      return false
    }
    if (startDate >= endDate) {
      setNotice('⚠️ 回测起始日期必须早于结束日期')
      return false
    }
    return true
  }

  const [submitting, setSubmitting] = useState(false)
  const submitOnce = async (action: () => Promise<void>) => {
    if (submitting) return
    setSubmitting(true)
    try { await action() }
    catch (e) { setNotice(e instanceof Error ? e.message : String(e)) }
    finally { setSubmitting(false) }
  }
  const startDefault = async () => {
    if (!prescreenValid) { setNotice("请完成初筛参数与调整理由"); return }
    if (!requireDates()) return
    const { rows } = await api.factors()
    const f = rows[0]
    if (!f) { setNotice('没有可用的内置候选。'); return }
    if (!window.confirm('将提交内置候选「' + f.name + '」的预筛任务，可能占用试验预算。继续提交？')) return
    setCode(formatExpr(f.expression)); setName(f.name); setCodeMode('expr')
    setExpressionDraft(null); setFullCode('')
    await launch('prescreen', {
      prescreen_options: prescreenOptions,
      id: f.id, name: f.name, expression: f.expression, family: f.family,
      kb_docs: f.kbDocs,
      hypothesis: f.economic_rationale, mechanism: f.mechanism,
      start_date: startDate, end_date: endDate,
      data_source: dataSource, universe,
    })
  }

  // 从编辑器本地发起(不依赖已有 run —— 修复"无法本地编辑策略")
  const [familyLimit,setFamilyLimit]=useState('')
  const [intentText, setIntentText] = useState('')
  const [draftRun, setDraftRun] = useState(run?.runId)
  if (draftRun !== run?.runId) { setDraftRun(run?.runId); setIntentText(''); setFamilyLimit('') }
  const [planEdit,setPlanEdit] = useState<{id:string;cap:string}|null>(null)
  const editExpr = codeMode === 'expr' ? compactExpr(code) : (extractExprMarker(code) ?? '')
  const editFactor = {data_source:dataSource, universe, name: name.trim(), expression: editExpr, family: run?.factor.family || 'price_volume',
    research_intent: intentText || run?.factor.research_intent, expected_window:run?.factor.expected_window,
    target_family: run?.factor.target_family, params: {...run?.factor.params}, hypothesis:run?.factor.hypothesis || name.trim(), mechanism:run?.factor.mechanism || ''}
  if (normalizeExpr(editExpr) !== normalizeExpr(run?.factor.expression ?? '')) {
    delete editFactor.params.branch; delete editFactor.params.costeer
  }
  const intentCheck = useIntentCheck(editExpr ? editFactor : null)
  const [avoidRepeat,setAvoidRepeat] = useState(false)
  const [budget,setBudget] = useState<{key:string;value?:BudgetPreview;error?:string}|null>(null)
  const budgetKey = editExpr && rerunKind==='prescreen' && startDate && endDate && prescreenValid
    ? JSON.stringify({expression:editExpr,data_source:dataSource,universe,start_date:startDate,end_date:endDate,
        params:{direction:editFactor.params.direction,trading_design:editFactor.params.trading_design},
        prescreen_options:prescreenOptions,avoid_repeat:avoidRepeat,
        exploration_budget:familyLimit?{max_trials:1,family_max_trials:Number(familyLimit)}:undefined}) : ''
  useEffect(()=>afterCommit(() => {
    setBudget(null)
    if(!budgetKey)return
    let active=true
    const timer=window.setTimeout(()=>{
      api.prescreenBudget(JSON.parse(budgetKey))
        .then(value=>{if(active)setBudget({key:budgetKey,value})})
        .catch(()=>{if(active)setBudget({key:budgetKey,error:'预算暂时无法核对，提交时由服务端复查'})})
    },400)
    return ()=>{active=false;window.clearTimeout(timer)}
  }),[budgetKey,run?.runId,run?.status])
  const estimate=budget?.key===budgetKey?budget.value:undefined
  const budgetReason=estimate?.blocked && ({
    family_budget_changed:'家族上限已登记，不能更改。请清空上限输入框以沿用登记值。',
    family_budget_exhausted:'家族预算已用尽，无法提交新试验。',
    duplicate_prescreen_settings:'发现相同设置。已按所选规则拦截本次重跑。'
  })[estimate.blocked]
  const runCurrent = async (kind: 'prescreen' | 'confirm') => {
    if (!code.trim()) return
    if (kind === "prescreen" && !prescreenValid) { setNotice("请完成初筛参数与调整理由"); return }
    if (!requireDates()) return
    // 完整代码模式: 从内嵌标记解析回表达式(策略库打开的导出策略可直接运行)
    const expr = codeMode === 'expr' ? compactExpr(code) : (extractExprMarker(code) ?? '')
    if (!expr) { setNotice('当前完整代码未含因子表达式标记, 无法编译运行 — 请切「表达式」模式'); return }
    if(kind==='prescreen' && familyLimit && (!Number.isSafeInteger(Number(familyLimit)) || Number(familyLimit)<1)){
      setNotice('家族总额度须为正整数')
      return
    }
    const params = {...editFactor.params}
    if (kind==='prescreen' && run && planEdit?.id===run.runId && normalizeExpr(editExpr)!==normalizeExpr(run.factor.expression)) {
      try { params.branch={parent_run_id:run.runId,...rankicPlan(planEdit.cap)} }
      catch(e) { setNotice((e as Error).message); return }
    }
    await launch(kind, {
      ...(kind === "prescreen" ? { prescreen_options: prescreenOptions, avoid_repeat:avoidRepeat } : {}),
      ...(kind==='prescreen' && familyLimit ? {exploration_budget:{max_trials:1,family_max_trials:Number(familyLimit)}} : {}),
      research_intent: editFactor.research_intent, expected_window:editFactor.expected_window, target_family:editFactor.target_family, params,
      parent_run_id: run?.runId,
      kb_docs: run?.factor.kb_docs,
      knowledge_model: run?.factor.knowledge_model,
      paper_sources: run?.factor.paper_sources,
      paper_data_required: run?.factor.paper_data_required,
      id: `${(run?.factor.id || 'custom')}_edit${Date.now().toString(36).slice(-4)}`,
      name: name.trim() || '自定义因子',
      expression: expr,
      family: run?.factor.family || 'price_volume',
      hypothesis: run?.factor.hypothesis || name.trim() || '自定义因子',
      mechanism: run?.factor.mechanism || '',
      start_date: startDate, end_date: endDate,
      data_source: dataSource, universe,
    })
  }

  const saveCurrent = async () => {
    try {
      const d = await api.saveStrategy(name.trim() || '自定义策略', code)
      if (d.ok) { setNotice(`策略已保存 → ${d.path}`); loadStrategies() }
      else setNotice(`保存失败: ${d.error ?? ''}`)
    } catch (e) { setNotice(`保存失败: ${String((e as Error).message ?? e)}`) }
  }

  const openStrategy = async (sname: string) => {
    try {
      const d = await api.strategyCode(sname)
      // 完整代码独立保存(切模式不丢); 表达式模式显示格式化表达式
      setFullCode(d.code); setName(d.name)
      setExpressionDraft(null)
      const expr = extractExprMarker(d.code)
      if (expr) {
        setCode(formatExpr(expr)); setCodeMode('expr')
        setNotice(`已打开策略「${d.name}」(${d.lines} 行) — 已解析回因子表达式, 可直接「编译运行」；切「完整代码」查看聚宽策略`)
      } else {
        setCode(d.code); setCodeMode('full')
        setNotice(`已打开策略「${d.name}」(${d.lines} 行) — 完整代码已载入编辑器`)
      }
    } catch (e) { setNotice(`打开失败: ${String((e as Error).message ?? e)}`) }
  }

  const renameStrategy = async (sname: string) => {
    const nn = window.prompt(`把策略「${sname}」重命名为:`, sname)
    if (!nn || nn.trim() === sname) return
    try {
      const d = await api.strategyRename(sname, nn.trim())
      if (d.ok) { setNotice(`已重命名 ${sname} → ${nn.trim()}`); loadStrategies() }
      else setNotice(`重命名失败: ${d.error ?? ''}`)
    } catch (e) { setNotice(`重命名失败: ${String((e as Error).message ?? e)}`) }
  }

  const deleteStrategy = async (sname: string) => {
    if (!window.confirm(`删除策略「${sname}」?`)) return
    try {
      const d = await api.strategyDelete(sname)
      if (d.ok) { setNotice(`已删除「${sname}」`); loadStrategies() }
      else setNotice(`删除失败: ${d.error ?? ''}`)
    } catch (e) { setNotice(`删除失败: ${String((e as Error).message ?? e)}`) }
  }

  const exportCode = async () => {
    try {
      const d = await api.exportJq()
      if (d.ok && d.code) {
        setCode(d.code)
        setFullCode(d.code)
        setExpressionDraft(null)
        setName(`导出策略_${new Date().toISOString().slice(0, 10)}`)
        setCodeMode('full')
        setNotice(`⚠ 聚宽示例代码导出：未经数值一致性认证 — 已载入 ${d.code.split('\\n').length} 行(来源 ${d.pool})；本地与平台逐日对账完成前请勿作为可信实盘实现`)
      } else setNotice(`导出失败: ${d.error ?? '无幸存因子池'}`)
    } catch (e) { setNotice(`导出失败: ${String((e as Error).message ?? e)}`) }
  }

  const live = run?.live ?? null
  const running = run?.status === 'running' || run?.status === 'queued'
  const series = run?.result?.series ?? (running ? live?.partial : null) ?? null
  const m = run?.result?.metrics ?? {}
  const hasExecutionReturns = m.return_metrics_source === 'portfolio_execution' && m.portfolio_execution_status === 'COMPUTED'
  const codeChanged = codeMode === 'expr' && normalizeExpr(code) !== normalizeExpr(run?.factor.expression ?? '')

  return (
    <div className="space-y-4">
      <header className="runs-intro"><div><h1>回测进程</h1><p>配置研究范围、查看候选，并跟踪验证任务。</p></div>
        <button type="button" className="run-jump" onClick={() => document.getElementById('run-editor')?.focus()}>编辑策略 ↓</button>
      </header>
      {/* 顶栏: 策略名 + 日期区间 + 运行控制(聚宽顶栏风格) */}
      {activeRunId && !activeRun && <p role="status" className="text-sm text-warn break-all">尚未取得任务 {activeRunId} 的记录，请检查编号或稍后刷新。</p>}
      <Panel className="run-settings px-5 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-56 rounded border border-line bg-bg px-3 py-1.5 text-sm font-medium focus:border-brand"
            placeholder="策略名称(用户命名)" aria-label="策略名称"
          />
          <select value={rerunKind} onChange={(e) => setRerunKind(e.target.value as 'prescreen' | 'confirm')}
            className="rounded border border-line bg-panel2 px-2.5 py-1.5 text-xs text-muted" aria-label="运行模式">
            <option value="prescreen">预筛/回测（秒级）</option>
            <option value="confirm">严格确认（全链）</option>
          </select>
          <span className="flex flex-wrap min-w-0 items-center gap-1 rounded border border-line bg-panel2 px-2.5 py-1.5 text-xs text-muted" title="行情数据源">
            <Database size={12} />
            <select value={dataSource} onChange={(e) => setDataSource(e.target.value as 'static' | 'csmar')}
              className="bg-transparent text-xs outline-none" aria-label="行情数据源">
              <option value="static">本地快照</option>
              <option value="csmar">CSMAR 日线世界</option>
            </select>
            {dataSource === 'csmar' && (
              <select value={universe} onChange={(e) => setUniverse(e.target.value)}
                className="bg-transparent text-xs outline-none" aria-label="成分指数">
                <option value="hs300">沪深300</option>
                <option value="a500">中证A500（2024-09-23起）</option>
                <option value="zz1000">中证1000</option>
              </select>
            )}
            {dataSource === 'csmar' && universe === 'a500' && (
              <span className="text-[10px] text-warn" title="仅做发布后描述性回测，不进入冻结协议的候选筛选或待确认队列">
                发布后评价
              </span>
            )}
          </span>
          <span className="run-dates inline-flex min-w-0 items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1.5 text-xs text-muted" title="开始和结束日期必填">
            <Calendar size={12} />
            <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)}
              className="bg-transparent text-xs outline-none" aria-label="起始日期" />
            <span>~</span>
            <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)}
              className="bg-transparent text-xs outline-none" aria-label="结束日期" />
          </span>
          {run && (
            <span className="ml-auto flex min-w-0 flex-wrap items-center gap-2 text-xs break-all">
              <span className="font-mono text-muted">{run.runId}</span>
              <StatusBadge status={run.status} kind={run.kind} />
            </span>
          )}
        </div>
        {rerunKind === 'prescreen' && <PrescreenSettings value={prescreenOptions} onChange={setPrescreenOptions} onValid={setPrescreenValid} />}
        {run?.prescreen_selection && <p className="mt-2 text-xs text-muted">本次任务已冻结初筛：{run.prescreen_selection.preset} · |RankIC| ≥ {run.prescreen_selection.thresholds.min_abs_rankic} · ICIR ≥ {run.prescreen_selection.thresholds.min_icir} · 覆盖率 ≥ {run.prescreen_selection.thresholds.min_coverage} · 换手 ≤ {run.prescreen_selection.thresholds.max_turnover} · 口径 {run.prescreen_selection.policy_hash.slice(0, 12)}。仅用于探索。</p>}
        {/* 第二行: 策略操作(策略库/保存/导出/编译运行/批量确认) — 统一编排 */}
        <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-line/60 pt-2.5">
          <Btn variant="ghost" onClick={() => setShowLib((v) => !v)} title="打开/收起策略库(点击策略可完整查看)">
            <FolderOpen size={13} /> 策略库（{strategies.length}）
          </Btn>
          <Btn variant="ghost" disabled={!code.trim()} onClick={saveCurrent} title="把当前编辑器中的代码以「策略名称」保存到本地策略库">
            保存策略
          </Btn>
          <Btn variant="ghost" onClick={exportCode} title="从幸存因子池(pool.jsonl)生成完整聚宽策略代码【聚宽示例代码导出：未经数值一致性认证】, 载入编辑器供修改">
            导出代码
          </Btn>
          <Btn variant="primary" disabled={submitting || !intentCheck?.value?.allowed || !!budgetReason || !!(activeRunId && !activeRun)} onClick={() => void submitOnce(() => runCurrent(rerunKind))} title="以当前名称与代码发起回测(表达式模式; 完整代码模式自动解析内嵌表达式标记)">
            <Play size={13} /> {submitting ? "正在提交…" : "编译运行"}
          </Btn>
        </div>
        <label className="mt-2 flex flex-wrap items-center gap-2 text-xs">本次研究意图（可选）
          <input aria-label="本次研究意图" className="ml-2 rounded border border-line bg-bg p-1" placeholder={run?.factor.research_intent || '例如：5 日反转'} value={intentText} onChange={e=>setIntentText(e.target.value)}/>
        </label>
        {run?.kind==='prescreen' && !run.demo && ['success','rejected'].includes(run.status) && normalizeExpr(editExpr)!==normalizeExpr(run.factor.expression) &&
          <fieldset className="my-2 space-y-1 text-xs"><label><input type="checkbox" checked={planEdit?.id===run.runId} onChange={e=>setPlanEdit(e.target.checked?{id:run.runId,cap:''}:null)}/> 以此实验为父版本，检验单窗口修改能否提高 RankIC</label>
            {planEdit?.id===run.runId && <label className="block">日均单边换手增幅上限（百分点，可留空） <input type="number" min="0" step="any" className="border" value={planEdit.cap} onChange={e=>setPlanEdit({...planEdit,cap:e.target.value})}/></label>}
          </fieldset>}
        {run?.failure_trace && <FailureTraceCard trace={run.failure_trace} />}
        {run?.branch_feedback && <BranchFeedbackCard receipt={run.branch_feedback} factor={run.factor} />}
        {editExpr && rerunKind==='prescreen' && <label className="flex items-center flex-wrap gap-2 text-xs text-muted">
          同类公式总额度
          <input type="number" min={1} step={1} value={familyLimit} onChange={e=>setFamilyLimit(e.target.value)}
            className="w-28 rounded border border-line bg-bg p-1" placeholder="沿用登记"/>
          同一数据源、股票池和公式结构共用。首次设置后不能通过新会话增加额度。
        </label>}
        {editExpr && rerunKind==='prescreen' && <div className="my-2 space-y-1 rounded border border-line bg-panel p-3 text-xs">
          <label><input type="checkbox" checked={avoidRepeat} onChange={e=>setAvoidRepeat(e.target.checked)}/> 跳过已登记或已评价的相同设置</label>
          <div aria-live="polite">{estimate ? <>
            <p>同类公式已登记 {estimate.reservations} 次 · 剩余 {estimate.remaining??'未设上限'} · {budgetReason?'本次已拦截，不占用预算':'通过预检并登记后占用 1 次'}</p>
            <p>同设置记录 {estimate.settings_repeats} 次，其中历史已评价 {estimate.completed_matches} 次。比较公式、数据源、股票池、日期、方向、交易设计和初筛阈值。</p>
            {estimate.failed_reservations>0 && <p className="break-all">同设置中有 {estimate.failed_reservations} 次已占用预算，但运行失败或中断，未形成评价。最近记录 {estimate.failed_run_ids.join('、')}。</p>}
            {estimate.unscoped_trials>0 && <p className="text-muted">全局有 {estimate.unscoped_trials} 次登记缺少设置指纹。历史记录仅供查重，不补扣家族预算。</p>}
            {estimate.related && estimate.related.examples.length>0 && <details>
              <summary>历史查重 · {Object.entries(estimate.related.counts).map(([k,v])=>k+' '+v).join(' · ')}</summary>
              <p>跨样本线索，仅供核对。相同机制不代表信号等价，实际拦截仍按同设置规则。</p>
              {estimate.related.examples.map(r=><p key={r.id}><a className="text-brand" href={'?page=task&runId='+encodeURIComponent(r.id)}>{r.match} · {r.name} · {r.id}</a></p>)}
            </details>}
            {budgetReason && <p role="alert">{budgetReason}</p>}
          </> : !budgetKey ? '选定起止日期和初筛参数后可预览预算。' : budget?.key===budgetKey ? budget.error : '正在核对预算…'}</div>
        </div>}
        {editExpr && <IntentStatus check={intentCheck} run={normalizeExpr(editExpr)===normalizeExpr(run?.factor.expression??'') && !intentText ? run : null} />}
        {notice && (
          <div role="status" className="mt-2 rounded border border-brand-dim bg-brand/8 px-3 py-1.5 text-xs text-brand">
            {notice}
            <button type="button" onClick={() => setNotice('')} aria-label="关闭提示" className="ml-2 text-muted hover:text-ink">✕</button>
          </div>
        )}
        {run && running && (
          <div className="mt-2.5 flex items-center gap-2 border-t border-line/60 pt-2.5 text-xs text-muted">
            <Spinner text={`回测进行中${live?.stage ? ` — ${live.stage}` : ''}${live?.pct != null ? ` · ${live.pct}%` : ''}`} />
          </div>
        )}
      </Panel>

      <PendingConfirmations />

      {run && (
        <div className="space-y-3">
          <div className="grid gap-3 grid-cols-5">
            <MetricCard label="当前任务" value={run.status === 'running' ? '运行中' : run.status === 'queued' ? '排队中' : run.status === 'success' ? '已完成' : '需复核'} sub={run.factor.name || '未命名策略'} />
            <MetricCard label="研究模式" value={run.kind === 'confirm' ? '严格确认' : run.kind === 'ai_generate' ? 'AI 候选' : '预筛/回测'} sub="决定证据深度" />
            <MetricCard label="净值点数" value={series?.nav?.length ?? '—'} sub="实时图表已接收" mono />
            <MetricCard label="成交账本 Sharpe" value={hasExecutionReturns ? fmt(m.sharpe, 2) : '—'} sub="无成交账本时不计算" mono />
            <MetricCard label="下一动作" value={running ? '等待完成' : run.status === 'success' ? '查看报告' : '检查日志'} sub="按状态执行" />
          </div>
          <div className="rounded-xl border border-line bg-panel/70 px-4 py-3">
            <div className="mb-2 flex items-center justify-between gap-3">
              <div>
                <div className="text-xs font-semibold tracking-wide text-ink">运行状态流</div>
                <div className="mt-1"><EvidenceGradeBadge grade={run.factor.evidence_grade} /></div>
              </div>
              <StatusBadge status={run.status} long kind={run.kind} />
            </div>
            <div className="grid gap-2 text-[11px] grid-cols-4">
              {[
                ['提交任务', true],
                ['执行计算', run.status === 'running' || !!run.result],
                ['生成报告', !!run.result],
                ['可人工复核', run.status === 'success' || run.status === 'needs_revision' || run.status === 'rejected'],
              ].map(([label, done], i) => (
                <div key={label as string} className={`flex items-center gap-2 rounded-lg border px-3 py-2 ${done ? 'border-ok/30 bg-ok/5' : 'border-line bg-bg/40'}`}>
                  <span className={`flex h-5 w-5 items-center justify-center rounded-full font-mono text-[10px] ${done ? 'bg-ok/15 text-ok' : 'bg-panel2 text-muted'}`}>{done ? '✓' : i + 1}</span>
                  <span className={done ? 'text-ink' : 'text-muted'}>{label as string}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* 策略库面板(点击 → 完整显示; 支持收藏置顶与仅看收藏) */}
      {showLib && (
        <Panel>
          <PanelHead title="策略库" sub="workspace/strategies/*.py · 文件名即策略名 · 点击完整载入编辑器 · ★ 收藏置顶"
            right={
              <div className="flex items-center gap-2">
                <button type="button" onClick={() => setOnlyFavStrat((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs transition-colors ${
                    onlyFavStrat ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line text-muted hover:text-ink'}`}>
                  <Star size={11} className={favStrats.length ? 'fill-current' : ''} /> 仅看收藏（{favStrats.length}）
                </button>
                <Btn onClick={loadStrategies}>刷新</Btn>
              </div>
            } />
          {strategies.length === 0 ? (
            <div className="px-5 py-4 text-xs text-muted">策略库为空 — 在编辑器写好代码后点「保存策略」, 或在 AI 对话中让模型生成回测代码。</div>
          ) : (
            <div className="grid gap-2 px-5 py-3 grid-cols-2">
              {[...strategies]
                .filter((s) => !onlyFavStrat || favStrats.includes(s.name))
                .sort((a, b) => (favStrats.includes(b.name) ? 1 : 0) - (favStrats.includes(a.name) ? 1 : 0))
                .map((s) => {
                const fav = favStrats.includes(s.name)
                return (
                <div key={s.name}
                  className={`flex items-center gap-3 rounded border px-3 py-2 ${
                    s.name === name ? 'border-ok/40 bg-ok/5' : 'border-line bg-panel2/40'}`}>
                  <FileCode2 size={15} className="shrink-0 text-brand" />
                  <button type="button" onClick={() => openStrategy(s.name)}
                    className="min-w-0 flex-1 text-left">
                    <div className="truncate text-sm font-medium text-ink">{s.name}</div>
                    <div className="text-[11px] text-muted">{s.lines} 行 · {s.updated}</div>
                  </button>
                  <button type="button" onClick={() => toggleFavStrat(s.name)}
                    className={`shrink-0 rounded border px-1.5 py-0.5 transition-colors ${
                      fav ? 'border-warn/50 bg-warn/10 text-warn' : 'border-line text-muted hover:border-warn/40 hover:text-warn'}`}
                    aria-label={fav ? `取消收藏 ${s.name}` : `收藏 ${s.name}`} title={fav ? '取消收藏' : '收藏此策略(置顶, 便于快速找到)'}>
                    <Star size={11} className={fav ? 'fill-current' : ''} />
                  </button>
                  <button type="button" onClick={() => renameStrategy(s.name)}
                    className="shrink-0 rounded border border-line px-2 py-0.5 text-[11px] text-muted hover:border-brand-dim hover:text-brand">
                    重命名
                  </button>
                  <button type="button" onClick={() => deleteStrategy(s.name)}
                    className="shrink-0 rounded border border-line px-1.5 py-0.5 text-[11px] text-muted hover:border-bad/50 hover:text-bad"
                    aria-label={`删除 ${s.name}`}>
                    <Trash2 size={11} />
                  </button>
                </div>
                )
              })}
              {onlyFavStrat && strategies.filter((s) => favStrats.includes(s.name)).length === 0 && (
                <div className="col-span-full px-1 py-3 text-xs text-muted">还没有收藏的策略 — 点策略右侧 ★ 收藏。</div>
              )}
            </div>
          )}
        </Panel>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(320px,2fr)_3fr]">
        {/* 左: 策略编辑器(常驻可编辑, 双模式) */}
        <Panel className="flex flex-col">
          <PanelHead title="策略代码"
            sub=""
            right={
              <div className="flex gap-1 text-xs">
                <button type="button" aria-pressed={codeMode === 'expr'} onClick={() => switchMode('expr')}
                  className={`rounded px-2 py-0.5 ${codeMode === 'expr' ? 'bg-brand/12 text-brand' : 'text-muted hover:text-ink'}`}>
                  表达式
                </button>
                <button type="button" aria-pressed={codeMode === 'full'} onClick={() => switchMode('full')}
                  className={`rounded px-2 py-0.5 ${codeMode === 'full' ? 'bg-brand/12 text-brand' : 'text-muted hover:text-ink'}`}>
                  完整代码
                </button>
              </div>
            } />
          <div className="flex min-h-0 flex-1 flex-col space-y-3 px-4 py-3">
            <textarea
              id="run-editor" value={code}
              onChange={(e) => setCode(e.target.value)}
              rows={codeMode === 'full' ? 22 : 8}
              spellCheck={false}
              placeholder={codeMode === 'expr' ? 'rank(-ts_delta(close, 21))' : '# 聚宽回测策略代码(import pandas / def initialize ...)'}
              className="w-full flex-1 resize-none overflow-auto rounded border border-line bg-bg px-3 py-2 font-mono text-sm leading-relaxed text-brand/90 focus:border-brand"
              aria-label="策略因子代码"
            />
            <div className="flex items-center justify-between text-[11px] text-muted">
              <span>{codeMode === 'full'
                ? (editExpr ? '本地回测只使用代码中的因子表达式标记。两个编辑区分别保留草稿。' : '未找到因子表达式标记。可保存完整代码，或切换到表达式编辑区。')
                : (codeChanged ? '已修改 — 点「编译运行」以新代码发起回测' : '在此编辑因子表达式, 点「编译运行」本地发起')}</span>
              {run && codeChanged && codeMode === 'expr' && (
                <button type="button" onClick={() => run && setCode(formatExpr(run.factor.expression))}
                  className="underline-offset-2 hover:underline">撤销</button>
              )}
            </div>
            {!code.trim() && (
              <p className="text-xs text-muted">
                还没有策略代码? 输入表达式, 或
                <button type="button" disabled={submitting} onClick={() => void submitOnce(startDefault)}
                  className="ml-1 text-brand underline-offset-2 hover:underline">运行首个内置候选（预筛）</button>
                / 点「导出代码」/ 在 AI 对话中生成回测代码。
              </p>
            )}
            {/* 判定 */}
            {run?.result && (
              <div className={`rounded border px-3 py-2 text-xs ${
                run.status === 'success' ? 'border-ok/30 bg-ok/5 text-ok'
                : run.status === 'needs_revision' ? 'border-warn/30 bg-warn/5 text-warn'
                : run.status === 'duplicate' ? 'border-line text-muted'
                : run.status === 'rejected' ? 'border-bad/30 bg-bad/5 text-bad'
                : 'border-line text-muted'
              }`}>
                {run.result.reason}
              </div>
            )}
            {/* 日志 Tab */}
            <div>
              <div className="mb-1.5 flex gap-1.5 text-xs">
                {(['stdout', 'stderr'] as const).map((t) => (
                  <button key={t} type="button" onClick={() => setLogTab(t)}
                    className={`rounded px-2 py-0.5 ${logTab === t ? 'bg-brand/12 text-brand' : 'text-muted hover:text-ink'}`}>
                    {t === 'stdout' ? '日志' : '错误'}
                  </button>
                ))}
              </div>
              <pre className={`max-h-44 overflow-auto whitespace-pre-wrap rounded border p-2.5 font-mono text-[11px] leading-relaxed ${
                logTab === 'stderr' && run?.stderr ? 'border-bad/30 bg-bad/5 text-bad/90' : 'border-line bg-bg text-muted'
              }`}>
                {logTab === 'stdout' ? (run?.stdout || '（暂无输出）') : (run?.stderr || '（无错误输出）')}
              </pre>
            </div>
          </div>
        </Panel>

        {/* 右: 指标条 + 实时图文 */}
        <div className="space-y-4">
          {!run ? (
            <Empty text="暂无回测。编辑表达式并选择日期后，可点击「编译运行」。" />
          ) : (
            <>
              {/* 指标条(聚宽收益概述风格) */}
              <Panel>
                <PanelHead title="收益与研究指标" sub="收益、夏普及回撤仅来自组合执行账本；日线模拟不保证真实成交" />
                <div className="grid gap-y-3 px-5 py-3.5 text-center grid-cols-6">
                  <Stat k="账本净收益年化" v={hasExecutionReturns ? fmt(m.ann_ret, 3, true) : '—'} />
                  <Stat k="基准年化" v="—" />
                  <Stat k="Alpha" v="—" />
                  <Stat k="Beta" v="—" />
                  <Stat k="账本 Sharpe" v={hasExecutionReturns ? fmt(m.sharpe, 2) : '—'} />
                  <Stat k="账本最大回撤" v={hasExecutionReturns ? fmt(m.max_dd, 3, true) : '—'} />
                  <Stat k="RankIC" v={fmt(m.rankic, 4)} />
                  <Stat k="ICIR" v={fmt(m.icir, 3)} />
                  <Stat k="覆盖度" v={fmt(m.coverage, 3, true)} />
                  <Stat k="DSR" v={fmt(m.dsr)} />
                  <Stat k="PBO" v={m.pbo == null ? '无参数族' : fmt(m.pbo)} />
                  <Stat k="Holdout" v={m.holdout_passed == null ? '—' : m.holdout_passed ? '通过' : '未通过'} />
                </div>
                {(!hasExecutionReturns || m.dsr == null) && (
                  <p className="border-t border-line/60 px-5 py-2 text-[11px] text-muted">
                    预筛不构成正式收益证据。无成交账本则收益指标留空；未建立同口径基准，因此不计算 Alpha/Beta。
                  </p>
                )}
              </Panel>

              {m.portfolio_execution_status && (
                <Panel>
                  <PanelHead title="组合执行证据" sub="同池、同窗口、同成交时点：IC → 毛收益 → 换手 → 成本 → 净收益 → 容量" />
                  {m.portfolio_execution_status === 'COMPUTED' ? (
                    <>
                      <div className="grid gap-y-3 px-5 py-3.5 text-center grid-cols-6">
                        <Stat k="组合毛收益" v={fmt(m.portfolio_gross_return, 3, true)} />
                        <Stat k="组合净收益" v={fmt(m.portfolio_net_return, 3, true)} />
                        <Stat k="实际换手" v={fmt(m.portfolio_turnover, 2)} />
                        <Stat k="未成交权重" v={fmt(m.portfolio_unfilled_weight, 3, true)} />
                        <Stat k="现金余额" v={fmt(m.portfolio_cash_weight, 3, true)} />
                        <Stat k="容量估计" v={m.portfolio_capacity_estimate == null ? '—' : `¥${(m.portfolio_capacity_estimate / 1e6).toFixed(1)}m`} />
                        <Stat k="佣金" v={fmt(m.portfolio_commission, 4, true)} />
                        <Stat k="印花税" v={fmt(m.portfolio_stamp_tax, 4, true)} />
                        <Stat k="价差" v={fmt(m.portfolio_spread_cost, 4, true)} />
                        <Stat k="滑点" v={fmt(m.portfolio_slippage_cost, 4, true)} />
                        <Stat k="冲击" v={fmt(m.portfolio_impact_cost, 4, true)} />
                        <Stat k="买/卖受阻" v={`${m.portfolio_blocked_buy_count ?? 0} / ${m.portfolio_blocked_sell_count ?? 0}`} />
                        <Stat k="退市核销" v={m.portfolio_delisting_writeoff_count
                          ? `${m.portfolio_delisting_writeoff_count} 笔 · ${fmt(m.portfolio_delisting_writeoff, 3, true)}` : '0'} />
                      </div>
                      <p className="border-t border-line/60 px-5 py-2 text-[11px] text-muted">
                        毛收益与净收益使用同一批实际成交；容量是日线参与率与 ADV 情景估计，不是实盘承诺。
                      </p>
                    </>
                  ) : (
                    <p className="px-5 py-3 text-xs text-warn">
                      组合证据不足：{m.portfolio_execution_reason || '缺少 PIT 状态、公司行动或执行所需字段'}。不会回退到理想净值。
                    </p>
                  )}
                </Panel>
              )}

              {/* 回测图(实时反馈) */}
              {run && <PortfolioEvaluationPanel runId={run.runId} refreshKey={run.status} />}
              <Panel>
                <PanelHead title="历史描述性图表" sub="非成交账本；不支持可交易收益、正式夏普或回撤结论" />
                <BacktestChart series={series} summary={run.result?.chart} error={run.result?.chart_error}
                  running={running} stage={live?.stage} pct={live?.pct} />
              </Panel>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-[11px] text-muted">{k}</div>
      <div className="mt-0.5 font-mono text-sm font-semibold text-ink">{v}</div>
    </div>
  )
}
