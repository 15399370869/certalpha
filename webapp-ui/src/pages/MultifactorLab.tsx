import { GenerationModelSelect } from '../components/GenerationModelSelect'
import { afterCommit } from '../lib/afterCommit'
import { AssistantAnswer } from '../components/AssistantAnswer'
import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import {
  ArrowRight, CircleCheck, Filter, Layers3, ListChecks, Network,
  RefreshCw, RotateCcw, Search, ShieldCheck, Sparkles,
} from 'lucide-react'
import { api, type HistoryRow, type ChatSnapshot } from '../lib/api'
import { HoldingOverlap } from '../components/HoldingOverlap'
import { FactorPoolCharts } from '../components/FactorPoolCharts'
import { FactorExpression } from '../components/FactorExpression'
import { FactorDetail } from '../components/FactorDetail'
import { isCompositeExpression } from '../lib/factorKind'
import { MultifactorDiagnostics } from '../components/MultifactorDiagnostics'
import { normalizeWeights } from '../lib/multifactorWeights'
import { useWorkspace } from '../state'
import '../styles/multifactor-lab.css'
const ReplayComparison = lazy(() => import('../components/FactorReplayComparison'))
const compareLink = () => new URLSearchParams(window.location.search).get('view') === 'compare'

const stages = [
  ['挑选因子', '从历史研究记录挑选候选'],
  ['检查依赖', '核对状态、范围与数据'],
  ['构建组合', '设定组合权重与持仓规则'],
  ['模拟观察', '冻结后逐日积累账本'],
  ['审阅证据', '检查成本、风险与不确定性'],
]

const FAMILY_ZH: Record<string, string> = {
  price_volume: '量价',
  reversal: '反转',
  momentum: '动量',
  lowvol: '低波动',
  fundamental: '基本面',
  intraday: '日内高频',
  cross_market: '跨市场',
  combination: '因子组合',
  composite: '复合',
  mined: '挖掘候选',
  sweep: '参数扫描',
  event: '事件',
  sentiment: '情绪',
}

const VERDICT_ZH: Record<string, string> = {
  confirm_passed: '严格确认通过',
  confirm_rejected: '确认拒绝',
  prescreen_passed: '仅预筛通过',
  prescreen_rejected: '预筛拒绝',
  needs_revision: '需修订',
  draft: '探索性候选',
  not_evaluated: '未评价',
}

type Draft = {
  name: string; expression: string
  sources: Array<{ runId: string; name: string; verdict: string; definition_sha256?: string; direction: number; factor_id: string
    expression?: string; metrics?: { rankic?: number | null; icir?: number | null; coverage?: number | null } }>
  weights: number[]; universe: string; capital: string
  top: string; hold: string; start: string
}
type SortKey = 'ic' | 'icir' | 'coverage' | 'recent'

const vOf = (row: HistoryRow) => row.research_verdict || row.research_verdict_effective || ''
const zhOf = (row: HistoryRow) => row.research_verdict_zh
  || row.research_verdict_zh_effective || VERDICT_ZH[vOf(row)] || '状态待核实'
const isAdmissible = (row: HistoryRow) => (
  row.multifactor_admissible ?? ['prescreen_passed', 'confirm_passed'].includes(vOf(row))
)
const directionOf = (row: HistoryRow) => row.factor.direction ?? row.factor.params?.direction ?? 1
const familyOf = (row: HistoryRow) => row.factor?.family || ''
const familyZh = (key: string) => FAMILY_ZH[key] || key || '未标注'
const fmt = (v: number | null | undefined, digits = 3) => (
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—'
)
const DRAFT_KEY = 'certalpha.multifactor.draft.v2'
const pct = (v: number | null | undefined) => (
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—'
)

export function MultifactorLabPage() {
  const { goto } = useWorkspace()
  const [rows, setRows] = useState<HistoryRow[] | null>(null)
  const [detail, setDetail] = useState<HistoryRow | null>(null)
  const [reloadTick, setReloadTick] = useState(0)
  const [error, setError] = useState('')
  const [chosen, setChosen] = useState<string[]>([])
  const [weights, setWeights] = useState<Record<string, string>>({})
  const [advice, setAdvice] = useState<ChatSnapshot | null>(null)
  const [adviceScope, setAdviceScope] = useState('')
  const [adviceError, setAdviceError] = useState('')
  const [adviceModel, setAdviceModel] = useState('')
  const [asking, setAsking] = useState(false)
  const [name, setName] = useState('多因子等权组合')
  const [universe, setUniverse] = useState('hs300')
  const [capital, setCapital] = useState('1000000')
  const [top, setTop] = useState('30')
  const [hold, setHold] = useState('5')
  const [period, setPeriod] = useState('24')
  const [fromDate, setFromDate] = useState('')
  const [toDate, setToDate] = useState('')
  const custom = period === 'custom'
  const [start, setStart] = useState('2022-01-01')
  const [tab, setTab] = useState<'candidates' | 'design' | 'diag' | 'review' | 'compare'>(() => compareLink() ? 'compare' : 'candidates')
  const [hideDups, setHideDups] = useState(true)

  // ── 筛选器状态(第二步: 因子池筛选) ──
  const [q, setQ] = useState('')
  const [family, setFamily] = useState('')
  const [verdict, setVerdict] = useState<'all' | 'admissible' | 'prescreen' | 'confirm' | 'rejected' | 'pending'>('admissible')
  const [poolUniverse, setPoolUniverse] = useState('')
  const [minIc, setMinIc] = useState('')
  const [minIcir, setMinIcir] = useState('')
  const [minCoverage, setMinCoverage] = useState('')
  const [onlyMetrics, setOnlyMetrics] = useState(false)
  const [sortKey, setSortKey] = useState<SortKey>('ic')

  useEffect(() => {
    let active = true
    api.history().then(d => { if (active) { setRows(d.rows || []); setError('') } })
      .catch(() => { if (active) setError('历史研究记录暂时无法读取，请检查服务后重试。') })
    return () => { active = false }
  }, [reloadTick])

  // 草案持久化：离开实验室后再回来，选择、权重与配置应恢复。
  useEffect(() => afterCommit(() => {
    try {
      const raw = localStorage.getItem(DRAFT_KEY)
      if (!raw) return
      const d = JSON.parse(raw) as Record<string, unknown>
      if (Array.isArray(d.chosen)) setChosen((d.chosen as string[]).slice(0, 10))
      if (d.weights && typeof d.weights === 'object') setWeights(d.weights as Record<string, string>)
      for (const [key, set] of [
        ['name', setName], ['universe', setUniverse], ['capital', setCapital],
        ['top', setTop], ['hold', setHold], ['start', setStart],
      ] as const) {
        if (typeof d[key] === 'string') (set as (v: string) => void)(d[key] as string)
      }
      if (!compareLink() && ['candidates', 'design', 'diag', 'review', 'compare'].includes(String(d.tab))) {
        setTab(d.tab as typeof tab)
      }
    } catch { /* 存储不可用则从空草案开始 */ }
  }), [])

  useEffect(() => {
    if (!rows) return // 历史未加载前不覆盖已保存草案
    try {
      localStorage.setItem(DRAFT_KEY, JSON.stringify({
        chosen, weights, name, universe, capital, top, hold, start, tab,
      }))
    } catch { /* 忽略存储失败 */ }
  }, [rows, chosen, weights, name, universe, capital, top, hold, start, tab])

  // 刚在别处跑完预筛/确认时，切回本页即自动刷新因子池，无需手动重载。
  useEffect(() => {
    const onFocus = () => setReloadTick(t => t + 1)
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [])

  useEffect(() => {
    if (!advice || advice.status !== 'running') return
    let active = true
    const timer = window.setTimeout(() => {
      void api.chatSnapshot(advice.id).then(s => { if (active) setAdvice(s) })
        .catch(() => { if (active) setAdviceError('无法读取 AI 会话状态，请稍后重试；已提交的会话仍可在 AI 对话中查看。') })
    }, 2000)
    return () => { active = false; window.clearTimeout(timer) }
  }, [advice])

  const pool = useMemo(
    () => (rows || []).filter(r => r.factor?.expression),
    [rows],
  )
  const admissibleCount = useMemo(() => pool.filter(isAdmissible).length, [pool])
  const families = useMemo(
    () => Array.from(new Set(pool.map(familyOf).filter(Boolean))).sort(),
    [pool],
  )
  const universes = useMemo(
    () => Array.from(new Set(pool.map(r => r.data_universe || '').filter(Boolean))).sort(),
    [pool],
  )

  const filtered = useMemo(() => {
    const kw = q.trim().toLowerCase()
    const icFloor = Number(minIc)
    const icirFloor = Number(minIcir)
    const covFloor = Number(minCoverage)
    const list = pool.filter(row => {
      if (hideDups && (row.variant_rank ?? 0) > 0) return false
      if (family && familyOf(row) !== family) return false
      if (poolUniverse && (row.data_universe || '') !== poolUniverse) return false
      const v = vOf(row)
      if (verdict === 'admissible' && !isAdmissible(row)) return false
      if (verdict === 'prescreen' && v !== 'prescreen_passed') return false
      if (verdict === 'confirm' && v !== 'confirm_passed') return false
      if (verdict === 'rejected' && !['prescreen_rejected', 'confirm_rejected', 'needs_revision'].includes(v)) return false
      if (verdict === 'pending' && !['', 'draft', 'not_evaluated'].includes(v)) return false
      const m = row.metrics || {}
      if (onlyMetrics && !Number.isFinite(m.rankic) && !Number.isFinite(m.icir)) return false
      if (minIc !== '' && !(typeof m.rankic === 'number' && m.rankic >= icFloor)) return false
      if (minIcir !== '' && !(typeof m.icir === 'number' && m.icir >= icirFloor)) return false
      if (minCoverage !== '' && !(typeof m.coverage === 'number' && m.coverage >= covFloor)) return false
      if (kw) {
        const hay = [
          row.factor?.name, row.factor?.expression, familyOf(row), familyZh(familyOf(row)), row.runId,
          row.factor?.hypothesis, row.factor?.mechanism,
        ].join(' ').toLowerCase()
        if (!hay.includes(kw)) return false
      }
      return true
    })
    const num = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v : -Infinity)
    return list.sort((a, b) => {
      if (sortKey === 'recent') return String(b.startedAt || '').localeCompare(String(a.startedAt || ''))
      const key = sortKey === 'icir' ? 'icir' : sortKey === 'coverage' ? 'coverage' : 'rankic'
      const delta = num(b.metrics?.[key]) - num(a.metrics?.[key])
      return delta || String(b.startedAt || '').localeCompare(String(a.startedAt || ''))
    })
  }, [pool, q, family, poolUniverse, verdict, minIc, minIcir, minCoverage, onlyMetrics, sortKey, hideDups])

  const selected = useMemo(
    () => chosen.map(id => pool.find(r => r.runId === id)).filter((r): r is HistoryRow => !!r),
    [chosen, pool],
  )
  const inadmissible = selected.filter(r => !isAdmissible(r))
  const additions: string[] = []
  const expressions = new Set(selected.map(r => r.factor.expression.trim()))
  for (const row of filtered) {
    if (chosen.length + additions.length >= 10) break
    const expr = row.factor.expression.trim()
    if (isAdmissible(row) && row.comparability !== 'unknown' && !chosen.includes(row.runId) && !expressions.has(expr)) {
      additions.push(row.runId)
      expressions.add(expr)
    }
  }
  const confirmed = selected.filter(r => vOf(r) === 'confirm_passed').length
  const duplicate = new Set(selected.map(r => r.factor.expression.replace(/\s+/g, ''))).size !== selected.length
    || new Set(selected.map(r => (r.factor.id || r.runId).trim().toLowerCase())).size !== selected.length
  const weightValues = selected.map(r => weights[r.runId] ?? '1')
  let normalized: ReturnType<typeof normalizeWeights> = []
  let weightError = ''
  if (selected.length) {
    try {
      normalized = normalizeWeights(selected.map(r => r.factor.expression), weightValues)
    } catch (e) { weightError = String((e as Error).message) }
  }
  const scope = JSON.stringify({
    factors: selected.map((r, i) => ({
      run: r.runId, expression: r.factor.expression, verdict: vOf(r), weight: weightValues[i],
    })),
    universe, capital, top, hold, start,
  })

  const valid = !weightError && selected.length >= 2 && selected.length <= 10
    && !duplicate && inadmissible.length === 0 && name.trim().length > 0
    && Number.isFinite(Number(capital)) && Number(capital) >= 10000
    && Number.isInteger(Number(top)) && Number(top) >= 1 && Number(top) <= 100
    && Number.isInteger(Number(hold)) && Number(hold) >= 1 && Number(hold) <= 60 && !!start

  const diagnosticIssue = custom && (!fromDate || !toDate || fromDate >= toDate)
    ? '请填写有效的诊断起止日期。' : selected.length < 2 ? '请至少选择两个因子。' : weightError || (duplicate ? '请移除重复编号或公式。' :
    !Number.isInteger(Number(top)) || Number(top)<1 || Number(top)>100 ? '持股数须为 1 至 100 的整数。' :
    !Number.isInteger(Number(hold)) || Number(hold)<1 || Number(hold)>60 ? '调仓间隔须为 1 至 60 的整数。' : '')
  const diagnosticFactors = normalized.map((f,i) => ({
    ...f, name: selected[i].factor.name || selected[i].runId,
    factor_id: selected[i].factor.id || selected[i].runId,
    direction: directionOf(selected[i]), params: selected[i].factor.params ?? {},
  }))
  const diagnosticKey = JSON.stringify([universe,top,hold,diagnosticFactors,diagnosticIssue,period,fromDate,toDate])
  const toggle = (id: string) => setChosen(cur => (
    cur.includes(id) ? cur.filter(x => x !== id) : (cur.length >= 10 ? cur : [...cur, id])
  ))

  const askAI = async (mode: 'screen' | 'explain') => {
    if (asking) return
    const brief = filtered.slice(0, 30).map(r => {
      const m = r.metrics || {}
      return `${r.factor.name || '未命名'}｜${familyZh(familyOf(r))}｜${zhOf(r)}｜IC ${fmt(m.rankic, 4)}｜ICIR ${fmt(m.icir, 3)}｜覆盖 ${pct(m.coverage)}｜${r.factor.expression}`
    }).join('\n')
    const filterText = [
      `关键词=${q || '无'}`, `逻辑=${family ? familyZh(family) : '全部'}`,
      `判定=${verdict}`, `股票池=${poolUniverse || '全部'}`,
      `IC下限=${minIc || '无'}`, `ICIR下限=${minIcir || '无'}`,
      `覆盖下限=${minCoverage || '无'}`, `结果数=${filtered.length}`,
    ].join('；')
    const picked = selected.map(r => `${r.factor.name}｜${familyZh(familyOf(r))}｜${zhOf(r)}｜${r.factor.expression}`).join('\n')
    const prompt = mode === 'screen'
      ? `请只基于下面已经落库的研究记录，在当前筛选范围内帮我收敛候选。不要调用工具、不要发起回测、不要修改权重或创建账户。\n筛选条件：${filterText}\n候选（最多30条，按当前排序）：\n${brief}\n请输出：①建议保留的3—5个因子及理由（必须引用上面的数字）②它们之间可能重复的投资逻辑（共线风险）③缺失的证据（未提供的指标、成本、样本区间、数据版本）④下一步最值得做的检验。禁止编造未给出的数值，禁止声称最优。`
      : `请只解释下面这些因子的经济逻辑与潜在缺陷，不调用工具、不发起回测、不评价未给出的收益数字。\n${picked || '（尚未选择因子）'}\n请逐条说明：①收益来源与机制 ②在什么市场状态下会失效 ③与已选其他因子是否重复 ④需要补哪类证据才能进入组合。若信息不足请直接写“缺失”。`
    setAsking(true); setAdvice(null); setAdviceError(''); setAdviceScope(mode)
    try {
      const response = await api.chatSend('', prompt + ' 用 Markdown 分段。数学推导用 $...$ 或独立行 $$...$$ 的 LaTeX，JSON 中正确转义反斜杠。保留可执行因子表达式为代码。', adviceModel || undefined, `mf-${mode}-${Date.now()}-${Math.random().toString(36).slice(2)}`)
      setAdvice(response)
    } catch (e) {
      setAdviceError(`AI 请求失败：${String((e as Error).message || e)}`)
    } finally { setAsking(false) }
  }

  const aiText = advice?.messages.filter(m => m.role === 'assistant').at(-1)?.text || ''

  const overlapPanel = selected.length >= 2 && <HoldingOverlap onDiagnostic={()=>setTab('diag')} picks={selected.map((r,i) => ({
    id: r.factor.id, name: r.factor.name || r.runId, expression: r.factor.expression, weight: normalized[i]?.weight ?? 0,
  }))} />

  const handoff = () => {
    if (!valid) return
    const draft: Draft = {
      name: name.trim(),
      expression: selected.map(r => r.factor.expression).join('\n'),
      sources: selected.map(r => ({
        runId: r.runId, name: r.factor.name, verdict: zhOf(r),
        direction: directionOf(r), definition_sha256: r.definition_sha256, factor_id: r.factor.id || r.runId,
        expression: r.factor.expression,
        metrics: { rankic: r.metrics?.rankic, icir: r.metrics?.icir, coverage: r.metrics?.coverage },
      })),
      weights: normalized.map(f => f.weight), universe, capital, top, hold, start,
    }
    try {
      sessionStorage.setItem('certalpha.multifactor.draft.v1', JSON.stringify(draft))
      goto('paper')
    } catch { setError('当前浏览器无法保存临时草案，请检查浏览器存储权限。') }
  }

  const resetFilters = () => {
    setQ(''); setFamily(''); setVerdict('admissible'); setPoolUniverse('')
    setMinIc(''); setMinIcir(''); setMinCoverage(''); setOnlyMetrics(false); setHideDups(true); setSortKey('ic')
  }

  return <div className="multi-lab">
    <header className="multi-header">
      <div>
        <h1>多因子组合实验室</h1>
        <p>从已有研究记录筛选因子，构建组合草案，再进入模拟账户检查执行与账本。</p>
      </div>
      <div className="multi-header-tags">
        <a className="multi-tag" href="?page=paper" target="_blank" rel="noreferrer">
          账户图表服务（Streamlit）
        </a>
        <span className="multi-tag"><ShieldCheck size={15} /> 探索工作区</span>
      </div>
    </header>

    <section className="multi-overview" aria-label="多因子研究流程">
      <div className="multi-overview-copy">
        <h2>多因子研究流程</h2>
        <p>组合效果、成本和风险须由后续账本验证。</p>
      </div>
      <ol className="multi-steps">{stages.map(([title, description], i) => (
        <li key={title}>
          <span className="multi-step-index">{i + 1}</span>
          <div><strong>{title}</strong><small>{description}</small></div>
          {i < stages.length - 1 && <ArrowRight size={15} aria-hidden />}
        </li>
      ))}</ol>
    </section>

    <div className="multi-tabs" role="tablist" aria-label="组合实验室步骤">
      {([['candidates', '筛选因子'], ['compare', '收益与表达式对照'], ['design', '组合配置'], ['diag', '相关性与增量'], ['review', '检查与交接']] as const).map(([id, label]) => (
        <button role="tab" aria-selected={tab === id} key={id} onClick={() => setTab(id)}>{label}</button>
      ))}
    </div>

    {tab === 'compare' ? <Suspense fallback={<p role="status">正在读取历史回放对照…</p>}><ReplayComparison /></Suspense> :
    <div className="multi-layout"><div className="multi-work">
      {tab === 'candidates' && <section>
        <div className="multi-section-title">
          <div>
            <h2>筛选因子池</h2>
            <p>默认只显示可入池记录；切到“全部/未评价”可查看被隐藏的历史候选，未通过预筛的因子不能进入冻结账户。</p>
          </div>
          <div className="multi-pool-actions">
            <span>{filtered.length} / {pool.length} 条 · 可入池 {admissibleCount} · 已选 {selected.length}
              {hideDups && ` · 已折叠重复变体 ${pool.filter(r => (r.duplicate_count ?? 1) > 1 && (r.variant_rank ?? 0) > 0).length} 条`}</span>
            <button type="button" onClick={() => setReloadTick(t => t + 1)}
              title="重新读取历史记录，刚通过预筛的因子会立即出现">
              <RefreshCw size={14} /> 刷新
            </button>
          </div>
        </div>

        {error && <p className="multi-error" role="alert">{error}</p>}
        {!rows && !error && <p role="status" className="multi-empty">正在读取研究记录…</p>}

        {rows && <>
          <div className="multi-filters">
            <label className="mf-search">
              <Search size={15} aria-hidden />
              <input value={q} onChange={e => setQ(e.target.value)}
                placeholder="搜索名称、表达式、逻辑或记录编号" aria-label="关键词" />
            </label>
            <label>投资逻辑
              <select value={family} onChange={e => setFamily(e.target.value)}>
                <option value="">全部逻辑</option>
                {families.map(f => <option key={f} value={f}>{familyZh(f)}</option>)}
              </select>
            </label>
            <label>研究判定
              <select value={verdict} onChange={e => setVerdict(e.target.value as typeof verdict)}>
                <option value="admissible">可入池（预筛/确认通过）</option>
                <option value="prescreen">仅预筛通过</option>
                <option value="confirm">严格确认通过</option>
                <option value="pending">未评价 / 探索性</option>
                <option value="rejected">已拒绝 / 需修订</option>
                <option value="all">全部记录</option>
              </select>
            </label>
            <label>股票池
              <select value={poolUniverse} onChange={e => setPoolUniverse(e.target.value)}>
                <option value="">全部股票池</option>
                {universes.map(u => <option key={u} value={u}>{u}</option>)}
              </select>
            </label>
            <label>IC 下限
              <input type="number" step="0.005" value={minIc} onChange={e => setMinIc(e.target.value)} placeholder="如 0.01" />
            </label>
            <label>ICIR 下限
              <input type="number" step="0.05" value={minIcir} onChange={e => setMinIcir(e.target.value)} placeholder="如 0.10" />
            </label>
            <label>覆盖率下限
              <input type="number" step="0.05" min="0" max="1" value={minCoverage} onChange={e => setMinCoverage(e.target.value)} placeholder="如 0.9" />
            </label>
            <label>排序
              <select value={sortKey} onChange={e => setSortKey(e.target.value as SortKey)}>
                <option value="ic">IC 高→低</option>
                <option value="icir">ICIR 高→低</option>
                <option value="coverage">覆盖率 高→低</option>
                <option value="recent">时间 新→旧</option>
              </select>
            </label>
            <label className="mf-check">
              <input type="checkbox" checked={onlyMetrics} onChange={e => setOnlyMetrics(e.target.checked)} />
              仅看有 IC 或 ICIR 的记录
            </label>
            <label className="mf-check" title="相同表达式的记录只保留一个代表，其余作为变体可在关闭后查看">
              <input type="checkbox" checked={hideDups} onChange={e => setHideDups(e.target.checked)} />
              隐藏重复变体
            </label>
            <button type="button" className="mf-reset" onClick={resetFilters}>
              <RotateCcw size={14} /> 重置
            </button>
          </div>

          {overlapPanel}
          <FactorPoolCharts pool={pool} filtered={filtered} selected={selected.length} />

          <div className="multi-bulk">
            <span><Filter size={14} /> 当前结果 {filtered.length} 条，可入池 {filtered.filter(isAdmissible).length} 条</span>
            <div>
              <button type="button" disabled={!additions.length} title="按当前排序补足至十个，跳过相同表达式和可比性未知记录"
                onClick={() => setChosen(prev => Array.from(new Set([...prev,...additions])).slice(0,10))}>按排序补选 {additions.length} 个</button>
              <button type="button" onClick={() => setChosen([])}>清空选择</button>
            </div>
          </div>

          {chosen.length >= 10 && <p role="status">草案已选满 10 个因子。取消一项即可加入其他因子。</p>}
          {!filtered.length && <div className="multi-empty">
            <Layers3 size={21} />
            <strong>当前筛选条件下没有记录</strong>
            <p>放宽判定、指标下限或关键词后重试；历史记录里未通过预筛的因子也会出现在“全部记录”。</p>
          </div>}

          {!!filtered.length && <div className="multi-table-wrap">
            <table className="multi-table">
              <thead><tr>
                <th aria-label="选择" /><th>因子</th><th>判定</th>
                <th>IC</th><th>ICIR</th><th>覆盖</th><th>换手</th><th>夏普</th><th>回撤</th>
              </tr></thead>
              <tbody>{filtered.map(row => {
                const m = row.metrics || {}
                const checked = chosen.includes(row.runId)
                const ok = isAdmissible(row)
                return <tr key={row.runId} className={checked ? 'picked' : ''}>
                  <td>
                    <input type="checkbox" checked={checked} disabled={!checked && chosen.length >= 10} aria-label={`选择 ${row.factor.name}`}
                      onChange={() => toggle(row.runId)} />
                  </td>
                  <td>
                    <div className="mf-name">
                      <button type="button" className="mf-open" onClick={() => setDetail(row)}
                        title="查看表达式、指标与研究信息">
                        {row.factor.name || '未命名因子'}
                      </button>
                      <em className={ok ? 'ok' : ''}>{familyZh(familyOf(row))}</em>
                      {isCompositeExpression(row.factor.expression)
                        && <em className="mf-kind" title="表达式顶层有多段子信号相加，属复合因子">复合</em>}
                      {(row.duplicate_count ?? 1) > 1
                        && <em className="mf-kind" title={`相同表达式共 ${row.duplicate_count} 条，当前为第 ${(row.variant_rank ?? 0) + 1} 个变体；优先保留指标完整者`}>重复 ×{row.duplicate_count}</em>}
                      {row.comparability === 'unknown'
                        && <em className="mf-kind" title={`缺少 ${(row.comparability_missing || []).join('、')}，不参与正式横向比较`}>口径未知</em>}
                      {row.comparability === 'partial'
                        && <em className="mf-kind" title={`缺少 ${(row.comparability_missing || []).join('、')}`}>口径不全</em>}
                    </div>
                    <FactorExpression expression={row.factor.expression} />
                    <small>{row.runId} · {row.data_universe || '股票池待核实'}</small>
                  </td>
                  <td><span className={row.research_verdict === 'confirm_passed' ? 'multi-verdict good' : 'multi-verdict'}>{zhOf(row)}</span></td>
                  <td className="num">{fmt(m.rankic, 4)}</td>
                  <td className="num">{fmt(m.icir, 3)}</td>
                  <td className="num">{pct(m.coverage)}</td>
                  <td className="num">{pct(m.turnover)}</td>
                  <td className="num">{fmt(m.sharpe, 2)}</td>
                  <td className="num">{pct(m.max_dd)}</td>
                </tr>
              })}</tbody>
            </table>
          </div>}

          <section className="weight-advice mf-ai">
            <div>
              <h2><Sparkles size={15} /> AI 辅助筛选</h2>
              <p>把当前筛选条件与候选摘要交给模型；模型只做逻辑收敛与证据缺口提示，不改权重、不发起回测。</p>
            </div>
            <div className="mf-ai-buttons">
              <GenerationModelSelect label="筛选模型" value={adviceModel} onChange={setAdviceModel} disabled={asking || advice?.status === 'running'}/>
              <button type="button" disabled={asking || advice?.status === 'running' || !filtered.length} onClick={() => void askAI('screen')}>
                {asking && adviceScope === 'screen' ? '正在生成…' : '帮我收敛候选'}
              </button>
              <button type="button" disabled={asking || advice?.status === 'running' || !selected.length} onClick={() => void askAI('explain')}>
                {asking && adviceScope === 'explain' ? '正在生成…' : '解释已选逻辑'}
              </button>
            </div>
            {adviceError && <p role="alert" className="multi-error">{adviceError}</p>}
            {advice && <div className="weight-advice-result">
              <small>模型：{advice.model || '服务未返回'} · 会话 {advice.id}{advice.status === 'running' ? ' · 等待回复' : ''}</small>
              {aiText ? <AssistantAnswer text={aiText} model={advice.model || undefined} /> : <p>{advice.status === 'running' ? '等待模型回复…' : `本次未返回可展示建议（${advice.status}）。`}</p>}
            </div>}
          </section>
        </>}

        <div className="multi-actions">
          <button className="multi-primary" onClick={() => setTab('design')} disabled={!selected.length}>
            配置组合 <ArrowRight size={15} />
          </button>
          <button onClick={() => goto('history')}>查看研究记录</button>
        </div>
      </section>}

      {tab === 'design' && <section>
        <div className="multi-section-title">
          <div>
            <h2>组合与执行配置</h2>
            <p>手动输入正权重，系统按总和归一化；建议仅供研究，不会自动修改配置。</p>
          </div>
        </div>
        <div className="multi-configuration">
          <label>组合名称<input value={name} onChange={e => setName(e.target.value)} /></label>
          <label>股票池<select value={universe} onChange={e => setUniverse(e.target.value)}>
            <option value="hs300">沪深 300 可用数据</option>
            <option value="a500">中证 A500 可用数据</option>
            <option value="zz1000">中证 1000 可用数据</option>
          </select></label>
          <label>初始资金（元）<input type="number" min="1" value={capital} onChange={e => setCapital(e.target.value)} /></label>
          <label>目标持股数<input type="number" min="1" step="1" value={top} onChange={e => setTop(e.target.value)} /></label>
          <label>调仓间隔（交易日）<input type="number" min="1" step="1" value={hold} onChange={e => setHold(e.target.value)} /></label>
          <label>预热起始日<input type="date" value={start} onChange={e => setStart(e.target.value)} /></label>
        </div>
        <div className="multi-method">
          <div><strong>合成方法</strong><p>各因子截面百分位排序后按权重合成 · 不自动中性化</p></div>
          <span>现有账户实现</span>
        </div>
        <section className="weight-editor" aria-label="因子权重">
          <div className="multi-section-title">
            <div><h2>因子权重</h2><p>输入比例或相对数值，保存时按总和归一化；零权重的因子请取消选择。</p></div>
            <button type="button" onClick={() => setWeights(Object.fromEntries(selected.map(r => [r.runId, '1'])))}>恢复等权</button>
          </div>
          {selected.length === 0 && <p className="multi-empty">先返回筛选因子。</p>}
          {selected.map((row, i) => <label key={row.runId} className="weight-row">
            <span><strong>{row.factor.name}</strong><small>{zhOf(row)} · {directionOf(row) === -1 ? "反向" : "正向"}</small></span>
            <input type="number" min="0.001" step="any" aria-label={`${row.factor.name} 权重`}
              value={weightValues[i]} onChange={e => setWeights(w => ({ ...w, [row.runId]: e.target.value }))} />
            <span>{normalized[i] ? `${(normalized[i].weight * 100).toFixed(2)}%` : '—'}</span>
          </label>)}
          {weightError && <p role="alert" className="multi-error">{weightError}</p>}
        </section>
        {overlapPanel}
        <section className="weight-advice">
          <div>
            <h2>AI 优化建议</h2>
            <p>基于当前草案生成建议；尚未提供相关性与同口径成本时，AI 应明确说明证据缺口。</p>
          </div>
          <GenerationModelSelect label="权重建议模型" value={adviceModel} onChange={setAdviceModel} disabled={asking || advice?.status === 'running'}/>
          <button type="button" disabled={selected.length < 2 || !!weightError || asking || advice?.status === 'running'}
            onClick={async () => {
              if (selected.length < 2 || weightError || asking) return
              setAsking(true); setAdvice(null); setAdviceError(''); setAdviceScope('weight')
              const prompt = `请只对以下多因子探索草案提出权重优化建议，不调用工具、不发起回测、不修改权重或创建账户。已知信息：${scope}。这些仅是探索记录，未提供同口径相关性矩阵、账本成本、样本区间、代码和数据版本时，标为缺失，不得编造数值或声称最优。请说明可检验的调整思路、风险与所需证据；区分假设和已观察事实，不使用正式留出或前向终评结果作为搜索奖励。`
              try {
                const response = await api.chatSend('', prompt + ' 用 Markdown 分段。数学推导用 $...$ 或独立行 $$...$$ 的 LaTeX，JSON 中正确转义反斜杠。保留可执行因子表达式为代码。', adviceModel || undefined, `weight-${Date.now()}-${Math.random().toString(36).slice(2)}`)
                setAdvice(response)
              } catch (e) { setAdviceError(`AI 请求失败：${String((e as Error).message || e)}`) } finally { setAsking(false) }
            }}>
            {asking && adviceScope === 'weight' ? '正在生成…' : '获取 AI 建议'}
          </button>
          {adviceError && <p role="alert" className="multi-error">{adviceError}</p>}
          {advice && <div className="weight-advice-result">
            <small>模型：{advice.model || '服务未返回'} · 会话 {advice.id}{adviceScope !== 'weight' ? ' · 建议来自其他页面操作，请重新获取' : ''}</small>
            {aiText ? <AssistantAnswer text={aiText} model={advice.model || undefined} /> : <p>{advice.status === 'running' ? '等待模型回复…' : `本次未返回可展示建议（${advice.status}）。`}</p>}
          </div>}
        </section>
        <div className="multi-note">
          <Network size={18} />
          <p><strong>相关性与风险暴露</strong><br />相关性、组合 IC 与净增量已接入“相关性与增量”标签；行业与市值暴露仍未接入，不能据此判断风格分散。</p>
        </div>
        <div className="multi-actions">
          <button onClick={() => setTab('candidates')}>返回筛选</button>
          <button className="multi-primary" onClick={() => setTab('review')}>检查交接 <ArrowRight size={15} /></button>
        </div>
      </section>}

      {tab === 'diag' && <section>
        <div className="multi-section-title">
          <div>
            <h2>相关性与增量</h2>
            <p>先看已选因子是否在讲同一件事，再看组合有没有超过最强单因子。结果只描述历史截面，不含成本与容量。</p>
          </div>
          <span>{selected.length} 个因子 · {universe}</span>
        </div>
        <div className="multi-actions">
          <label>评价范围 <select value={period} onChange={e=>setPeriod(e.target.value)}>
            <option value="24">最近 24 个已到期调仓日</option>
            <option value="60">最近 60 个已到期调仓日</option>
            <option value="all">全部可用历史</option>
            <option value="custom">自定义区间</option>
          </select></label>
          {custom && <>
            <label>诊断起始日 <input type="date" value={fromDate} onChange={e=>setFromDate(e.target.value)} /></label>
            <label>诊断截止日 <input type="date" value={toDate} onChange={e=>setToDate(e.target.value)} /></label>
          </>}
          <span>预测期与调仓间隔一致，均为 {hold} 个交易日</span>
        </div>
        <MultifactorDiagnostics
          universe={universe}
          key={diagnosticKey}
          topN={Number(top)}
          horizon={Number(hold)}
          maxDates={custom || period === 'all' ? null : Number(period)}
          startDate={custom ? fromDate : undefined} endDate={custom ? toDate : undefined}
          rebalanceDays={Number(hold)}
          disabled={!!diagnosticIssue} disabledReason={diagnosticIssue}
          factors={diagnosticFactors}
        />
        <div className="multi-actions">
          <button onClick={() => setTab('design')}>返回配置</button>
          <button className="multi-primary" onClick={() => setTab('review')}>检查交接 <ArrowRight size={15} /></button>
        </div>
      </section>}

      {tab === 'review' && <section>
        <div className="multi-section-title">
          <div><h2>检查与交接</h2><p>下方是尚未冻结的草案。进入模拟账户后仍需核对并主动确认。</p></div>
        </div>
        <ul className="multi-checks">
          <li><CircleCheck size={17} /><span>已选 {selected.length} 个因子，{confirmed} 个标记严格确认通过。</span></li>
          <li><ListChecks size={17} /><span>股票池与历史数据、公司行动及代码版本由模拟账户重新检查。</span></li>
          <li><ShieldCheck size={17} /><span>模拟观察不代表正式前向评价或真实成交；所有研究来源、公式、参数和方向均须通过核验后才能冻结。</span></li>
        </ul>
        {selected.length >= 2 && <MultifactorDiagnostics
          compact
          autoStart
          universe={universe}
          key={diagnosticKey}
          topN={Number(top)}
          horizon={Number(hold)}
          maxDates={custom || period === 'all' ? null : Number(period)}
          startDate={custom ? fromDate : undefined} endDate={custom ? toDate : undefined}
          rebalanceDays={Number(hold)}
          disabled={!!diagnosticIssue} disabledReason={diagnosticIssue}
          factors={diagnosticFactors}
        />}
        {selected.length < 2 && <p className="multi-error">至少选择两个因子。</p>}
        {weightError && <p className="multi-error">{weightError}</p>}
        {selected.length > 10 && <p className="multi-error">模拟账户最多支持十个因子。</p>}
        {duplicate && <p className="multi-error">所选记录包含重复编号或表达式，请删除重复项。</p>}
        {!!inadmissible.length && <div className="multi-error">
          有 {inadmissible.length} 个因子未通过预筛（{inadmissible.map(r => r.factor.name).join('、')}），不能进入冻结账户。
          <button type="button" className="mf-inline" onClick={() => setChosen(inadmissible.map(r => r.runId))}>仅保留它们</button>
          <button type="button" className="mf-inline" onClick={() => setChosen(selected.filter(isAdmissible).map(r => r.runId))}>移出未通过项</button>
        </div>}
        {!valid && selected.length >= 2 && selected.length <= 10 && !duplicate && !inadmissible.length
          && <p className="multi-error">请填写名称、至少一万元资金、1–100 只持股、1–60 日调仓及预热起始日。</p>}
        <div className="multi-actions">
          <button onClick={() => setTab('design')}>返回配置</button>
          <button className="multi-primary" disabled={!valid} onClick={handoff}>带入模拟账户 <ArrowRight size={15} /></button>
        </div>
      </section>}
    </div>

      <aside className="multi-summary">
        <div className="multi-summary-head"><h2>组合草案</h2><span>未冻结</span></div>
        <div className="multi-donut" role="img" aria-label={selected.length ? `${selected.length} 个因子，权重已按总和归一化` : '尚未选择因子'}>
          <div><strong>{selected.length}</strong><small>已选因子</small></div>
        </div>
        <p className="multi-summary-note">{selected.length
          ? (weightError ? '请填写有效权重' : '自定义权重 · 归一化展示')
          : '选择至少两个因子以构建草案'}</p>
        <ul className="multi-selected">{selected.map((row, i) => (
          <li key={row.runId}>
            <span>{row.factor.name}</span>
            <strong>{normalized[i] ? `${(normalized[i].weight * 100).toFixed(2)}%` : '—'}</strong>
          </li>
        ))}</ul>
        <div className="multi-boundary">
          <strong>证据边界</strong>
          <p>权重仅为草案配置，不代表持仓权重、收益或风险贡献。相关性热力图只描述历史截面同质性，不代表前向表现。</p>
        </div>
      </aside>
    </div>}
    {detail && <FactorDetail row={detail} selected={chosen.includes(detail.runId)}
      full={!chosen.includes(detail.runId) && chosen.length >= 10}
      onToggle={() => toggle(detail.runId)} onClose={() => setDetail(null)} />}
  </div>
}

