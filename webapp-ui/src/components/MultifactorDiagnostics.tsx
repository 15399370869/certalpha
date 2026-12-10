// 组合层诊断 — 相关性热力图 / 正交化建议 / 组合 IC/ICIR 与净增量
// 只读描述性诊断：不重算历史记录、不计成本、不做样本外切分。
import { useEffect, useRef, useState } from 'react'
import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertTriangle, Calculator, Loader2 } from 'lucide-react'
import { api, type MultifactorDiagnostics } from '../lib/api'
import { TargetComparisonTable } from './TargetComparisonTable'
import { FactorExpression } from './FactorExpression'
import { FactorCorrelationHeatmap } from './FactorCorrelationHeatmap'

const AXIS = { fill: 'var(--color-muted)', fontSize: 11 }
const DIAG_STORE = 'certalpha.mf.diag.v3'
const TIP = {
  contentStyle: {
    background: 'var(--color-panel)', border: '1px solid var(--color-line)',
    borderRadius: 6, fontSize: 12,
  },
  labelStyle: { color: 'var(--color-muted)' },
}
const num = (v: number | null | undefined, d = 3) => (
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—'
)
const pct = (v: number | null | undefined) => (
  typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(0)}%` : '—'
)

type Factor = { name: string; expression: string; weight: number }

export function MultifactorDiagnostics({ factors, universe, disabled, disabledReason, topN, compact = false, autoStart = false,
  horizon = 5, rebalanceDays = 20, maxDates = 24 }: {
  factors: Factor[]
  universe: string
  topN: number
  disabledReason?: string
  disabled?: boolean
  compact?: boolean
  autoStart?: boolean
  horizon?: number
  rebalanceDays?: number
  maxDates?: number
}) {
  const [status, setStatus] = useState<'idle' | 'running' | 'done' | 'error' | 'cancelled'>('idle')
  const [result, setResult] = useState<MultifactorDiagnostics | null>(null)
  const [error, setError] = useState('')
  const [startedAt, setStartedAt] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [stage, setStage] = useState('')
  const [progress, setProgress] = useState(0)
  const [hint, setHint] = useState('')
  const mounted = useRef(true)
  const timer = useRef<number | null>(null)
  const autoSig = useRef('')
  const jobIdRef = useRef('')

  const sig = (list: { expression: string; weight: number }[]) =>
    list.map(f => `${f.expression}|${(f.weight ?? 0).toFixed(4)}`).join(';')
  const currentKey = JSON.stringify([universe,topN,horizon,rebalanceDays,maxDates,factors])
  const stale = result != null && (
    result.window.universe !== universe || sig(result.factors) !== sig(factors)
  )
  // 任务状态写入会话存储：切标签页/返回页面时恢复，不再从 0 秒重算。
  const saveJob = (next: { status: 'running' | 'done' | 'error'; jobId: string
    startedAt: number; result?: MultifactorDiagnostics | null; error?: string }) => {
    try {
      sessionStorage.setItem(DIAG_STORE, JSON.stringify({
        ...next, sig: currentKey, universe,
      }))
    } catch { /* 浏览器禁用存储时仅保留内存状态 */ }
  }
  const liveJobKey = () => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(DIAG_STORE) || 'null')
      return saved && saved.status === 'running' && saved.sig === currentKey
    } catch { return false }
  }

  useEffect(() => { mounted.current=true; return () => { mounted.current=false; if (timer.current) window.clearTimeout(timer.current) } }, [])
  useEffect(() => {
    if (status !== 'running' || !startedAt) return
    const t = window.setInterval(() => setElapsed(Math.round((Date.now() - startedAt) / 1000)), 1000)
    return () => window.clearInterval(t)
  }, [status, startedAt])

  const poll = async (jobId: string) => {
    try {
      const snap = await api.multifactorDiagnosticsGet(jobId)
      if (!mounted.current) return
      setStage(snap.stage || '')
      setProgress(typeof snap.progress === 'number' ? snap.progress : 0)
      setHint(snap.hint || '')
      if (snap.status === 'done' && snap.result) {
        setResult(snap.result); setStatus('done')
        saveJob({ status: 'done', jobId, startedAt, result: snap.result })
        return
      }
      if (snap.status === 'cancelled') {
        setStatus('cancelled')
        saveJob({ status: 'error', jobId, startedAt, error: '诊断已被用户取消' })
        return
      }
      if (snap.status === 'error') {
        const msg = snap.error || '诊断计算失败'
        setError(msg); setStatus('error')
        saveJob({ status: 'error', jobId, startedAt, error: msg })
        return
      }
      timer.current = window.setTimeout(() => void poll(jobId), 2500)
    } catch (e) {
      setError(`无法读取诊断状态：${String((e as Error).message || e)}`); setStatus('error')
    }
  }

  // 挂载时恢复同一任务的进度/结果；参数未变才续轮询，参数已变则只保留旧结果并提示。
  useEffect(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(DIAG_STORE) || 'null')
      if (disabled || !saved?.jobId || saved.sig !== currentKey) return
      jobIdRef.current = saved.jobId
      setStartedAt(saved.startedAt || 0)
      if (saved.status === 'running' && saved.sig === currentKey) {
        autoSig.current = currentKey
        setStatus('running')
        timer.current = window.setTimeout(() => void poll(saved.jobId), 800)
      } else if (saved.status === 'done' && saved.result) {
        setResult(saved.result); setStatus('done')
        if (saved.sig === currentKey) autoSig.current = currentKey
      } else if (saved.status === 'error' && saved.sig === currentKey) {
        setError(saved.error || '诊断计算失败'); setStatus('error')
      }
    } catch { /* 无存储时保持初始状态 */ }
    // 只在首次挂载恢复；后续交给 status/result 驱动
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const start = async () => {
    if (disabled || status === 'running') return
    setStatus('running'); setError(''); setResult(null); setStartedAt(Date.now()); setElapsed(0)
    setStage('排队中'); setProgress(0); setHint('')
    try {
      const r = await api.multifactorDiagnosticsStart({
        factors, universe, top_n: topN, horizon, rebalance_days: rebalanceDays, max_dates: maxDates,
      })
      if (!mounted.current) return
      jobIdRef.current = r.jobId
      saveJob({ status: 'running', jobId: r.jobId, startedAt: Date.now() })
      if (r.status === 'done') {
        const snap = await api.multifactorDiagnosticsGet(r.jobId)
        if (!mounted.current) return
        if (snap.result) {
          setResult(snap.result); setStatus('done')
          saveJob({ status: 'done', jobId: r.jobId, startedAt: Date.now(), result: snap.result })
          return
        }
      }
      timer.current = window.setTimeout(() => void poll(r.jobId), 2000)
    } catch (e) {
      setError(`启动失败：${String((e as Error).message || e)}`); setStatus('error')
    }
  }

  const cancel = async () => {
    const id = jobIdRef.current
    if (!id) return
    try {
      await api.multifactorDiagnosticsCancel(id)
      setStatus('cancelled')
      saveJob({ status: 'error', jobId: id, startedAt, error: '诊断已被用户取消' })
    } catch (e) {
      setError(`取消失败：${String((e as Error).message || e)}`)
    }
  }

  // 检查与交接页只展示热力图：进入页面或因子变更时自动计算，
  // 与“相关性与增量”页共用同一诊断缓存键（同 factors/universe/参数）。
  useEffect(() => {
    if (!compact || !autoStart || disabled || status === 'running') return
    const key = currentKey
    if (autoSig.current === key) return
    if (liveJobKey()) return // 同参数任务已在后台运行，交给挂载恢复继续轮询
    autoSig.current = key
    void start()
    // start 依赖当前 factors/status；由 key 与 status 守卫避免重复触发。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compact, autoStart, disabled, status, universe, factors])

  const dropData = (result?.composite.drop_one || []).filter(d=>d.delta_icir != null).map(d => ({
    name: d.name.length > 8 ? `${d.name.slice(0, 8)}…` : d.name,
    delta: d.delta_icir ?? 0,
  }))

  if (compact) {
    return <section className="mf-review-corr" aria-label="因子相关性热力图">
      <div className="mf-review-corr-head">
        <div>
          <h2>因子相关性热力图</h2>
          <p>逐日截面秩相关的平均值；只描述已选因子在历史截面上的同质性，
            不构成收益、容量或前向有效性证据。</p>
        </div>
        <button type="button" className="mf-inline" onClick={() => void start()}
          disabled={disabled || status === 'running'}>
          {status === 'running' ? `计算中 ${elapsed}s` : '刷新相关性'}
        </button>
      </div>
      {disabled && <p className="multi-error">{disabledReason || "请检查组合参数。"} </p>}
      {status === 'error' && <p role="alert" className="multi-error">{error}</p>}
      {status === 'running' && <div className="mf-diag-run-note">
        <p>{stage || '正在装载 PIT 面板'} · {Math.round(progress * 100)}% · 已 {elapsed}s</p>
        <div style={{ height: 4, background: 'var(--color-line)', borderRadius: 2, margin: '6px 0' }}>
          <div style={{ width: `${Math.round(progress * 100)}%`, height: 4, background: 'var(--color-brand)', borderRadius: 2, transition: 'width .3s' }} />
        </div>
        {hint && <small>{hint}</small>}
        <button type="button" className="mf-inline" onClick={() => void cancel()}>取消</button>
      </div>}
      {status === 'cancelled' && <p className="mf-diag-run-note">本次诊断已取消，不会继续占用服务资源。</p>}
      {status === 'idle' && !disabled && <p className="mf-diag-run-note">准备计算相关性…</p>}
      {result && <>
        {stale && <p className="multi-error">当前股票池、因子或权重已变更，下方热力图对应旧配置，正在刷新。</p>}
        <FactorCorrelationHeatmap corr={result.corr} compact />
      </>}
    </section>
  }

  return <section className="mf-diag" aria-label="组合诊断">
    <div className="mf-diag-head">
      <div>
        <h2>相关性与信号增量</h2>
        <p>用与模拟账户相同的口径重算：因子截面百分位加权 → Spearman IC → ICIR。
          该差值不含交易成本，未做独立样本外检验，不代表收益改善。（{result?.window.horizon ?? horizon} 日预测 ·
          每 {result?.window.rebalance_days ?? rebalanceDays} 个交易日取样）</p>
      </div>
      <button type="button" className="mf-diag-run" onClick={() => void start()}
        disabled={disabled || status === 'running'}>
        {status === 'running' ? <Loader2 size={15} className="mf-spin" /> : <Calculator size={15} />}
        {status === 'running' ? `计算中 ${elapsed}s` : '计算诊断'}
      </button>
    </div>

    {disabled && <p className="multi-error">{disabledReason || "请检查组合参数。"} </p>}
    {status === 'error' && <p role="alert" className="multi-error">{error}</p>}
    {status === 'running' && <div className="mf-diag-run-note">
      <p>{stage || '正在装载 PIT 面板'} · {Math.round(progress * 100)}% · 已 {elapsed}s</p>
      <div style={{ height: 4, background: 'var(--color-line)', borderRadius: 2, margin: '6px 0' }}>
        <div style={{ width: `${Math.round(progress * 100)}%`, height: 4, background: 'var(--color-brand)', borderRadius: 2, transition: 'width .3s' }} />
      </div>
      {hint && <small>{hint}</small>}
      <button type="button" className="mf-inline" onClick={() => void cancel()}>取消</button>
    </div>}
    {status === 'cancelled' && <p className="mf-diag-run-note">本次诊断已取消；可重新发起，不会从旧任务继续。</p>}

    {result && <>
        {stale && <p className="multi-error">当前股票池、因子或权重已变更，下方结果对应旧配置，请重新计算。</p>}
      <div className="mf-diag-kpis">
        <div><span>组合 IC 均值</span><strong>{num(result.composite.ic_mean, 4)}</strong>
          <small>最强单因子 {num(result.composite.best_single.icir, 2)} ICIR</small></div>
        <div><span>组合 ICIR</span><strong>{num(result.composite.icir, 3)}</strong>
          <small>t = {num(result.composite.ic_t, 2)} · 正 IC {pct(result.composite.pos_rate)}</small></div>
        <div className={result.composite.net_incremental_icir != null && result.composite.net_incremental_icir > 0 ? 'good' : ''}>
          <span>同样本 ICIR 差值</span>
          <strong>{result.composite.net_incremental_icir == null ? '—' : `${result.composite.net_incremental_icir > 0 ? '+' : ''}${result.composite.net_incremental_icir.toFixed(3)}`}</strong>
          <small>组合 − 「{result.composite.best_single.name}」</small>
        </div>
        <div><span>有效截面</span><strong>{result.composite.n}</strong>
          <small>{result.window.start} → {result.window.end}</small></div>
        <div><span>截面股票数</span><strong>{result.coverage.mean_stocks}</strong>
          <small>最少 {result.coverage.min_stocks} 只</small></div>
      </div>

      <TargetComparisonTable dates={result.target_comparison || []} universe={result.window.universe} topN={topN} added={factors.at(-1)?.name || ''} />
      <div className="mf-diag-hints">
        {result.hints.map(h => <p key={h}><AlertTriangle size={14} />{h}</p>)}
      </div>

      {result.exposure && !result.exposure.error && <div className="mf-stab">
        <div className="mf-stab-head">
          <strong>目标持仓暴露（{result.exposure.date || '最新截面'} · top {result.exposure.top_n}）</strong>
          <span>相对股票池等权基准；单日截面描述，不是风险模型归因</span>
          <span>行业为 CSMAR 行业代码</span>
        </div>
        <div className="mf-stab-cards">
          <div><span>市值分位</span><strong>{pct(result.exposure.size?.portfolio_pct)}</strong><small>1=最大；基准 0.5</small></div>
          <div><span>流动性分位</span><strong>{pct(result.exposure.liquidity?.portfolio_pct)}</strong><small>成交额分位；基准 0.5</small></div>
          <div><span>有效持仓数</span><strong>{num(result.exposure.concentration?.effective_n, 1)}</strong><small>HHI 倒数</small></div>
          <div className={result.exposure.constrained?.feasible ? 'good' : 'bad'}>
            <span>约束预览</span>
            <strong>{result.exposure.constrained?.feasible ? '可行' : '不可行'}</strong>
            <small>单股 ≤ {pct(result.exposure.constrained?.limits.max_weight)} · 行业 ±{pct(result.exposure.constrained?.limits.industry_deviation)}</small>
          </div>
        </div>
        <div className="mf-table-wrap mf-diag-table">
          <table className="multi-table">
            <thead><tr><th>行业</th><th>组合</th><th>基准</th><th>主动偏离</th></tr></thead>
            <tbody>{(result.exposure.industries || []).slice(0, 8).map(r => <tr key={r.name}>
              <td>{r.name}</td>
              <td className="num">{pct(r.portfolio)}</td>
              <td className="num">{pct(r.benchmark)}</td>
              <td className="num">{r.active > 0 ? '+' : ''}{(r.active * 100).toFixed(2)}%</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="mf-chart-note">{result.exposure.claim}</p>
        {result.exposure.constrained?.reason && <p className="multi-error">
          约束不可行：{result.exposure.constrained.reason}
        </p>}
      </div>}
      {result.exposure?.error && <p className="mf-chart-note">暴露报告未生成：{result.exposure.error}</p>}

      {result.stability && <div className="mf-stab">
        <div className="mf-stab-head">
          <strong>分期稳定性</strong>
          <span>以 {result.stability.split} 切分；只在半段成立的边缘不能上账户</span>
        </div>
        <div className="mf-stab-cards">
          <div>
            <span>前半段 {result.stability.first.start} → {result.stability.first.end}</span>
            <strong>{num(result.stability.first.icir)}</strong>
            <small>IC {num(result.stability.first.ic_mean, 4)} · n={result.stability.first.n}</small>
          </div>
          <div>
            <span>后半段 {result.stability.second.start} → {result.stability.second.end}</span>
            <strong>{num(result.stability.second.icir)}</strong>
            <small>IC {num(result.stability.second.ic_mean, 4)} · n={result.stability.second.n}</small>
          </div>
          <div className={result.stability.sign_consistent ? 'good' : 'bad'}>
            <span>IC 变化（后 − 前）</span>
            <strong>{result.stability.ic_decay > 0 ? '+' : ''}{result.stability.ic_decay.toFixed(4)}</strong>
            <small>{result.stability.sign_consistent ? '符号一致' : '符号翻转，边缘不稳'}</small>
          </div>
        </div>
      </div>}

      {result.field_coverage.length > 0 && <p className="mf-chart-note">
        字段覆盖：{result.field_coverage.map(f => (
          `${f.field} ${f.coverage == null ? '—' : `${(f.coverage * 100).toFixed(0)}%`}${f.last_date ? `（至 ${f.last_date}）` : ''}`
        )).join(' · ')}
      </p>}

      <div className="mf-diag-grid">
        <FactorCorrelationHeatmap corr={result.corr} />

        <figure className="mf-chart">
          <figcaption>
            <strong>逐项剔除检验（完整组合 ICIR − 剔除后 ICIR）</strong>
            <p>完整组合减去剔除该因子后的 ICIR，使用配对样本。正值表示本窗口内加入它后 ICIR 较高。缺失值不绘制。</p>
          </figcaption>
          <ResponsiveContainer width="100%" height={190}>
            <BarChart data={dropData} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
              <XAxis dataKey="name" tick={AXIS} axisLine={false} tickLine={false} interval={0} />
              <YAxis tick={AXIS} axisLine={false} tickLine={false} width={36} />
              <Tooltip {...TIP} />
              <ReferenceLine y={0} stroke="var(--color-muted)" />
              <Bar dataKey="delta" name="ΔICIR">
                {dropData.map(d => <Cell key={d.name} fill={d.delta < 0 ? 'var(--color-warn)' : 'var(--color-brand)'} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </figure>
      </div>

      <div className="mf-table-wrap mf-diag-table">
        <table className="multi-table">
          <thead><tr>
            <th>因子</th><th>IC</th><th>ICIR</th><th>t</th><th>正 IC</th>
            <th>覆盖</th><th>正交序</th><th>残差 ICIR</th><th>增量</th>
          </tr></thead>
          <tbody>{result.factors.map(f => {
            const o = result.orthogonal.find(x => x.name === f.name)
            return <tr key={f.name}>
              <td><div className="mf-name"><strong>{f.name}</strong></div>
                <FactorExpression expression={f.expression} /></td>
              <td className="num">{num(f.ic_mean, 4)}</td>
              <td className="num">{num(f.icir, 3)}</td>
              <td className="num">{num(f.ic_t, 2)}</td>
              <td className="num">{pct(f.pos_rate)}</td>
              <td className="num">{pct(f.coverage)}</td>
              <td className="num">{o ? o.order : '—'}</td>
              <td className="num">{o ? num(o.residual_icir, 3) : '—'}</td>
              <td className="num">{o ? `${o.incremental_icir > 0 ? '+' : ''}${o.incremental_icir.toFixed(3)}` : '—'}</td>
            </tr>
          })}</tbody>
        </table>
      </div>

      <p className="mf-chart-note">{result.claim_boundary}</p>
    </>}
  </section>
}
