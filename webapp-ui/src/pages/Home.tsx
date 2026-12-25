import '../styles/research-lists.css'
// 首页(方案 §10): 开始任务 / 继续未完成 / 最近结果 / 数据模式·服务状态·能力限制
import { useEffect, useState } from 'react'
import { FlaskConical, MessageSquare, RotateCcw, XCircle, FileSearch, ArrowUpRight, BookOpenText } from 'lucide-react'
import { api, type ActiveTaskEntry, type HistoryRow, type Overview } from '../lib/api'
import { useWorkspace } from '../state'
import { LoadingBlock } from '../components/LoadingBlock'
import { EvidenceGradeBadge } from '../components/EvidenceGradeBadge'

const KIND_ZH: Record<string, string> = {
  prescreen: '预筛', confirm: '严格确认', ai_generate: 'AI 生成',
}
const STATUS_ZH: Record<string, string> = {
  queued: '排队中', running: '运行中', success: '成功结束', rejected: '已拒绝',
  needs_revision: '需修订', duplicate: '重复', failed: '失败',
  cancelled: '已取消', interrupted: '已中断（服务重启）',
  not_evaluated: '未评价', blacklisted: '已跳过', timeout: '运行超时',
}
const EXECUTION_ZH: Record<string, string> = {
  created: '已创建', queued: '排队中', running: '运行中', succeeded: '执行完成',
  static_check_failed: '静态检查未通过', data_error: '数据错误',
  infra_error: '工程错误', timed_out: '运行超时', cancelled: '已取消',
  interrupted: '服务重启中断',
}
const VERDICT_ZH: Record<string, string> = {
  draft: '草稿（证据不完整）', needs_revision: '需修订',
  prescreen_rejected: '预筛拒绝', prescreen_passed: '预筛通过（非正式有效）',
  confirm_rejected: '确认拒绝', confirm_passed: '确认通过',
  not_evaluated: '未判定',
}

interface ActiveItem {
  rid: string
  kind?: string
  status?: string
  startedAt?: string
  expression?: string
}

function elapsed(startedAt?: string): string {
  if (!startedAt) return '—'
  const t = new Date(startedAt.replace(' ', 'T')).getTime()
  if (Number.isNaN(t)) return '—'
  const s = Math.max(0, Math.floor((Date.now() - t) / 1000))
  if (s < 60) return `${s}s`
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`
}

export function HomePage() {
  const { goto, openTask } = useWorkspace()
  const [act, setAct] = useState<ActiveItem[]>([])
  const [hist, setHist] = useState<HistoryRow[]>([])
  const [ov, setOv] = useState<Overview | null>(null)
  const [hasKey, setHasKey] = useState<boolean | null>(null)
  const [activeState, setActiveState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [historyState, setHistoryState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [err, setErr] = useState('')

  const load = async () => {
    try {
      const a = await api.activeTasks()
      const bag: Record<string, ActiveTaskEntry> = { ...(a.active ?? {}), ...(a.inMemory ?? {}) }
      setAct(Object.entries(bag).map(([rid, e]) => ({ rid, kind: e.kind ?? e.rec?.kind,
        status: e.status ?? e.rec?.status, startedAt: e.rec?.startedAt, expression: e.rec?.factor?.expression })))
      setActiveState('ready')
    } catch { setActiveState('error') }
    try { setHist(((await api.history()).rows ?? []).slice(0, 6)); setHistoryState('ready') }
    catch { setHistoryState('error') }
    try { setHasKey((await api.llmSettings()).has_key) } catch { setHasKey(null) }
  }
  useEffect(() => {
    const initialLoad = window.setTimeout(() => void load(), 0)
    api.overview().then(setOv).catch(() => setOv(null))
    const t = window.setInterval(() => void load(), 3000)
    return () => { window.clearInterval(t); window.clearTimeout(initialLoad) }
  }, [])
  const cancel = async (rid: string) => {
    setErr('')
    try { const r = await api.cancelRun(rid); if (r.error) setErr(r.error); window.setTimeout(() => void load(), 500) }
    catch (e) { setErr(String((e as Error).message ?? e)) }
  }

  return (
    <div className="home-workspace">
      <header className="home-heading">
        <div className="page-intro"><h1>研究工作台</h1><p>从一个可检验的想法开始，跟进任务与研究证据。</p></div>
        <div className="home-actions">
          <button type="button" onClick={() => goto('chat')} className="inline-flex items-center gap-2 rounded-md bg-action px-4 py-2.5 text-sm font-medium text-white hover:bg-action-hover"><MessageSquare size={16} />新建研究</button>
          <button type="button" onClick={() => goto('lab')} className="inline-flex items-center gap-2 rounded-md border border-line bg-panel px-4 py-2.5 text-sm text-ink hover:bg-panel2"><FlaskConical size={16} />输入公式</button>
        </div>
      </header>
      <dl className="home-live-summary" aria-label="工作台状态摘要">
        <div><dt>进行中任务</dt><dd>{activeState==='ready' ? act.length : activeState==='error' ? '暂不可用' : '读取中'}</dd><span>当前活动任务</span></div>
        <div><dt>最近研究记录</dt><dd>{historyState==='ready' ? hist.length : historyState==='error' ? '暂不可用' : '读取中'}</dd><span>最多展示最近6条</span></div>
        <div><dt>模型接口</dt><dd>{hasKey===null ? '待核验' : hasKey ? '已配置' : '未配置'}</dd><span>{hasKey===false ? '可使用本地离线研究' : '配置状态不代表连接测试通过'}</span></div>
      </dl>
      <section className="research-route" aria-label="研究工作路径">
        <button type="button" onClick={() => goto('chat')}><MessageSquare size={19} aria-hidden /><span><strong>提出研究假设</strong><small>从机制、文献或公式开始</small></span><ArrowUpRight size={16} aria-hidden /></button>
        <button type="button" onClick={() => goto('lab')}><FlaskConical size={19} aria-hidden /><span><strong>进入因子实验室</strong><small>核对候选与验证口径</small></span><ArrowUpRight size={16} aria-hidden /></button>
        <button type="button" onClick={() => goto('evidence')}><FileSearch size={19} aria-hidden /><span><strong>查看研究证据</strong><small>追踪来源与判定记录</small></span><ArrowUpRight size={16} aria-hidden /></button>
      </section>
      <div className="home-columns">
        <section className="home-section home-activity">
          <h2 className="flex items-center gap-2"><RotateCcw size={16} className="text-brand" />进行中任务{activeState === 'ready' && act.length > 0 && <span className="home-section-count">{act.length}</span>}</h2>
          {err && <p role="alert" className="load-error mb-3">{err}</p>}
          {activeState === 'loading' && <LoadingBlock label="正在读取任务" />}
          {activeState === 'error' && <div className="load-error" role="alert"><span>暂时无法读取任务，当前运行状态未知。</span><button type="button" onClick={() => void load()}>重新读取</button></div>}
          {activeState === 'ready' && act.length === 0 && <div className="home-empty"><p className="font-medium text-ink">当前没有进行中的任务</p><p className="mt-1">新建研究后，可以在这里查看进度并继续处理。</p></div>}
          {act.length > 0 && <ul>{act.map(a => <li key={a.rid} className="home-task">
            <code className="home-task-title">{a.expression ?? a.rid}</code>
            <div className="home-meta"><span className="text-brand">{STATUS_ZH[a.status ?? ''] ?? a.status ?? '未知'}</span><span>{KIND_ZH[a.kind ?? ''] ?? a.kind}</span><span>已运行 {elapsed(a.startedAt)}</span></div>
            <div className="mt-3 flex gap-2"><button type="button" onClick={() => openTask(a.rid)} className="chat-history-toggle">查看进度</button><button type="button" onClick={() => void cancel(a.rid)} className="chat-history-toggle text-warn"><XCircle size={13} />取消任务</button></div>
          </li>)}</ul>}
        </section>
        <section className="home-section home-results">
          <div className="mb-4 flex items-center justify-between"><h2 className="!mb-0"><BookOpenText size={17} aria-hidden />最近研究结果</h2><button type="button" onClick={() => goto('history')} className="text-xs text-brand hover:underline">全部记录</button></div>
          {historyState === 'loading' && <LoadingBlock label="正在读取研究结果" />}
          {historyState === 'error' && <div className="load-error" role="alert"><span>暂时无法读取历史结果。</span><button type="button" onClick={() => void load()}>重新读取</button></div>}
          {historyState === 'ready' && hist.length === 0 && <div className="home-empty"><p className="font-medium text-ink">还没有研究结果</p><p className="mt-1">完成一次预筛或确认后，记录会显示在这里。</p></div>}
          {hist.length > 0 && <ul>{hist.map(r => <li key={r.runId} className="home-task">
            <button type="button" onClick={() => openTask(r.runId)} className="home-task-title block w-full text-left hover:text-brand"><code>{r.factor?.expression || r.runId}</code></button>
            <div className="home-meta"><span>{KIND_ZH[r.kind] ?? r.kind}</span><span title={r.error_class ?? ''}>{r.execution_state ? EXECUTION_ZH[r.execution_state] ?? r.execution_state : STATUS_ZH[r.status] ?? r.status}</span><EvidenceGradeBadge grade={r.factor?.evidence_grade} compact /></div>
            {r.research_verdict && <p className="mt-2 text-xs text-muted">研究判定：{r.research_verdict_zh ?? VERDICT_ZH[r.research_verdict] ?? r.research_verdict}</p>}
            <p className="mt-2 text-xs text-muted">{r.finishedAt ?? r.startedAt ?? ''}</p>
          </li>)}</ul>}
        </section>
      </div>
      <details className="home-environment">
        <summary>数据、服务与验证口径</summary>
        <dl>
          <div><dt>执行模式</dt><dd className="text-ink">{ov?.executionMode ?? '尚未读取'}</dd></div>
          <div><dt>数据范围</dt><dd className="text-ink">{ov ? `${ov.dataRange.start} ~ ${ov.dataRange.end} · ${ov.dataRange.stocks} 只 · ${ov.dataRange.source}` : '尚未读取'}</dd></div>
          <div><dt>验证协议</dt><dd className="text-ink">{ov ? `${ov.protocol.name} ${ov.protocol.version}（${ov.protocol.fwd}）` : '尚未读取'}</dd></div>
          <div><dt>模型接口</dt><dd className={hasKey === null ? 'text-warn' : 'text-ink'}>{hasKey === null ? '暂时无法读取' : hasKey ? '已配置' : '未配置（离线模式）'}</dd></div>
        </dl>
        <p className="mb-3">理论证据与公式方向检查 → 预筛 → 严格确认 → 成本评估。每一步单独授权，预筛通过不等于正式有效。</p>
        <ul className="space-y-2">
          <li>离线模式可浏览证据、运行内置案例与本地验证；实时 AI 对话和论文分析需要配置模型接口。</li>
          <li>正式 holdout 本轮不开放，任何页面不得显示“已外样本验证”。</li>
          <li>智能搜索尚未通过正式对照评价，不能据此宣称优于随机搜索。</li>
          <li>成本评估按声明假设计费，属于研究级交易评估。</li>
        </ul>
      </details>
    </div>
  )
}
