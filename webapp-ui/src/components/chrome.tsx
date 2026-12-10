// 左侧导航 + 顶部栏 — 首页/AI 对话/因子实验室/回测进程/历史结果/RAG/研究证据
import { useEffect, useState } from 'react'
import {
  BookOpen, History, ListChecks, MessageSquare, Layers3,
  TrendingUp, Play, RefreshCw, ScanSearch, ShieldAlert, Sun, Moon,
} from 'lucide-react'
import { api } from '../lib/api'
import { useWorkspace, type PageId } from '../state'

const NAV: { id: PageId; label: string; icon: typeof ListChecks }[] = [
  { id: 'market', label: '行情工具', icon: TrendingUp },
  { id: 'chat', label: 'AI 对话', icon: MessageSquare },
  { id: 'multifactor', label: '多因子组合', icon: Layers3 },
  { id: 'runs', label: '回测进程', icon: Play },
  { id: 'paper', label: '模拟交易', icon: ListChecks },
  { id: 'history', label: '历史结果', icon: History },
  { id: 'rag', label: 'RAG 文章库', icon: BookOpen },
]

const NAV_GROUPS = [
  {label:'研究', ids:['chat','multifactor','rag']},
  {label:'运行', ids:['runs','paper']},
  {label:'数据与证据', ids:['market','history']},
]

export function Sidebar() {
  const { page, goto } = useWorkspace()
  const [navOpen, setNavOpen] = useState(false)
  return (
    <aside id="workspace-navigation" className="workspace-sidebar flex w-52 shrink-0 flex-col border-r border-line bg-panel/60">
      <div className="flex items-center gap-2.5 justify-start px-5 py-5">
        <div className="brand-gradient brand-mark flex h-8 w-8 items-center justify-center rounded-lg font-mono text-xs font-bold text-white">
          CA
        </div>
        <div className="leading-tight block">
          <div className="text-sm font-semibold tracking-wide text-ink">CertAlpha</div>
          <div className="mt-0.5 text-xs text-muted">因子研究与证据</div>
        </div>
      </div>
      <button className="workspace-nav-toggle" type="button" aria-expanded={navOpen} aria-controls="workspace-nav-items" onClick={()=>setNavOpen(!navOpen)}><span>导航 · {NAV.find(item=>item.id===page)?.label || '工作台'}</span><span>{navOpen ? '收起' : '展开'}</span></button>
      <nav id="workspace-nav-items" data-expanded={navOpen} className="flex-1 space-y-1 px-3" aria-label="主导航">
        {NAV_GROUPS.map(group => <div className="workspace-nav-group" role="group" aria-label={group.label} key={group.label}><p className="workspace-nav-label">{group.label}</p>{group.ids.flatMap(id => NAV.filter(item => item.id === id)).map(({ id, label, icon: Icon }) => {
          const active = page === id
          return (
            <button
              key={id}
              type="button"
              onClick={() => { goto(id); setNavOpen(false) }}
              aria-current={active ? 'page' : undefined}
              title={label}
              aria-label={label}
              className={`relative flex w-full items-center  gap-2.5 rounded-md  py-2 text-sm transition-colors justify-start px-3 ${
                active ? 'bg-brand/12 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'
              }`}
            >
              {active && (
                <span className="absolute left-0 top-1/2 h-4 w-0.5 -translate-y-1/2 rounded-full bg-brand" aria-hidden />
              )}
              <Icon size={16} aria-hidden />
              <span className="inline">{label}</span>
            </button>
          )
        })}</div>)}
      </nav>
      <div className="sidebar-note block"><ShieldAlert size={15} aria-hidden /><span>让研究过程可追溯</span></div>
    </aside>
  )
}

type Counts = { p: number; c: number; r: number; sp: number; sc: number } | null

/**
 * §10 顶栏真实状态:
 * - 移除固定「已核验」绿标 —— 无通过任务时显示「尚未核验 · 逐任务判定」;
 * - 台账有通过任务时按研究判定计数(预筛通过≠正式有效, 分开显示);
 * - 活动任务数来自服务器权威活动表(§6.2), 点击进首页管理(可取消)。
 */
function StatusChips() {
  const { goto } = useWorkspace()
  const [counts, setCounts] = useState<Counts>(null)
  const [histOk, setHistOk] = useState(false)
  const [nActive, setNActive] = useState(0)

  useEffect(() => {
    let alive = true
    const load = async () => {
      try {
        const h = await api.history()
        if (!alive) return
        const rows = h.rows ?? []
        const eff = (r: { research_verdict_effective?: string; research_verdict?: string }) =>
          r.research_verdict_effective || r.research_verdict || ''
        setCounts({
          p: rows.filter((r) => eff(r) === 'prescreen_passed').length,
          c: rows.filter((r) => eff(r) === 'confirm_passed').length,
          r: rows.filter((r) => eff(r) === 'needs_revision').length,
          sp: rows.filter((r) => r.research_verdict === 'prescreen_passed').length,
          sc: rows.filter((r) => r.research_verdict === 'confirm_passed').length,
        })
        setHistOk(true)
      } catch {
        if (alive) setHistOk(false) // 服务未响应: 状态未知, 不冒充已核验
      }
      try {
        const a = await api.activeTasks()
        if (alive) {
          setNActive(Object.keys(a.active ?? {}).length + Object.keys(a.inMemory ?? {}).length)
        }
      } catch { /* 服务器未起: 活动数按 0 显示 */ }
    }
    void load()
    const t = window.setInterval(() => void load(), 4000)
    return () => { alive = false; window.clearInterval(t) }
  }, [])

  const hasPass = counts !== null && counts.p + counts.c > 0
  return (
    <div className="workspace-status flex min-w-0 items-center gap-2 text-xs">
      <span
        role="status"
        title={hasPass
          ? `台账有效判定(未落库时读取即派生): 预筛通过 ${counts!.p} · 确认通过 ${counts!.c} · 需修订 ${counts!.r}；其中存储判定：预筛 ${counts!.sp} · 确认 ${counts!.sc}(预筛通过不等于正式有效)`
          : '核验状态按任务逐项判定, 页面不再显示固定「已核验」'}
        className={`status-summary inline-flex min-w-0 items-center gap-1.5 rounded border px-2 py-1 ${
          !histOk
            ? 'border-warn/50 text-warn'
            : hasPass
              ? 'border-brand/50 text-brand'
              : 'border-line text-muted'
        }`}
      >
        <ScanSearch size={13} />
        {!histOk
          ? '状态未知（服务未响应）'
          : hasPass
            ? `已通过任务 ${counts!.p + counts!.c}（预筛 ${counts!.p} / 确认 ${counts!.c}）`
            : '尚未核验 · 逐任务判定'}
      </span>
      {nActive > 0 && (
        <button
          type="button"
          onClick={() => goto('runs')}
          title="有任务在排队或运行中 — 点击回测进程查看"
          className="inline-flex items-center gap-1.5 rounded border border-brand/50 bg-brand/10 px-2 py-0.5 text-brand transition-colors hover:bg-brand/20"
        >
          <RefreshCw size={13} className="animate-spin [animation-duration:3s]" />
          任务进行中 {nActive} — 点击管理
        </button>
      )}
      <button
        type="button"
        onClick={() => window.location.reload()}
        className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
      >
        <RefreshCw size={13} /> 刷新
      </button>
    </div>
  )
}

export function TopBar() {
  const { page } = useWorkspace()
  const title = NAV.find(item => item.id === page)?.label ?? '任务详情'
  useEffect(() => { document.title = `${title} · CertAlpha 研究工作台` }, [title])
  const [appearance, setAppearance] = useState<'light' | 'dark'>(() => document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
  useEffect(() => {
    document.documentElement.dataset.theme = appearance
    try { localStorage.setItem('certalpha_appearance_v1', appearance) } catch { /* 本地存储不可用时仍允许切换当前外观 */ }
  }, [appearance])
  return (
    <header className="workspace-topbar flex min-h-14 shrink-0 items-center justify-between gap-3 border-b border-line bg-panel/40 px-6">
      <div className="text-sm">
        <span className="font-medium">{title}</span><span className="ml-3 text-xs text-muted inline">CertAlpha 研究工作台</span>
      </div>
      <div className="topbar-actions"><StatusChips /><button type="button" className="appearance-toggle" aria-label={appearance === 'light' ? '切换深色外观' : '切换浅色外观'} aria-pressed={appearance === 'dark'} onClick={() => setAppearance(value => value === 'light' ? 'dark' : 'light')}>{appearance === 'light' ? <Moon size={15} /> : <Sun size={15} />}<span>{appearance === 'light' ? '深色' : '浅色'}</span></button></div>
    </header>
  )
}
