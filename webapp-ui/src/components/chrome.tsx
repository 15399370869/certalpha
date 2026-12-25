// 左侧导航 + 顶部栏 — 首页/AI 对话/因子实验室/回测进程/历史结果/RAG/研究证据
import { useEffect, useRef, useState } from 'react'
import {
  BookOpen, History, ListChecks, MessageSquare, Layers3,
  TrendingUp, Play, RefreshCw, ScanSearch, ChartSpline, ChevronRight, Menu, X, Sun, Moon, PanelLeftClose, PanelLeftOpen,
} from 'lucide-react'
import { api } from '../lib/api'
import { useWorkspace, type PageId } from '../state'

const NAV: { id: PageId; label: string; icon: typeof ListChecks }[] = [
  { id: 'market', label: '行情工具', icon: TrendingUp },
  { id: 'chat', label: 'AI 对话', icon: MessageSquare },
  { id: 'autoresearch', label: '自主研究', icon: ScanSearch },
  { id: 'multifactor', label: '多因子组合', icon: Layers3 },
  { id: 'runs', label: '回测进程', icon: Play },
  { id: 'paper', label: '模拟交易', icon: ListChecks },
  { id: 'history', label: '历史结果', icon: History },
  { id: 'rag', label: 'RAG 文章库', icon: BookOpen },
]

const NAV_GROUPS = [
  {label:'研究', ids:['chat','autoresearch','multifactor','rag']},
  {label:'运行', ids:['runs','paper']},
  {label:'数据与证据', ids:['market','history']},
]

export function Sidebar() {
  const { page, goto } = useWorkspace()
  const [navOpen, setNavOpen] = useState(false)
  const toggle = useRef<HTMLButtonElement>(null)
  const [collapsed, setCollapsed] = useState(() => {
    try { return localStorage.getItem('certalpha_nav_rail') === '1' } catch { return false }
  })
  useEffect(() => {
    if (!navOpen) return
    function dismiss(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setNavOpen(false)
        toggle.current?.focus()
      }
    }
    function outside(event: Event) {
      if (!(event.target as Element).closest('#workspace-navigation')) setNavOpen(false)
    }
    document.addEventListener('keydown', dismiss)
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    return () => {
      document.removeEventListener('keydown', dismiss)
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
    }
  }, [navOpen])
  const railLabel = collapsed ? '展开侧栏' : '收起侧栏'
  return (
    <aside id="workspace-navigation" data-rail={collapsed} className="workspace-sidebar flex w-52 shrink-0 flex-col border-r border-line bg-panel/60">
      <div className="workspace-brand">
        <span className="brand-mark"><ChartSpline size={20} aria-hidden /></span>
        <span className="brand-name">CertAlpha</span>
        <button ref={toggle} className="workspace-nav-toggle" type="button" aria-expanded={navOpen}
          aria-controls="workspace-nav-items" onClick={() => setNavOpen(!navOpen)}>
          {navOpen ? <X size={17} aria-hidden /> : <Menu size={17} aria-hidden />}
          {navOpen ? '收起导航' : '导航'}
        </button>
      </div>
      <nav id="workspace-nav-items" data-expanded={navOpen} className="flex-1 space-y-1 px-3" aria-label="主导航">
        {NAV_GROUPS.map(group => <div className="workspace-nav-group" role="group" aria-label={group.label} key={group.label}><p className="workspace-nav-label">{group.label}</p>{group.ids.flatMap(id => NAV.filter(item => item.id === id)).map(({ id, label, icon: Icon }) => {
          const active = page === id || (page === 'task' && id === 'history')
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
              <Icon size={16} aria-hidden />
              <span className="inline">{label}</span>
            </button>
          )
        })}</div>)}
      </nav>
      <button className="rail-toggle" type="button" title={railLabel} aria-label={railLabel}
        aria-controls="workspace-nav-items" aria-expanded={!collapsed}
        onClick={() => {
          try { localStorage.setItem('certalpha_nav_rail', collapsed ? '0' : '1') } catch { /* session only */ }
          setCollapsed(!collapsed)
        }}>
        {collapsed ? <PanelLeftOpen size={17}/> : <PanelLeftClose size={17}/>}
        <span>{railLabel}</span>
      </button>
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
  const [histOk, setHistOk] = useState<boolean | null>(null)
  const [nActive, setNActive] = useState<number | null>(null)

  useEffect(() => {
    let alive = true
    const history = async () => {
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
        if (alive) { setHistOk(false); setCounts(null) }
      }
    }
    const tasks = async () => {
      try {
        const a = await api.activeTasks()
        if (alive) {
          setNActive(new Set([...Object.keys(a.active ?? {}), ...Object.keys(a.inMemory ?? {})]).size)
        }
      } catch { if (alive) setNActive(null) }
    }
    const poll = (load: () => Promise<void>, interval: number) => {
      let timer: number | undefined
      const tick = async () => {
        await load()
        if (alive) timer = window.setTimeout(tick, interval)
      }
      void tick()
      return () => window.clearTimeout(timer)
    }
    const stopHistory = poll(history, 15000)
    const stopTasks = poll(tasks, 4000)
    return () => { alive = false; stopHistory(); stopTasks() }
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
        {histOk === null ? '正在读取台账…' : !histOk
          ? '状态未知（服务未响应）'
          : hasPass
            ? `预筛通过 ${counts!.p} · 确认通过 ${counts!.c}`
            : '尚未核验 · 逐任务判定'}
      </span>
      {nActive === null && histOk === true && <span className="text-warn">任务状态未知</span>}
      {nActive !== null && nActive > 0 && (
        <button
          type="button"
          onClick={() => goto('runs')}
          title="有任务在排队或运行中 — 点击回测进程查看"
          className="inline-flex items-center gap-1.5 rounded border border-brand/50 bg-brand/10 px-2 py-0.5 text-brand transition-colors hover:bg-brand/20"
        >
          <RefreshCw size={13} className="animate-spin [animation-duration:3s]" />
          任务进行中 {nActive}
        </button>
      )}
      <button
        type="button"
        onClick={() => window.location.reload()}
        aria-label="刷新工作台" title="刷新工作台"
        className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
      >
        <RefreshCw size={14} /> <span>刷新</span>
      </button>
    </div>
  )
}

export function TopBar() {
  const { page } = useWorkspace()
  const title = NAV.find(item => item.id === page)?.label ?? '任务详情'
  const group = NAV_GROUPS.find(item => item.ids.includes(page === 'task' ? 'history' : page))?.label ?? '运行'
  useEffect(() => { document.title = `${title} · CertAlpha 研究工作台` }, [title])
  const [appearance, setAppearance] = useState<'light' | 'dark'>(() => document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
  useEffect(() => {
    document.documentElement.dataset.theme = appearance
    try { localStorage.setItem('certalpha_appearance_v1', appearance) } catch { /* 本地存储不可用时仍允许切换当前外观 */ }
  }, [appearance])
  return (
    <header className="workspace-topbar flex min-h-14 shrink-0 items-center justify-between gap-3 border-b border-line bg-panel/40 px-6">
      <div className="workspace-path text-sm">
        <span>{group}</span><ChevronRight size={14} aria-hidden /><strong>{title}</strong>
      </div>
      <div className="topbar-actions"><StatusChips /><button type="button" className="appearance-toggle" aria-label={appearance === 'light' ? '切换深色外观' : '切换浅色外观'} aria-pressed={appearance === 'dark'} onClick={() => setAppearance(value => value === 'light' ? 'dark' : 'light')}>{appearance === 'light' ? <Moon size={15} /> : <Sun size={15} />}<span>{appearance === 'light' ? '深色' : '浅色'}</span></button></div>
    </header>
  )
}
