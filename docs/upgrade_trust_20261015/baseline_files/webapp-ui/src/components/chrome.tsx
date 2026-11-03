// 左侧导航 + 顶部栏 — 四页: AI 对话(主) / 因子实验室 / 回测进程 / 历史结果
import { BookOpen, FlaskConical, History, ListChecks, MessageSquare, Play, RefreshCw, ScanSearch } from 'lucide-react'
import { useWorkspace, type PageId } from '../state'

const NAV: { id: PageId; label: string; icon: typeof ListChecks }[] = [
  { id: 'chat', label: 'AI 对话', icon: MessageSquare },
  { id: 'lab', label: '因子实验室', icon: FlaskConical },
  { id: 'runs', label: '回测进程', icon: Play },
  { id: 'history', label: '历史结果', icon: History },
  { id: 'rag', label: 'RAG 文章库', icon: BookOpen },
]

export function Sidebar() {
  const { page, goto } = useWorkspace()
  return (
    <aside className="flex w-14 shrink-0 flex-col border-r border-line bg-panel/60 lg:w-56">
      <div className="flex items-center justify-center gap-2.5 px-2 py-4 lg:justify-start lg:px-5 lg:py-5">
        <div className="brand-gradient flex h-8 w-8 items-center justify-center rounded-lg font-mono text-xs font-bold text-white shadow-[0_2px_10px_-2px_rgba(125,114,235,0.6)]">
          CA
        </div>
        <div className="hidden leading-tight lg:block">
          <div className="text-sm font-semibold tracking-wide text-ink">CertAlpha</div>
          <div className="text-[10px] text-muted">研究控制台</div>
        </div>
      </div>
      <nav className="flex-1 space-y-1 px-1.5 lg:px-3" aria-label="主导航">
        {NAV.map(({ id, label, icon: Icon }) => {
          const active = page === id
          return (
            <button
              key={id}
              type="button"
              onClick={() => goto(id)}
              aria-current={active ? 'page' : undefined}
              title={label}
              className={`relative flex w-full items-center justify-center gap-2.5 rounded-md px-2 py-2 text-sm transition-colors lg:justify-start lg:px-3 ${
                active ? 'bg-brand/12 text-brand' : 'text-muted hover:bg-panel2 hover:text-ink'
              }`}
            >
              {active && (
                <span className="absolute left-0 top-1/2 h-4 w-0.5 -translate-y-1/2 rounded-full bg-brand" aria-hidden />
              )}
              <Icon size={16} />
              <span className="hidden lg:inline">{label}</span>
            </button>
          )
        })}
      </nav>
    </aside>
  )
}

export function TopBar() {
  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-line bg-panel/40 px-3 lg:px-6">
      <div className="text-sm">
        <span className="font-medium">CertAlpha 研究工作台</span>
      </div>
      <div className="flex items-center gap-2.5 text-xs">
        <span className="inline-flex items-center gap-1.5 rounded border border-ok/40 px-2 py-0.5 text-ok" role="status">
          <ScanSearch size={13} /> 已核验
        </span>
        <button
          type="button"
          onClick={() => window.location.reload()}
          className="inline-flex items-center gap-1.5 rounded border border-line bg-panel2 px-2.5 py-1 text-muted transition-colors hover:border-brand-dim hover:text-brand"
        >
          <RefreshCw size={13} /> 刷新
        </button>
      </div>
    </header>
  )
}
