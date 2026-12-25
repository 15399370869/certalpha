const MarketToolsPage = lazy(() => import('./pages/MarketTools').then(module => ({default:module.MarketToolsPage})))
import { Component, lazy, Suspense } from 'react'
import type { ReactNode } from 'react'
// App 布局: 左侧固定导航 + 顶部栏 + 页面切换
// 首页(任务入口/继续未完成/最近结果/模式状态) + 对话/实验室/进程/历史/RAG + 任务详情 + 研究证据
const MultifactorLabPage = lazy(() => import('./pages/MultifactorLab').then(module => ({default:module.MultifactorLabPage})))
const AutoResearch = lazy(() => import('./pages/AutoResearch'))
const UsagePage = lazy(() => import('./pages/Usage').then(module => ({default:module.UsagePage})))
import { Sidebar, TopBar } from './components/chrome'
const ChatPage = lazy(() => import('./pages/ChatPage').then(module => ({default:module.ChatPage})))
const EvidencePage = lazy(() => import('./pages/Evidence').then(module => ({default:module.EvidencePage})))
const HistoryPage = lazy(() => import('./pages/History').then(module => ({default:module.HistoryPage})))
const HomePage = lazy(() => import('./pages/Home').then(module => ({default:module.HomePage})))
const LabPage = lazy(() => import('./pages/Lab').then(module => ({default:module.LabPage})))
const RagPage = lazy(() => import('./pages/Rag').then(module => ({default:module.RagPage})))
const RunsPage = lazy(() => import('./pages/Runs').then(module => ({default:module.RunsPage})))
const TaskDetailPage = lazy(() => import('./pages/TaskDetail').then(module => ({default:module.TaskDetailPage})))
import { WorkspaceProvider, useWorkspace } from './state'
const PaperTradingPage = lazy(() => import('./pages/PaperTrading').then(module => ({default:module.PaperTradingPage})))

function Body() {
  const { page, taskRunId } = useWorkspace()
  switch (page) {
    case 'multifactor': return <MultifactorLabPage />
    case 'autoresearch': return <AutoResearch />
    case 'market': return <MarketToolsPage />
    case 'usage': return <UsagePage />
    case 'paper': return <PaperTradingPage />
    case 'home': return <HomePage />
    case 'chat': return <ChatPage />
    case 'lab': return <LabPage />
    case 'runs': return <RunsPage />
    case 'history': return <HistoryPage />
    case 'rag': return <RagPage />
    case 'task': return <TaskDetailPage key={taskRunId} />
    case 'evidence': return <EvidencePage />
  }
}

class PageBoundary extends Component<{children:ReactNode},{error:boolean}> {
  state={error:false}
  static getDerivedStateFromError(){return {error:true}}
  render(){
    if(this.state.error)return <section role="alert" className="rounded border border-warn p-4">
      <h1 className="font-semibold">此页面暂时无法显示</h1>
      <p className="mt-2 text-sm text-muted">可以切换其他页面，或重新加载当前页面。</p>
      <button type="button" className="mt-3 text-brand underline" onClick={()=>window.location.reload()}>重新加载页面</button>
    </section>
    return this.props.children
  }
}
function PageContent(){
  const {page,taskRunId}=useWorkspace()
  return <PageBoundary key={page+taskRunId}><div className="research-page" data-research-page={page}><Suspense fallback={<p role="status">正在加载页面…</p>}><Body /></Suspense></div></PageBoundary>
}
export default function App() {
  return (
    <WorkspaceProvider>
      <div className="workspace-shell flex h-full"><a href="#workspace-main" className="skip-link">跳到主要内容</a>
        <Sidebar />
        <div className="workspace-body flex min-h-0 min-w-0 flex-1 flex-col">
          <TopBar />
          <main id="workspace-main" tabIndex={-1} className="workspace-main min-w-0 flex-1 overflow-y-auto px-6 py-5">
            <PageContent />
          </main>
          <footer className="workspace-footer border-t border-line py-2 text-center text-xs text-muted px-6">
            历史回测不代表未来收益，CertAlpha 不构成投资建议，也不会自动下单。
          </footer>
        </div>
      </div>
    </WorkspaceProvider>
  )
}
