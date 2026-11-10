// App 布局: 左侧固定导航 + 顶部栏 + 页面切换
// 首页(任务入口/继续未完成/最近结果/模式状态) + 对话/实验室/进程/历史/RAG + 任务详情 + 研究证据
import { Sidebar, TopBar } from './components/chrome'
import { ChatPage } from './pages/ChatPage'
import { EvidencePage } from './pages/Evidence'
import { HistoryPage } from './pages/History'
import { HomePage } from './pages/Home'
import { LabPage } from './pages/Lab'
import { RagPage } from './pages/Rag'
import { RunsPage } from './pages/Runs'
import { TaskDetailPage } from './pages/TaskDetail'
import { WorkspaceProvider, useWorkspace } from './state'
import { PaperTradingPage } from './pages/PaperTrading'
import { OnlineShadowPage } from './pages/OnlineShadow'
import { UniverseImportPage } from './pages/UniverseImport'

function Body() {
  const { page, taskRunId } = useWorkspace()
  switch (page) {
    case 'universe': return <UniverseImportPage />
    case 'shadow': return <OnlineShadowPage />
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

export default function App() {
  return (
    <WorkspaceProvider>
      <div className="workspace-shell flex h-full"><a href="#workspace-main" className="skip-link">跳到主要内容</a>
        <Sidebar />
        <div className="flex min-w-0 flex-1 flex-col">
          <TopBar />
          <main id="workspace-main" className="workspace-main min-w-0 flex-1 overflow-y-auto px-6 py-5">
            <Body />
          </main>
          <footer className="workspace-footer border-t border-line py-2 text-center text-xs text-muted px-6">
            历史回测不代表未来收益，CertAlpha 不构成投资建议，也不会自动下单。
          </footer>
        </div>
      </div>
    </WorkspaceProvider>
  )
}
