import { subscribeWorkspace, streamConnected } from './lib/workspaceEvents'
// 全局工作区状态: 四页导航 + 运行记录轮询 + 跨页因子传递(首页→实验室)
import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api, type FactorEvidenceGrade, type FactorTurnOptions, type Overview, type RunRecord, type RunStatus } from './lib/api'

import { readRoute, writeRoute, type PageId, type WorkspaceRoute } from './lib/navigation'
export type { PageId } from './lib/navigation'

/** 首页(对话)送入因子实验室的待验证因子 */
export interface PendingFactor {
  name: string
  expression: string
  family: string
  mechanism: string
  hypothesis?: string
  principle?: Record<string, unknown>
  evidence_grade?: FactorEvidenceGrade
  source: 'chat_manual' | 'chat_ai' | 'builtin'
}

/** AI 对话生成的完整回测代码 → 送入「回测进程」编辑器 */
export interface PendingCode {
  name: string
  code: string
  source: 'chat' | 'export'
}

const TERMINAL: RunStatus[] = ['success', 'rejected', 'needs_revision', 'duplicate', 'failed', 'cancelled', 'interrupted', 'timeout', 'blacklisted', 'not_evaluated']

interface WorkspaceState {
  page: PageId
  goto: (p: PageId) => void
  overview: Overview | null
  runs: RunRecord[]
  activeRun: RunRecord | null
  activeRunId: string | null
  studyId: string | null
  selectStudy: (id: string | null) => void
  selectRun: (runId: string | null) => void
  launch: (kind: 'prescreen' | 'confirm', factor: RunRecord['factor']) => Promise<string>
  refreshRuns: () => void
  pendingFactor: PendingFactor | null
  setPendingFactor: (f: PendingFactor | null) => void
  pendingCode: PendingCode | null
  setPendingCode: (c: PendingCode | null) => void
  pendingChatPrompt: string | FactorTurnOptions | null
  setPendingChatPrompt: (s: string | FactorTurnOptions | null) => void
  /** 任务详情页(§10): 七段式解释一个 runId 的完整身份与判定 */
  taskRunId: string | null
  openTask: (runId: string | null) => void
}

const Ctx = createContext<WorkspaceState | null>(null)

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [route, setRoute] = useState<WorkspaceRoute>(() => readRoute(window.location.href))
  const { page } = route
  const taskRunId = page === 'task' ? route.runId : null
  const activeRunId = page === 'runs' || page === 'history' ? route.runId : null
  const navigate = useCallback((next: WorkspaceRoute) => {
    if(!window.dispatchEvent(new Event('certalpha:navigate',{cancelable:true})))return
    setRoute(writeRoute(window, next))
  }, [])
  const routeRef=useRef(route)
  useLayoutEffect(() => { routeRef.current=route }, [route])
  useEffect(() => {
    const restore = () => {
      if(!window.dispatchEvent(new Event('certalpha:navigate',{cancelable:true}))){
        writeRoute(window,routeRef.current)
        return
      }
      setRoute(writeRoute(window, readRoute(window.location.href), true))
    }
    restore()
    window.addEventListener('popstate', restore)
    return () => window.removeEventListener('popstate', restore)
  }, [])
  const [overview, setOverview] = useState<Overview | null>(null)
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [pendingFactor, setPendingFactor] = useState<PendingFactor | null>(null)
  const [pendingCode, setPendingCode] = useState<PendingCode | null>(null)
  const [pendingChatPrompt, setPendingChatPrompt] = useState<string | FactorTurnOptions | null>(null)
  const pollRef = useRef<number | null>(null)

  useEffect(() => {
    api.overview().then(setOverview).catch(() => setOverview(null))
  }, [])

  const refreshRuns = useCallback(() => {
    setRuns((prev) => [...prev])
  }, [])

  const launch = useCallback(
    async (kind: 'prescreen' | 'confirm', factor: RunRecord['factor']) => {
      const rec = await api.startRun(kind, factor)
      setRuns((prev) => [rec, ...prev.filter((r) => r.runId !== rec.runId)])
      navigate({ page: 'runs', runId: rec.runId })
      return rec.runId
    },
    [navigate],
  )

  // 验收⑤(§6.2): 刷新/重开页面后从服务器权威活动表找回运行中任务,
  // 不依赖浏览器内存; 磁盘活动表 ∪ 内存 inMemory 并集去重。
  useEffect(() => {
    let alive = true
    api.activeTasks().then((d) => {
      if (!alive) return
      const ids = new Set<string>([
        ...Object.keys(d.active ?? {}),
        ...Object.keys(d.inMemory ?? {}),
      ])
      if (ids.size === 0) return
      ids.forEach(async (rid) => {
        try {
          const fresh = await api.run(rid)
          if (!alive) return
          if (fresh.status === 'queued' || fresh.status === 'running') {
            setRuns((cur) => [fresh, ...cur.filter((r) => r.runId !== rid)])
          }
        } catch { /* 已结束任务不在内存, 忽略 */ }
      })
    }).catch(() => { /* 服务器未起: 首屏允许无活动任务 */ })
    return () => { alive = false }
  }, [])

  const runsRef=useRef(runs)
  useLayoutEffect(() => { runsRef.current=runs }, [runs])
  useEffect(()=>{
    let alive=true
    const inFlight=new Set<string>()
    const revisions=new Map<string,string>()
    const refresh=async(id:string)=>{
      if(inFlight.has(id))return
      inFlight.add(id)
      try{
        const fresh=await api.run(id)
        if(alive)setRuns(current=>[fresh,...current.filter(row=>row.runId!==id)])
      }catch{revisions.delete(id)}
      finally{inFlight.delete(id)}
    }
    const unsubscribe=subscribeWorkspace(pulse=>{
      for(const task of pulse.tasks){
        if(revisions.get(task.id)!==task.revision){
          revisions.set(task.id,task.revision)
          if(runsRef.current.some(row=>row.runId===task.id)||['queued','running'].includes(task.status))void refresh(task.id)
        }
      }
    })
    let count=0
    const tick=async()=>{
      count++
      if(!streamConnected()||count%20===0)
        await Promise.all(runsRef.current.filter(row=>!TERMINAL.includes(row.status)).map(row=>refresh(row.runId)))
      if(alive)pollRef.current=window.setTimeout(tick,1500)
    }
    void tick()
    return()=>{alive=false;unsubscribe();if(pollRef.current)clearTimeout(pollRef.current)}
  },[])

  const activeRun = useMemo(
    () => runs.find((r) => r.runId === activeRunId) ?? null,
    [runs, activeRunId],
  )

  const goto = useCallback((p: PageId) => {
    navigate({ page: p, runId: p === route.page ? route.runId : null })
  }, [navigate, route])
  const openTask = useCallback((runId: string | null) => {
    navigate({ page: runId ? 'task' : 'history', runId })
  }, [navigate])
  const selectRun = useCallback((runId: string | null) => {
    navigate({ page: 'history', runId })
  }, [navigate])
  const selectStudy = useCallback((runId: string | null) => {
    navigate({ page: 'autoresearch', runId })
  }, [navigate])

  // A copied URL may refer to a completed run absent from the active-task list.
  useEffect(() => {
    // Chat backtests are persisted directly as reports, outside the live runner.
    if (!activeRunId || (page === 'history' && activeRunId.startsWith('chat_'))) return
    let alive = true
    api.run(activeRunId).then((fresh) => {
      if (alive) setRuns((cur) => [fresh, ...cur.filter((r) => r.runId !== fresh.runId)])
    }).catch(() => { /* Keep the address; a missing record never selects another task. */ })
    return () => { alive = false }
  }, [activeRunId, page])

  return (
    <Ctx.Provider value={{ page, goto, overview, runs, activeRun, activeRunId, selectRun,
      studyId: page === 'autoresearch' ? route.runId : null, selectStudy,
      launch, refreshRuns, pendingFactor, setPendingFactor, pendingCode, setPendingCode, pendingChatPrompt, setPendingChatPrompt, taskRunId, openTask }}>
      {children}
    </Ctx.Provider>
  )
}

// oxlint-disable-next-line react/only-export-components -- hook 与 Provider 同文件是 React 惯例, Fast Refresh 降级为整页刷新不影响正确性, 拆文件会使全站 import 链失去内聚
export function useWorkspace(): WorkspaceState {
  const v = useContext(Ctx)
  if (!v) throw new Error('useWorkspace 必须在 WorkspaceProvider 内使用')
  return v
}
