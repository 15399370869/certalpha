// API 客户端与类型 — 对应后端 scripts/workspace_server.py 的 /api/workspace/*

export type RunStatus =
  | 'queued'
  | 'running'
  | 'success'
  | 'rejected'
  | 'needs_revision'
  | 'duplicate'
  | 'failed'

export interface PrincipleExplain {
  math?: string
  econ?: string
  finance?: string
  source?: string
}

// ---- RAG 文章库 ----
export interface RagArticle {
  doc: string
  title: string
  kind: 'crawled' | 'deep_read' | 'kb_note'
  source: string
  date: string
  authors: string
  url: string
  pdf: string
  tags: string[]
  chars: number
  hasSummary: boolean
  preview: string
  group: string
}

export interface RagGroups {
  groups: string[]
  assign: Record<string, string>
}

export interface RagArticleDetail {
  meta: RagArticle
  text: string
  summary: string
  outline: string[]
  generatedAt: string
}

export interface RagCrawlState {
  running?: boolean
  source?: string
  query?: string
  path?: string
  started?: string
  finished?: string
  result?: { written: string[]; count: number }
  error?: string | null
}

export interface FactorCandidate {
  id: string
  name: string
  family: string
  expression: string
  economic_rationale: string
  mechanism: string
  citationStatus: string
  state: string
  kbDocs: string[]
  math?: string
  econ?: string
  finance?: string
}

export interface Overview {
  codeVersion: string
  modules: number
  dataRange: { stocks: number; start: string; end: string; source: string }
  tests: { passed: number | null; total: number | null }
  timing: { fwd: string; universe: string; note: string }
  executionMode: string
  protocol: { name: string; version: string; fwd: string; cost: string; universe: string }
}

export interface ChartPoint { d: string; v: number }

export interface ChartSeries {
  nav?: ChartPoint[]
  bench?: ChartPoint[]
  drawdown?: ChartPoint[]
  ic20?: ChartPoint[]
  turnover?: ChartPoint[]
}

export interface ChartSummary {
  n_periods?: number
  ann_ret?: number
  sharpe?: number
  max_dd?: number
  win_rate?: number
  note?: string
  error?: string
}

export interface LiveProgress {
  stage?: string
  pct?: number
  ts?: string
  partial?: ChartSeries
}

export interface RunMetrics {
  rankic?: number | null
  icir?: number | null
  coverage?: number | null
  dsr?: number | null
  dsr_sr_annualized?: number | null
  dsr_note?: string | null
  pbo?: number | null
  wf_icir?: number | null
  holdout_mean_ic?: number | null
  holdout_passed?: boolean | null
  holdout_reason?: string | null
  ann_ret?: number | null
  sharpe?: number | null
  max_dd?: number | null
  turnover?: number | null
  lookahead?: boolean | null
  pool_admitted?: boolean | null
  monotonicity?: number | null
  strict_monotonic?: boolean | null
  group_means?: number[] | null
  top_bottom_spread?: number | null
  annual_turnover?: number | null
  // 读数升级 #4/#5/#7/#8: 新治理/信号质量读数
  monotonicity_pvalue?: number | null
  signal_halflife_days?: number | null
  autocorr_lags?: Record<string, number> | null
  trial_budget_ratio?: number | null
  frozen_out_of_set_share?: number | null
}

export interface RunResult {
  reason?: string
  metrics?: RunMetrics
  series?: ChartSeries
  chart?: ChartSummary
  chart_error?: string
  fingerprints?: { code?: string; data?: string; protocol?: string; protocol_name?: string; protocol_version?: string }
  n_trials?: number | null
  elapsed_s?: number | null
  data?: { stocks?: number; days?: number; start?: string; end?: string; source?: string; universe?: string; pool_profile?: { big_board_share?: number; style?: string } }
  universe_warning?: string
  fwd_timing?: string
}

export interface RunRecord {
  runId: string
  kind: 'prescreen' | 'confirm' | 'ai_generate'
  status: RunStatus
  factor: {
    id: string; name: string; expression: string; family: string
    hypothesis: string; mechanism: string
    economic_rationale?: string; kb_docs?: string[]
    principle?: Record<string, unknown>
    explain?: PrincipleExplain
    model?: string; prompt_hash?: string
    start_date?: string; end_date?: string
    data_source?: string; universe?: string
    experiment_operation?: string
    experiment_hypothesis?: string
    experiment_changes?: string[]
    experiment_expected?: string
  }
  dateRange?: { start: string; end: string }
  startedAt: string | null
  finishedAt: string | null
  stdout: string
  stderr: string
  exitCode: number | null
  executionMode: string
  demo: boolean
  result: RunResult | null
  live?: LiveProgress | null
}

export interface ReportSnapshot {
  runId: string
  kind: string
  status: RunStatus
  factor: RunRecord['factor']
  metrics: RunMetrics
  series?: ChartSeries
  chart?: ChartSummary
  reason: string
  fingerprints: RunResult['fingerprints']
  n_trials: number | null
  elapsed_s: number | null
  data: RunResult['data']
  fwd_timing?: string
  executionMode: string
  stdout: string
  stderr: string
  exitCode: number | null
  startedAt: string | null
  finishedAt: string | null
}

export interface HistoryRow {
  runId: string
  kind: string
  status: RunStatus
  startedAt: string | null
  finishedAt: string | null
  executionMode: string
  demo: boolean
  factor: { id: string; name: string; expression: string }
  reason: string
  metrics?: {
    rankic?: number | null; icir?: number | null; coverage?: number | null
    dsr?: number | null; pbo?: number | null; turnover?: number | null
    sharpe?: number | null; max_dd?: number | null
    monotonicity?: number | null; strict_monotonic?: boolean | null
    annual_turnover?: number | null
    // 读数升级 #4/#5/#7/#8: 历史行新读数(随 _append_history 落盘)
    monotonicity_pvalue?: number | null; signal_halflife_days?: number | null
    trial_budget_ratio?: number | null; frozen_out_of_set_share?: number | null
  }
  protocol_name?: string
  // O3: 池名实校验警告 + 实际数据池画像
  universe_warning?: string
  data_universe?: string
  data_stocks?: number
  protocol_version?: string
}

export interface PendingFactorRow {
  factor_id: string
  name: string
  expression: string
  family: string
  hypothesis: string
  mechanism: string
  ast_hash: string
  rankic: number
  icir: number
  coverage: number
  queued_at: string
}

export interface LlmSettings {
  provider: string
  endpoint: string
  model: string
  temperature: number | null
  has_key: boolean
  models: string[]
  mode: string
}

export interface ProviderRow {
  name: string
  base_url: string
  model: string
  temperature: number | null
  models: string[]
  has_key: boolean
  key_tail: string
  active: boolean
}

export interface ProvidersResponse {
  providers: ProviderRow[]
}

// ---- AI 对话(Hermes 风格事件流) ----
export type ChatRole = 'user' | 'assistant'
export type ChatStatus = 'idle' | 'running' | 'done' | 'error' | 'stopped'

export interface ChatMessage {
  role: ChatRole
  text: string
  ts: string
  model?: string
}

export type ChatEvent =
  | { ts: string; type: 'tool'; action: string; ok: boolean; dur_ms: number; preview: string; mine_budget_used?: number | null; mine_budget_limit?: number | null }
  | { ts: string; type: 'switch'; text: string }
  | { ts: string; type: 'notice'; text: string }
  | { ts: string; type: 'reply'; text: string }
  | { ts: string; type: 'sources'; items: { n: number; title: string; url: string; excerpt?: string; evidence_level?: string }[] }

export interface FactorLifecycleStage {
  label: string
  state: 'ready' | 'complete' | 'pending' | 'blocked'
  detail: string
  runId: string
  status: string
}

export interface FactorLifecycle {
  expression: string
  canonical: string
  ast_hash: string
  matches: { runId: string; kind: string; status: string; reason: string; finishedAt: string }[]
  stages: FactorLifecycleStage[]
  similar: { runId: string; name: string; expression: string; status: string; similarity: number }[]
  error?: string
}

export interface ChatSnapshot {
  id: string
  status: ChatStatus
  created: string
  model: string
  override?: string
  messages: ChatMessage[]
  events: ChatEvent[]
}

export interface ChatSessionRow {
  id: string
  created: string
  status: ChatStatus
  model: string
  override: string
  n_msgs: number
  preview: string
}

async function get<T>(url: string): Promise<T> {
  // 配置、会话和运行状态都是服务端实时状态，禁止浏览器复用旧的离线响应。
  const r = await fetch(url, { cache: 'no-store' })
  if (!r.ok) throw new Error(`GET ${url} → ${r.status}`)
  return r.json() as Promise<T>
}

async function post<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const data = (await r.json()) as T & { error?: string }
  if (!r.ok) throw new Error(data.error ?? `POST ${url} → ${r.status}`)
  return data
}

export const api = {
  overview: () => get<Overview>('/api/workspace/overview'),
  factors: (regen = false) =>
    get<{ rows: FactorCandidate[]; generatedAt: string }>(
      `/api/workspace/factors${regen ? '?regen=1' : ''}`,
    ),
  startRun: (kind: 'prescreen' | 'confirm' | 'ai_generate', factor: RunRecord['factor']) =>
    post<RunRecord>('/api/workspace/runs', { kind, factor }),
  // 数据源能力合同 (贴文 P0-7): 与提示词/编译预检同一事实源 factor_contract
  factorCapability: (ds: string) => get<{
    data_source: string; generatable: string[]; mounted: string[]
    n_generatable: number; families: string[]; family_labels: Record<string, string>
    subfamilies: string[]; text: string; hash: string; wind_installed: boolean
  }>(`/api/workspace/factor_capability/${ds}`),
  factorLifecycle: (expression: string) =>
    get<FactorLifecycle>(`/api/workspace/factor-lifecycle?expression=${encodeURIComponent(expression)}`),
  run: (runId: string) => get<RunRecord>(`/api/workspace/runs/${runId}`),
  report: (runId: string) => get<ReportSnapshot>(`/api/workspace/runs/${runId}/report`),
  runAdvice: (runId: string) => get<{
    runId: string; summary: string; status: string
    title?: string
    config?: [string, string][]
    metrics_rows?: [string, string][]
    reason?: string
    principle?: string
    advices: { id: string; text: string; hint: string; kind: string
               factor: Record<string, unknown> }[]
  }>(`/api/workspace/runs/${runId}/advice`),
  runKnowledgeCard: (runId: string) =>
    get<{ ast_hash?: string; expr?: string; name?: string; content?: string;
          chars?: number; lines?: number; error?: string }>(
      `/api/workspace/runs/${runId}/knowledge-card`),
  logLearning: (runId: string) =>
    post<{ ok?: boolean; file?: string; error?: string; chars?: number }>(
      `/api/workspace/runs/${runId}/learn`, {}),
  history: () => get<{ rows: HistoryRow[] }>('/api/workspace/history'),
  pending: () => get<{ rows: PendingFactorRow[] }>('/api/workspace/pending'),
  confirmPending: () =>
    post<{ submitted: number; runs: RunRecord[] }>('/api/workspace/confirm-pending', {}),
  llmSettings: () => get<LlmSettings>('/api/workspace/llm-settings'),
  saveLlmSettings: (s: Record<string, unknown>) =>
    post<LlmSettings>('/api/workspace/llm-settings', s),
  providers: () => get<ProvidersResponse>('/api/workspace/providers'),
  providerUpsert: (body: Record<string, unknown>) =>
    post<ProvidersResponse>('/api/workspace/providers/upsert', body),
  providerActivate: (name: string) =>
    post<ProvidersResponse & { provider: ProviderRow }>('/api/workspace/providers/activate', { name }),
  providerDelete: (name: string) =>
    post<ProvidersResponse>('/api/workspace/providers/delete', { name }),
  chatSend: (sessionId: string, message: string, model?: string) =>
    post<ChatSnapshot>('/api/workspace/chat', { sessionId, message, model }),
  chatSnapshot: (sessionId: string) =>
    get<ChatSnapshot>(`/api/workspace/chat/${sessionId}`),
  chatSessions: () =>
    get<{ sessions: ChatSessionRow[] }>('/api/workspace/chat-sessions'),
  chatModels: () =>
    get<{ models: string[]; current: string; source: string }>(
      '/api/workspace/chat-models'),
  chatSetModel: (sessionId: string, model: string) =>
    post<ChatSnapshot>('/api/workspace/chat/model', { sessionId, model }),
  // 中断当前轮(2026-10-06): 只停本轮, 中断前的对话内容留在面板上
  chatCancel: (sessionId: string) =>
    post<ChatSnapshot>('/api/workspace/chat/cancel', { sessionId }),
  llmTest: () => post<{ ok: boolean; latency_ms?: number; models_count?: number; models?: string[]; error?: string }>(
    '/api/workspace/llm-test', {}),
  exportJq: () => post<{ ok: boolean; code?: string; path?: string; pool?: string; error?: string }>(
    '/api/workspace/export-jq', {}),
  saveStrategy: (name: string, code: string) =>
    post<{ ok: boolean; path?: string; name?: string; error?: string }>(
      '/api/workspace/strategies/save', { name, code }),
  genCode: (expression: string, name: string, hypothesis?: string) =>
    post<{ ok: boolean; name?: string; code?: string; lines?: number; path?: string; error?: string }>(
      '/api/workspace/gen-code', { expression, name, hypothesis }),
  strategies: () =>
    get<{ strategies: { name: string; size: number; lines: number; updated: string }[] }>(
      '/api/workspace/strategies'),
  strategyCode: (name: string) =>
    get<{ name: string; code: string; lines: number }>(
      `/api/workspace/strategies/${encodeURIComponent(name)}`),
  strategyRename: (name: string, newName: string) =>
    post<{ ok: boolean; strategies: unknown[]; error?: string }>(
      '/api/workspace/strategies/rename', { name, newName }),
  strategyDelete: (name: string) =>
    post<{ ok: boolean; strategies: unknown[]; error?: string }>(
      '/api/workspace/strategies/delete', { name }),
  favorites: () =>
    get<{ favorites: { strategies: string[]; runs: string[]; articles: string[] } }>('/api/workspace/favorites'),
  favoriteToggle: (kind: 'strategy' | 'run' | 'article', key: string) =>
    post<{ ok: boolean; action: string; favorites: { strategies: string[]; runs: string[]; articles: string[] } }>(
      '/api/workspace/favorites/toggle', { kind, key }),
  // ---- RAG 文章库 ----
  ragArticles: () =>
    get<{ articles: RagArticle[]; crawl: RagCrawlState; groups: RagGroups }>('/api/workspace/rag/articles'),
  ragArticle: (doc: string) =>
    get<RagArticleDetail>(`/api/workspace/rag/article/${encodeURIComponent(doc)}`),
  ragPdfUrl: (fname: string) => `/api/workspace/rag/pdf/${encodeURIComponent(fname)}`,
  ragSummarize: (doc: string) =>
    post<{ ok?: boolean; doc?: string; summary?: string; outline?: string[]; error?: string }>(
      '/api/workspace/rag/summarize', { doc }),
  ragCrawl: (source: 'arxiv' | 'local', query: string, path: string, maxResults: number) =>
    post<{ ok?: boolean; error?: string; state?: RagCrawlState }>(
      '/api/workspace/rag/crawl', { source, query, path, max_results: maxResults }),
  ragGroupCreate: (name: string) =>
    post<{ ok?: boolean; error?: string; groups: string[] }>('/api/workspace/rag/group/create', { name }),
  ragGroupRename: (name: string, newName: string) =>
    post<{ ok?: boolean; error?: string; groups: string[] }>('/api/workspace/rag/group/rename', { name, new_name: newName }),
  ragGroupDelete: (name: string) =>
    post<{ ok?: boolean; error?: string; groups: string[] }>('/api/workspace/rag/group/delete', { name }),
  ragGroupAssign: (doc: string, group: string) =>
    post<{ ok?: boolean; error?: string; assign: Record<string, string> }>('/api/workspace/rag/group/assign', { doc, group }),
  ragGroupAuto: () =>
    post<{ ok?: boolean; error?: string; changed: number; groups: string[]; assign: Record<string, string> }>(
      '/api/workspace/rag/group/auto', {}),
  skills: () =>
    get<{ skills: { name: string; title: string; description: string; kind: string }[] }>(
      '/api/workspace/skills'),
  skillDetail: (name: string) =>
    get<{ name?: string; content?: string; chars?: number; lines?: number; error?: string }>(
      `/api/workspace/skills/${encodeURIComponent(name)}`),
  experimentState: () =>
    get<{ best: Record<string, unknown> | null; last: Record<string, unknown> | null;
          notes: Record<string, unknown>[]; n_notes: number }>(
      '/api/workspace/experiment/state'),
  rollback: () =>
    post<{ ok: boolean; config: Record<string, unknown> } | { error: string }>(
      '/api/workspace/experiment/rollback', {}),
}
