// API 客户端与类型 — 对应后端 scripts/workspace_server.py 的 /api/workspace/*

export type RunStatus =
  | 'queued'
  | 'running'
  | 'success'
  | 'rejected'
  | 'needs_revision'
  | 'duplicate'
  | 'blacklisted'
  | 'not_evaluated'
  | 'cancelled'
  | 'interrupted'
  | 'timeout'
  | 'failed'

export type ExecutionState =
  | 'created' | 'queued' | 'running' | 'succeeded'
  | 'static_check_failed' | 'data_error' | 'infra_error'
  | 'timed_out' | 'cancelled' | 'interrupted'

export interface StateEvent {
  seq: number
  from: ExecutionState | null
  to: ExecutionState
  event: string
  at: string
  error_class?: string
  detail?: string
}

export interface PrincipleExplain {
  math?: string
  econ?: string
  finance?: string
  source?: string
}

// ---- RAG 文章库 ----
export interface RagDeletePlan {
  doc: string; scope: 'article' | 'pdf'; token: string
  files: { name: string; sha256: string | null; kind: string }[]
  affected_docs: string[]; related_docs: string[]
}
export interface RagTrashItem extends RagDeletePlan { id: string; deleted_at: string; active: boolean }
export interface RagArticle {
  documentRole?: 'ORIGINAL_LITERATURE' | 'MACHINE_DRAFT' | ''
  reviewStatus?: string
  relatedOriginal?: string
  pdfDeleted?: boolean
  doc: string
  title: string
  kind: 'crawled' | 'deep_read' | 'kb_note'
  source: string
  date: string
  authors: string
  url: string
  pdf: string
  pdfStatus: 'verified_local' | 'missing_or_unverified' | 'downloaded_unreadable' | 'legacy_unverified' | 'integrity_failed' | ''
  pdfSha256: string
  pdfBytes: number
  pdfTextChars: number
  pageStore: string
  pageStoreSha256: string
  pageStoreValid: boolean
  methodSpec: string
  methodSpecSha256: string
  methodSpecStatus: string
  methodSpecValid: boolean
  methodSpecReviewed: boolean
  /** Ledger-derived review state. Older servers may expose only methodSpecReviewed. */
  methodSpecReviewStatus?: PaperMethodReviewStatus
  pdfExists: boolean
  pdfHashMatches: boolean
  pdfActualSha256: string
  pdfActualBytes: number
  tags: string[]
  chars: number
  hasSummary: boolean
  preview: string
  group: string
}

export type PaperMethodReviewStatus =
  | 'PENDING'
  | 'HUMAN_APPROVED'
  | 'HUMAN_REJECTED'
  | 'NEEDS_REVISION'

export type PaperMethodField =
  | 'research_question'
  | 'asset_class'
  | 'universe'
  | 'sample_period'
  | 'prediction_target'
  | 'horizon'
  | 'features'
  | 'formulas'
  | 'model'
  | 'loss_function'
  | 'training_scheme'
  | 'portfolio_construction'
  | 'cost_assumptions'
  | 'evaluation_metrics'
  | 'failure_conditions'

export interface PaperSourceLocation {
  location_id: string
  page_number: number
  section: string
  quote: string
  quote_offsets: [number, number]
  text_sha256?: string
}

export interface PaperFieldProvenance {
  value_index: number | null
  location_ids: string[]
  inference_type: string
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
  methodSpec: PaperMethodSpec | null
}

export interface PaperReadingFinding {
  topic: string; text: string; kind: string; refs: string[]
}
export interface PaperReading {
  title: string; pdf_sha256: string; page_count: number; status: string; model: string
  blocks: { id: string; page: number; offsets: number[]; original: string; translation?: string; notes?: string; checks?: string[] }[]
  summary: PaperReadingFinding[]; outline: PaperReadingFinding[]; methods: PaperReadingFinding[]
  glossary: { term: string; translation: string }[]; notes: string[]; empty_pages: number[]
}
export interface PaperReadingJob {
  running?: boolean; phase?: string; page?: number; translated?: number; total?: number; error?: string
}

export interface PaperMethodSpec {
  schema: string
  paper_id: string
  paper_title: string
  pdf_sha256: string
  research_question: string
  asset_class: string
  universe: string
  sample_period: string
  prediction_target: string
  horizon: string
  features: string[]
  formulas: string[]
  model: string
  loss_function: string
  training_scheme: string
  portfolio_construction: string
  cost_assumptions: string
  evaluation_metrics: string[]
  failure_conditions: string[]
  source_locations: PaperSourceLocation[]
  field_provenance?: Partial<Record<PaperMethodField, PaperFieldProvenance[]>>
  extraction_status: 'EMPTY' | 'PARTIAL' | 'COMPLETE'
  human_review_status: PaperMethodReviewStatus
  spec_sha256: string
}

export interface FactorEvidenceGrade {
  schema: string
  implementation_type: '严格复现' | '近似复现' | '论文启发代理' | 'AI 自主假设'
  evidence_code: 'E0' | 'E1' | 'E2' | 'E3' | 'E4' | 'E5'
  evidence_level: string
  task_drift: boolean
  nli_labels: string[]
  grade_cap_reasons: string[]
  missing_for_upgrade: string[]
  basis: Record<string, unknown>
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
  evidence_grade: FactorEvidenceGrade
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
  bench?: { d: string; v: number | null }[]
  drawdown?: ChartPoint[]
  ic20?: ChartPoint[]
  turnover?: ChartPoint[]
  evidence_scope?: string
  claim_boundary?: string
}

export interface ChartSummary {
  benchmark_error?: string
  benchmark_status?: string
  top_n?: number
  hold?: number
  cost?: number
  evidence_scope?: string
  claim_boundary?: string
  status?: string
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
  return_metrics_source?: string | null
  ann_ret?: number | null
  portfolio_analytics?: Record<string, unknown> | null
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
  portfolio_execution_status?: string | null
  portfolio_execution_reason?: string | null
  portfolio_gross_return?: number | null
  portfolio_net_return?: number | null
  portfolio_turnover?: number | null
  portfolio_commission?: number | null
  portfolio_stamp_tax?: number | null
  portfolio_spread_cost?: number | null
  portfolio_slippage_cost?: number | null
  portfolio_impact_cost?: number | null
  portfolio_unfilled_weight?: number | null
  portfolio_cash_weight?: number | null
  portfolio_blocked_buy_count?: number | null
  portfolio_blocked_sell_count?: number | null
  portfolio_capacity_estimate?: number | null
  portfolio_delisting_writeoff_count?: number | null
  portfolio_delisting_writeoff?: number | null
}

export interface RunResult {
  reason?: string
  execution_state?: ExecutionState
  error_class?: string
  evaluated?: boolean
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

export type PrescreenOptions = { preset: 'default' | 'explore' | 'custom'; rationale?: string; thresholds?: Record<string, number> }
export interface PrescreenSelection { preset: string; thresholds: Record<string, number>; policy_hash: string; rationale: string; scope: string }
export interface IterationReferences {
  exclusions?: {RUN_CODE_DRIFT?: number; RUN_DATA_DRIFT?: number}
  scope: {source: string; universe: string; protocol: string; policy: string; pool: string}
  cutoff: string; version: string
  cases: {run_id: string; name: string; family: string; expression: string; status: string; eligible_parent: boolean; rankic?: number | null; icir?: number | null; metric_start?: string; metric_end?: string}[]
}
export interface ParentSelection {
  id: string; reference_version: string; engine: string; version: string; model: string;
  goal: string; selected_parent: string | null; candidates: IterationReferences['cases'];
  rationale: string; comparisons: string[]; next_test: string; falsifier: string; verified_note?: string;
}
export interface IntentProbe {
  syntax: string; direction: string; window: string; allowed: boolean; intent: string | null; reason: string
  price_windows: number[]; expected_windows: number[]; probes: {scenario: string; up: number; down: number}[]
}
export interface BranchRule {metric:'rankic'|'icir'|'turnover';op:'gt'|'ge'|'lt'|'le';threshold:number}
export interface BranchFeedback {
  paired?:{dates?:number;cells?:number;original_dates?:number[];original_cells?:number[];rankic_delta?:number}
  parent_id:string; child_id:string; parent_expression:string|null; child_expression:string;
  expected:unknown; falsifier:string; note:string; prompt_allowed:boolean; evidence:unknown;
  edit:{operator:string;from:number;to:number}|null;
  rows:(BranchRule & {parent:number|null;child:number|null;delta:number|null;status:string;reason:string})[]
}
export interface RunRecord {
  branch_feedback?:BranchFeedback
  iteration_references?: IterationReferences
  runId: string
  prescreen_selection?: PrescreenSelection
  kind: 'prescreen' | 'confirm' | 'ai_generate'
  status: RunStatus
  execution_state?: ExecutionState
  error_class?: string
  evaluated?: boolean
  state_model_version?: string
  state_history?: StateEvent[]
  factor: {
    id: string; name: string; expression: string; family: string
    hypothesis: string; mechanism: string
    economic_rationale?: string; kb_docs?: string[]
    parent_run_id?: string
    research_intent?: string; expected_window?: number; target_family?: string
    memory_mode?: 'retrieve' | 'branch'
    params?: Record<string, unknown> & {observationRefs?:ObservationRef[]}
    observationRefs?:ObservationRef[]
    paper_sources?: string[]
    paper_data_required?: boolean
    knowledge_model?: Record<string, unknown>
    principle?: Record<string, unknown>
    explain?: PrincipleExplain
    model?: string; prompt_hash?: string
    exploration_budget?:{max_trials:number;family_max_trials:number}
    prescreen_options?: PrescreenOptions | null
    start_date?: string; end_date?: string
    data_source?: string; universe?: string
    experiment_operation?: string
    experiment_hypothesis?: string
    experiment_changes?: string[]
    experiment_expected?: string
    evidence_grade?: FactorEvidenceGrade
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

export interface ResearchCampaign {
  family_hash:string; reservations:number; unique_formulas:number; repeat_count:number
  remaining:number|null; observed_tests:number; submitted:number; generated:number
  evaluated:number; rejected:number; descriptive_bonferroni:number|null; note:string
}
export interface WorkspaceBuild {
  branch:string|null; commit:string|null; expected_commit:string|null; dirty:boolean|null
  source_sha256:string; frontend_sha256:string|null; verified:boolean; hashes_match:boolean
  started_at:string; built_at:string|null
}
export interface FactorReview {
  model:string; inputHash:string; taskId:string
  findings:{evidence:string; risk:string; test:string}[]
}
export interface ReportSnapshot {
  demo?:boolean
  campaign?:ResearchCampaign|null
  research_action?:{category:string;action:string}
  intent_probe?:IntentProbe
  branch_feedback?:BranchFeedback
  runId: string
  kind: string
  status: RunStatus
  execution_state?: ExecutionState
  error_class?: string
  evaluated?: boolean
  state_model_version?: string
  state_history?: StateEvent[]
  research_verdict?: string
  research_verdict_zh?: string
  research_note?: string
  direction_check?: string
  ast_hash?: string
  factor: RunRecord['factor']
  metrics: RunMetrics
  series?: ChartSeries
  chart?: ChartSummary
  chart_error?: string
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

export interface ActiveTaskEntry {
  kind?: string
  status?: string
  execution_state?: ExecutionState
  error_class?: string
  state_history?: StateEvent[]
  pid_host?: number
  rec?: {
    runId?: string; kind?: string; status?: string; startedAt?: string
    factor?: { expression?: string; name?: string; family?: string }
    research_verdict?: string; research_verdict_zh?: string; research_note?: string
    execution_state?: ExecutionState; error_class?: string; state_history?: StateEvent[]
  }
}

export interface ActiveTasksResponse {
  active: Record<string, ActiveTaskEntry>
  inMemory: Record<string, {
    kind?: string; status?: string; startedAt?: string
    execution_state?: ExecutionState; error_class?: string
  }>
}

export interface HistoryRow {
  branch_feedback?:BranchFeedback
  prescreen_selection?: PrescreenSelection
  runId: string
  kind: string
  status: RunStatus
  execution_state?: ExecutionState
  error_class?: string
  evaluated?: boolean
  state_model_version?: string
  state_history?: StateEvent[]
  // 三类状态分离(§2): 执行状态之外的研究判定随行落盘
  research_verdict?: string
  research_verdict_zh?: string
  research_note?: string
  direction_check?: string
  ast_hash?: string
  startedAt: string | null
  finishedAt: string | null
  executionMode: string
  demo: boolean
  factor: {
    id: string; name: string; expression: string; evidence_grade?: FactorEvidenceGrade
    family?: string; subfamily?: string; hypothesis?: string; mechanism?: string
  }
  research_verdict_effective?: string
  research_verdict_zh_effective?: string
  verdict_source?: string
  multifactor_admissible?: boolean
  factor_identity?: string
  duplicate_count?: number
  variant_rank?: number
  duplicate_of?: string | null
  is_duplicate?: boolean
  comparability?: 'complete' | 'partial' | 'unknown'
  comparability_missing?: string[]
  universe_norm?: string
  reason: string
  metrics?: {
    rankic?: number | null; icir?: number | null; coverage?: number | null
    return_metrics_source?: string | null
    dsr?: number | null; pbo?: number | null; turnover?: number | null
    sharpe?: number | null; max_dd?: number | null
    monotonicity?: number | null; strict_monotonic?: boolean | null
    annual_turnover?: number | null
    // 读数升级 #4/#5/#7/#8: 历史行新读数(随 _append_history 落盘)
    monotonicity_pvalue?: number | null; signal_halflife_days?: number | null
    trial_budget_ratio?: number | null; frozen_out_of_set_share?: number | null
  }
  protocol_name?: string
  dateRange?: { start?: string; end?: string } | null
  // O3: 池名实校验警告 + 实际数据池画像
  universe_warning?: string
  data_universe?: string
  data_stocks?: number
  protocol_version?: string
}

export type TargetComparison = {date: string} & (
  {available:false;reason:string;before_count:number;after_count:number} |
  {available:true;stocks:{code:string;before:number;after:number}[];top10:number[];cash:number[];
   industries:{name:string;benchmark:number;before:number;after:number}[]})
export interface MultifactorDiagnostics {
  target_comparison?: TargetComparison[]
  window: {
    start: string; end: string; n_dates: number; universe: string
    horizon: number; rebalance_days: number; method: string
  }
  coverage: { mean_stocks: number; min_stocks: number }
  label?: { mean_labeled: number; missing_ratio: number | null; n_dates: number; note: string }
  exposure?: {
    date?: string | null; top_n?: number; n_names?: number; error?: string; claim?: string
    concentration?: { max_weight: number; hhi: number; effective_n: number }
    size?: { portfolio_pct: number | null; benchmark_pct: number; note: string }
    liquidity?: { portfolio_pct: number | null; benchmark_pct: number; note: string }
    industries?: Array<{ name: string; portfolio: number; benchmark: number; active: number }>
    constrained?: { max_weight: number | null; max_industry_active: number | null
      limits: { max_weight: number; industry_deviation: number }; feasible: boolean
      method?: string; reason?: string | null; note: string }
  }
  factors: Array<{
    name: string; expression: string; weight: number; n: number
    ic_mean: number | null; icir: number | null; ic_t: number | null
    pos_rate: number | null; coverage: number | null
  }>
  corr: {
    names: string[]; matrix: Array<Array<number | null>>
    avg_abs_offdiag: number | null
    max_pair: { a: string; b: string; corr: number } | null
  }
  orthogonal: Array<{
    name: string; order: number; residual_ic_mean: number | null
    residual_icir: number | null; incremental_icir: number
  }>
  composite: {
    n: number; ic_mean: number | null; icir: number | null
    ic_t: number | null; pos_rate: number | null
    net_incremental_icir: number | null; net_incremental_ic: number | null
    best_single: { name: string; icir: number | null }
    drop_one: Array<{ name: string; icir_without: number | null; delta_icir: number | null }>
  }
  stability: {
    split: string
    first: HalfStat
    second: HalfStat
    ic_decay: number
    sign_consistent: boolean
  } | null
  field_coverage: Array<{
    field: string; coverage: number | null
    last_date: string | null; stale_days: number | null
  }>
  hints: string[]
  claim_boundary: string
}

export interface HalfStat {
  start: string | null; end: string | null
  n: number; ic_mean: number | null; icir: number | null
  ic_t: number | null; pos_rate: number | null
}

export interface ConfirmationContractOption {
  hyp_id: string; contract_sha256: string; run_id: string; title: string
  execution: { data_source: string; universe: string; start_date: string; end_date: string }
  available: boolean; missing: string[]; reason: string
}
export interface ConfirmationSelection {
  ast_hash: string; hyp_id: string; contract_sha256: string; run_id: string; holdoutToken: string
}
export interface PendingFactorRow {
  confirmation?: { status: string; reason: string; contracts: ConfirmationContractOption[] }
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
  remember_key?: boolean
  credential_storage?: string
}

export interface ProvidersResponse {
  providers: ProviderRow[]
}

export interface LlmConnectionTest {
  ok: boolean
  check?: 'chat_completion'
  provider?: string
  endpoint?: string
  model?: string
  returned_model?: string
  transport?: 'sse' | 'json'
  checked_at?: string
  latency_ms?: number
  chat_latency_ms?: number
  models_count?: number
  models?: string[]
  models_warning?: string
  stale?: boolean
  error?: string
}

// ---- AI 对话(Hermes 风格事件流) ----
export type ChatRole = 'user' | 'assistant'
export type ChatStatus = 'idle' | 'running' | 'done' | 'error' | 'stopped'

export type ObservationRef = {taskId:string;parentRef:string;stocks:string[];asOf:string;dataVersion:string;evidenceFingerprint:string|null;snapshotSha256:string}
export type FactorTurnOptions = {feedbackRunId?:string; operation:'explain'|'revise'; dataSource:'static'|'csmar'; universe:'hs300'|'zz1000'|'a500'|'all'}
export interface NoteAnchor {
  view: 'formatted' | 'plain'
  start: number
  quote: string
  before?: string
  after?: string
}
export interface ChatNote extends NoteAnchor {
  id: string
  question: string
  answer: string
  ts: string
}
export interface ChatMessage {
  notes?: ChatNote[]
  factorEvidence?: {number:number; id:string; asOf:string; sha256:string; universe:string; scope:Record<string,unknown>; row:{run_id:string; name?:string; expression?:string; rankic?:number|null; icir?:number|null; metric_start?:string; metric_end?:string}}[]
  factorMaterials?: {version:number; sha256:string}
  mainOperation?: "revise"
  factorTurn?: FactorTurnOptions & {previousExpression:string}
  childRole?: 'factor-iteration' | 'stock-inquiry'
  costeer?:Record<string,unknown>
  observationRefs?: ObservationRef[]
  id?: string
  role: ChatRole
  text: string
  ts: string
  model?: string
  // 本轮实际工具回执索引(服务端持久化); 只存动作与预览, 不存完整事件流
  refs?: { eid: string; action: string; ok: boolean; dur_ms?: number | null; preview: string }[]
}

export interface ChatMemoryItem {
  id: string
  text: string
  kind: 'preference' | 'agreement' | 'task_state'
  scope: string
  status: 'active' | 'candidate' | 'disabled' | 'superseded' | 'expired'
  created_at: string
  updated_at: string
  created_by: string
  expires_at: string
  note: string
  superseded_by?: string
  source: { session_id?: string; message_ids?: string[]; note?: string }
}

export interface ChatSummaryRow {
  id: string
  version: number
  created_at: string
  model: string
  sections: Record<string, string>
  refs: string[]
  covered_ids: string[]
}

export interface ChatContextUsage {
  mode?: 'full' | 'budgeted' | 'summarized' | 'degraded' | 'pit' | 'error'
  budget_tokens?: number
  original_tokens?: number
  sent_tokens?: number
  sent_messages?: number
  summarized_messages?: number
  dropped_older?: number
  memory_ids?: string[]
  summary_version?: number | null
  recalled_ids?: string[]
  error?: string
  note?: string
}

export interface ChatTaskState {
  sessionId: string
  stage: string
  goal: string
  hypothesis?: string
  plan_version: number
  approved: boolean
  approval?: Record<string, unknown> | null
  plan_scope: Record<string, unknown>
  steps: { index: number; command: string; status: string }[]
  open_steps: { index: number; command: string; status: string }[]
  scope_note: string
  sources?: { message_ids?: string[] }
  note?: string
  error?: string
}

export interface ChatMemoryView {
  sessionId: string
  memory: ChatMemoryItem[]
  summaries: ChatSummaryRow[]
  context_usage: ChatContextUsage
  task_state: ChatTaskState | null
}

export interface StrategyTaskParameters {
  stocks: string[]; as_of: string; signal_date: string; horizon_sessions: number; strategies: string[]
}
export interface StrategyObservation {
  status: string; task_hash: string; evidence_hash: string; parameters: StrategyTaskParameters
  missing: string[]; evidence: Record<string, string>
  observations: { stock: string; strategy: string; name: string; status: string; direction: string
    value: number | null; conditions_met: string[]; conditions_missed: string[]; invalidation: string }[]
}
export interface PitEvidenceEntry {
  fragments?: Array<{text: string; char_start: number; char_end: number; page_number?: number | null; page_verified?: boolean; page_locator?: string}>
  evidence_id: string
  doc: string
  heading?: string
  available_at?: string
  published_at?: string
  document_sha256?: string
  chunk_id?: string
  char_start?: number | null
  char_end?: number | null
  page_number?: number | null
  scope_status?: string
  excerpt?: string
  excerpt_truncated?: boolean
}

export type ChatEvent =
  | { ts: string; type: 'pit_evidence'; status: 'pending' | 'found' | 'rejected' | 'error'; as_of: string; error?: string; reason?: string; zero_reason?: string; n_entries?: number; docs?: string[]; diagnostic?: Record<string, unknown>; summary?: string; entries?: PitEvidenceEntry[]; entries_truncated?: boolean }
  | { ts: string; type: 'strategy_observation'; result: StrategyObservation }
  | { ts: string; type: 'tool_start'; action: string; detail?: string }
  | { ts: string; type: 'tool'; action: string; ok: boolean; dur_ms: number; preview: string; mine_budget_used?: number | null; mine_budget_limit?: number | null }
  | { ts: string; type: 'switch'; text: string }
  | { ts: string; type: 'notice'; text: string }
  | { ts: string; type: 'reply'; text: string }
  | { ts: string; type: 'probe_report'; text: string }
  | { ts: string; type: 'sources'; items: { n: number; title: string; url: string; excerpt?: string; evidence_level?: string; pdf_name?: string; pdf_sha256?: string; pdf_verified?: boolean; paper_id?: string; page_store_name?: string; page_store_sha256?: string; rag_doc?: string }[] }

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
  semantic_identity?: {
    exact_canonical: string
    exact_hash: string
    algebraic_canonical: string
    algebraic_hash: string
    rank_semantic_canonical: string
    rank_semantic_hash: string
    rank_semantic_orientation: number
  }
  matches: { runId: string; kind: string; status: string; reason: string; finishedAt: string }[]
  stages: FactorLifecycleStage[]
  similar: { runId: string; name: string; expression: string; status: string; similarity: number }[]
  semantic_matches?: { runId: string; name: string; expression: string; status: string; layer: 'algebraic' | 'rank_order'; orientation: number }[]
  behavior_policy?: { status: string; metrics: string[]; claim_boundary: string }
  evidence_grade: FactorEvidenceGrade
  error?: string
}

export interface ChatProgressRecord {
  id: string
  question_ts: string
  question_index: number
  elapsed_ms: number
  status: string
  events: ChatEvent[]
}

export type WorkflowAction = 'approve' | 'revise' | 'finish' | 'commit' | 'new_task'
export interface ChatWorkflowState {
  stage: 'explore' | 'plan' | 'implement' | 'commit'
  task_id: string; version: number; plan_hash: string
  plan: null | { observationRefs?:ObservationRef[]; goal: string; hypothesis: string; validation: string; deliverables: string
    scope: Record<string, string>; steps: { title: string; command: Record<string, unknown> }[] }
  approval: null | { at: string; version: number; plan_hash: string }
  steps: { status: string; started_at?: string; finished_at?: string; result?: string; error?: string }[]
  receipt: null | { id: string; note: string; artifacts: { path: string; sha256: string }[]
    published: { path: string; sha256: string }[] }
}

export interface ChatSnapshot {
  strategyTask?: { parameters: StrategyTaskParameters; task_hash: string } | null
  workflow?: ChatWorkflowState
  progress?: ChatProgressRecord[]
  pit_as_of?: string | null
  id: string
  status: ChatStatus
  created: string
  model: string
  override?: string
  messages: ChatMessage[]
  events: ChatEvent[]
}

export interface ChatSessionRow {
  last_activity_at?: string | null
  id: string
  created: string
  status: ChatStatus
  model: string
  override: string
  n_msgs: number
  preview: string
  title: string
  group: string
}

export interface ChatGroupRow {
  name: string
  count: number
}

export interface EvaluationProtocolEntry {
  protocol_id: string
  protocol_version: string
  protocol_ref: string
  protocol_hash: string
  stage: 'prescreen' | 'confirm' | 'outer' | 'portfolio'
  status: string
  description: string
  universe: Record<string, unknown>
  date_range: Record<string, unknown>
  folds: Record<string, unknown>
  label: Record<string, unknown>
  entry_time: string
  exit_time: string
  holding_period: Record<string, unknown>
  winsorization: Record<string, unknown>
  neutralization: Record<string, unknown>
  top_k: Record<string, unknown>
  rebalance_frequency: Record<string, unknown>
  cost_model: Record<string, unknown>
  tradability_mask: Record<string, unknown>
  metrics: string[]
  thresholds: Record<string, unknown>
  claim_boundary?: string
}

export interface EvaluationProtocolRegistry {
  schema_version: string
  registry_id: string
  registry_version: string
  registry_hash: string
  defaults: Record<string, string>
  protocols: EvaluationProtocolEntry[]
  differences: { field: string; same: boolean; values: Record<string, unknown> }[]
}

export type EvidenceStatus = 'ACTIVE' | 'HISTORICAL' | 'REVOKED' | 'SUPERSEDED'

export interface ActiveEvidenceEntry {
  evidence_id: string
  evidence_kind?: string
  title?: string
  status: EvidenceStatus
  data_source: string
  protocol_ref: string
  code_sha256: string | null
  data_sha256: string | null
  artifact_sha256: string
  artifact_path: string
  claim_boundary: string
  superseded_by: string | null
  revoked_reason?: string
  counts_toward_completion?: boolean
  include_in_model_leaderboard?: boolean
  include_in_homepage?: boolean
  include_in_defense?: boolean
  eligible_for_current_claims: boolean
  display?: {
    checked_at?: string
    completion_state?: string
    summary?: string
    historical_record?: string[]
    proven?: string[]
    limitations?: string[]
  }
}

export interface ActiveEvidenceRegistry {
  schema_version: string
  registry_id: string
  registry_version: string
  updated_at?: string
  registry_hash: string
  entries: ActiveEvidenceEntry[]
  status_counts: Record<EvidenceStatus, number>
  completion: {
    active_completed: number
    active_total: number
    rate: number | null
    excluded_non_active: number
  }
  eligible_evidence_ids: string[]
  model_leaderboard_evidence_ids: string[]
  homepage_evidence_ids: string[]
  defense_evidence_ids: string[]
  notices: { level: string; code: string; message: string }[]
}

export interface RobustnessCaseRef {
  case_id: string
  dimension: string
  level: string
  mean_rankic: number | null
  icir: number | null
  net_return: number | null
  turnover: number | null
  status: string
  failure_reasons: string[]
}

export interface RobustnessDimensionCoverage {
  dimension_id: string
  label: string
  complete: boolean
  observed_levels: string[]
  required_levels: string[]
  missing_levels: string[]
  minimum_distinct_levels: number
}

export interface RobustnessDimensionSummary {
  dimension_id: string
  label: string
  n_cases: number
  n_failed: number
  n_insufficient: number
  failure_rate: number
  direction_consistency?: number
  sign_flip_count?: number
  worst_case: RobustnessCaseRef | null
  primary_metric_range: number | null
  sensitive: boolean
  sensitivity_reasons: string[]
}

export interface RobustnessMatrixSummary {
  available: boolean
  verdict: 'passed' | 'failed' | 'insufficient'
  release_eligible: boolean
  evidence_mode: 'real_data' | 'mechanism_selftest' | null
  factor_id: string | null
  claim_boundary: string
  n_cases: number
  overall_failure_rate: number | null
  direction_consistency: number | null
  worst_time_fold: RobustnessCaseRef | null
  sensitive_regions: RobustnessDimensionSummary[]
  dimension_summaries: RobustnessDimensionSummary[]
  dimension_coverage: RobustnessDimensionCoverage[]
  incomplete_dimensions: string[]
  protocol_id: string
  protocol_version: string
  protocol_sha256: string
  report_sha256: string | null
  display_contract: Record<string, unknown>
  message?: string
}

const OFFLINE_HINT = '无法连接工作台服务（127.0.0.1:8600）。请先启动：'
  + '.venv\\Scripts\\python.exe scripts\\workspace_server.py --port 8600 --disable-schedulers'

async function request(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init)
  } catch (e) {
    const err = e as Error
    // 取消是正常控制流，保持原样；网络层失败（服务未启动/连接被拒）给出可操作提示。
    if (err?.name === 'AbortError') throw err
    throw new Error(`${OFFLINE_HINT}（${err?.message || '网络错误'}）`)
  }
}

async function get<T>(url: string, signal?: AbortSignal): Promise<T> {
  // 配置、会话和运行状态都是服务端实时状态，禁止浏览器复用旧的离线响应。
  const r = await request(url, { cache: 'no-store', signal })
  if (!r.ok) throw new Error(`GET ${url} → ${r.status}`)
  return r.json() as Promise<T>
}

async function post<T>(url: string, body: unknown): Promise<T> {
  const r = await request(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const text = await r.text()
  let data: (T & { error?: string }) | null = null
  try {
    data = text ? (JSON.parse(text) as T & { error?: string }) : null
  } catch {
    data = null
  }
  if (!r.ok) throw new Error(data?.error ?? `POST ${url} → ${r.status}`)
  if (data === null) throw new Error(`POST ${url} 返回了非 JSON 响应`)
  return data
}

export interface ConfirmPendingResult {
  requestId?: string
  replayed?: boolean
  warnings?: { ast_hash: string; reason: string }[]
  submitted: number
  runs: RunRecord[]
  skipped?: { ast_hash: string; factor_id: string; status: string; reason: string }[]
  track?: string
  reason?: string
}

export const api = {
  workspaceBuild: () => get<{build:WorkspaceBuild|null}>('/api/workspace/health'),
  independentReview: (factor:Record<string,unknown>) => post<FactorReview>('/api/workspace/factor-review',factor),
  overview: () => get<Overview>('/api/workspace/overview'),
  factors: (regen = false, signal?: AbortSignal) =>
    get<{ rows: FactorCandidate[]; generatedAt: string }>(
      `/api/workspace/factors${regen ? '?regen=1' : ''}`, signal,
    ),
  prescreenOptions: () => get<{ presets: Record<string, Record<string, number>>; ranges: Record<string, [number, number]>; min_valid_days: number }>('/api/workspace/prescreen-options'),
  intentCheck: (factor:Record<string,unknown>) => post<IntentProbe>('/api/workspace/factor-intent-check',factor),
  chooseParent: (source: string, universe: string, family: string, version: string, goal: string) =>
    post<ParentSelection>('/api/workspace/parent-selection', {source, universe, family, version, goal}),
  latestParentSelection: (version: string) =>
    get<{receipt: ParentSelection | null}>(`/api/workspace/parent-selection?version=${encodeURIComponent(version)}`),
  iterationReferences: (source: string, universe: string, family: string) =>
    get<IterationReferences>(`/api/workspace/iteration-references?${new URLSearchParams({source, universe, family})}`),
  iterateFactor: (parentRef: string, factor: RunRecord['factor'], refs?:ObservationRef[]) =>
    post<RunRecord>('/api/workspace/subagents/factor-iteration', {parentRef, factor, observationRefs:refs?.length ? refs.map(({taskId,snapshotSha256})=>({taskId,snapshotSha256})):undefined}),
  analyzeStock: (parentRef:string, ref:ObservationRef) =>
    post<{items:{text:string;evidence:{label:string;value:string}[]}[];model:string;taskId:string;snapshotSha256:string}>('/api/workspace/subagents/stock-analysis',{parentRef,observation:{taskId:ref.taskId,snapshotSha256:ref.snapshotSha256}}),
  dailyStock: (parentRef: string, symbol: string) =>
    post<{observationRef:ObservationRef;report: {name:string; code:string; date:string; summary:string; run:string; chart:{date:string;close:number}[]; sections:{title:string;source:string;rows:string[][]}[]}}>('/api/workspace/subagents/stock-inquiry', {parentRef, task:{kind:'daily_review',symbol}}),
  resolveStock: (parentRef: string, symbol: string) =>
    post<{code:string;name:string}>('/api/workspace/subagents/stock-inquiry', {parentRef, task:{kind:'resolve_name',symbol}}),
  inquireStock: (parentRef: string, task: StrategyTaskParameters, question = '') =>
    post<{observationRef:ObservationRef; subagent: {taskId: string}; result: StrategyObservation; answer: string}>('/api/workspace/subagents/stock-inquiry', {parentRef, task, question}),
  startRun: (kind: 'prescreen' | 'confirm' | 'ai_generate', factor: RunRecord['factor']) =>
    post<RunRecord>('/api/workspace/runs', { kind, factor }),
  // 数据源能力合同 (贴文 P0-7): 与提示词/编译预检同一事实源 factor_contract
  factorCapability: (ds: string) => get<{
    data_source: string; generatable: string[]; mounted: string[]
    n_generatable: number; families: string[]; family_labels: Record<string, string>
    subfamilies: string[]; text: string; hash: string; csmar_installed: boolean
  }>(`/api/workspace/factor_capability/${ds}`),
  factorLifecycle: (expression: string) =>
    get<FactorLifecycle>(`/api/workspace/factor-lifecycle?expression=${encodeURIComponent(expression)}`),
  evaluationProtocols: () => get<EvaluationProtocolRegistry>(
    '/api/workspace/evaluation-protocols'),
  evidenceRegistry: () => get<ActiveEvidenceRegistry>(
    '/api/workspace/evidence-registry'),
  robustnessMatrix: () => get<RobustnessMatrixSummary>(
    '/api/workspace/robustness-matrix'),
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
  multifactorDiagnosticsStart: (body: {
    factors: { name: string; expression: string; weight?: number }[]
    universe?: string; start?: string; end?: string
    top_n?: number; horizon?: number; rebalance_days?: number; max_dates?: number
  }) => post<{ jobId: string; status: string; cached?: boolean }>(
    '/api/workspace/multifactor/diagnostics', body),
  multifactorDiagnosticsGet: (jobId: string) => get<{
    status: string; result?: MultifactorDiagnostics; error?: string; cached?: boolean
    stage?: string; progress?: number; elapsed?: number; hint?: string; timeout_seconds?: number
  }>(`/api/workspace/multifactor/diagnostics/${encodeURIComponent(jobId)}`),
  multifactorDiagnosticsCancel: (jobId: string) => post<{ status: string }>(
    `/api/workspace/multifactor/diagnostics/${encodeURIComponent(jobId)}/cancel`, {}),
  historyForward: (runId: string) => get<HistoryForwardResponse>(`/api/workspace/runs/${encodeURIComponent(runId)}/forward-validation`),
  createHistoryForward: (runId: string, body: { mode: 'replay' | 'prospective'; request_id: string; start?: string; end?: string }) =>
    post<HistoryForwardTrial>(`/api/workspace/runs/${encodeURIComponent(runId)}/forward-validation`, body),
  controlHistoryForward: (runId: string, id: string, action: 'advance' | 'cancel') =>
    post<HistoryForwardTrial>(`/api/workspace/runs/${encodeURIComponent(runId)}/forward-validation/${encodeURIComponent(id)}/${action}`, {}),
  pending: () => get<{ rows: PendingFactorRow[] }>('/api/workspace/pending'),
  confirmPending: (requestId: string, items: ConfirmationSelection[]) =>
    post<ConfirmPendingResult>('/api/workspace/confirm-pending', { requestId, items }),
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
  // requestId(§6.3): 网络重试携带同一编号, 服务端命中缓存直接回放, 不重复执行
  chatWorkflow: (sessionId: string, action: WorkflowAction, planHash: string, version: number) =>
    post<ChatSnapshot>('/api/workspace/chat/workflow', { sessionId, action, planHash, version }),
  askNote: (sessionId: string, messageId: string, note: NoteAnchor & { id: string; question: string }) =>
    post<ChatNote>('/api/workspace/chat/notes', { sessionId, messageId, ...note }),
  chatSend: (sessionId: string, message: string, model?: string, requestId?: string, strategyTask?: StrategyTaskParameters, asOf?: string, attachments?: { name: string; text: string; originalChars: number; truncated: boolean }[], observationRefs?: ObservationRef[], observationParent?: string, childRole?: ChatMessage['childRole'], factorTurn?: FactorTurnOptions | {replayMessageId:string}, mainOperation?: "revise") =>
    // as_of 为服务端权威字段名；驼峰 asOf 仅作旧客户端兼容，服务端读取顺序 as_of → asOf
    post<ChatSnapshot>('/api/workspace/chat', { sessionId, message, model, requestId, strategyTask, childRole, factorTurn, mainOperation, as_of: asOf, observationRefs:observationRefs?.length ? observationRefs.map(({taskId,snapshotSha256})=>({taskId,snapshotSha256})) : undefined, observationParent:observationRefs?.length ? observationParent : undefined, attachments: attachments && attachments.length ? attachments : undefined }),
  // §6.2 服务器权威活动任务表(刷新恢复, 不依赖浏览器内存)
  activeTasks: () => get<ActiveTasksResponse>('/api/workspace/tasks/active'),
  // §6.1 任务取消: 排队出队/运行中杀子进程树
  cancelRun: (runId: string) =>
    post<{ ok?: boolean; state?: string; error?: string }>('/api/workspace/runs/cancel', { runId }),
  chatSnapshot: (sessionId: string) =>
    get<ChatSnapshot>(`/api/workspace/chat/${sessionId}`),
  chatSessions: (query = '') =>
    get<{ sessions: ChatSessionRow[]; groups: ChatGroupRow[] }>(`/api/workspace/chat-sessions${query.trim() ? `?q=${encodeURIComponent(query.trim())}` : ''}`),
  chatModels: () =>
    get<{ models: string[]; current: string; source: string }>(
      '/api/workspace/chat-models'),
  chatSetModel: (sessionId: string, model: string) =>
    post<ChatSnapshot>('/api/workspace/chat/model', { sessionId, model }),
  chatRename: (sessionId: string, title: string) =>
    post<{ ok: boolean; id: string; title: string }>('/api/workspace/chat-sessions/rename', { sessionId, title }),
  chatDelete: (sessionId: string, options?: { dropSummaries?: boolean; dropMemory?: boolean }) =>
    post<{ ok: boolean; id: string; summaries_deleted?: number; memory_deleted?: string[] }>(
      '/api/workspace/chat-sessions/delete', { sessionId, ...(options ?? {}) }),
  chatMessageDelete: (sessionId: string, messageId: string) =>
    post<{ ok: boolean; id: string; message_id: string; summaries_deleted: string[]; memory_disabled: string[] }>(
      '/api/workspace/chat-messages/delete', { sessionId, messageId }),
  chatMemory: (sessionId: string, includeInactive = false) =>
    get<ChatMemoryView>(
      `/api/workspace/chat-memory?sessionId=${encodeURIComponent(sessionId)}` +
      (includeInactive ? '&all=1' : '')),
  chatMemoryAction: (body: { action: string } & Record<string, unknown>) =>
    post<{ ok: boolean; item?: ChatMemoryItem; error?: string }>('/api/workspace/chat-memory', body),
  chatGroupCreate: (name: string) =>
    post<{ ok: boolean; name: string; groups: string[] }>('/api/workspace/chat-groups/create', { name }),
  chatGroupRename: (oldName: string, newName: string) =>
    post<{ ok: boolean; old: string; name: string; groups: string[] }>('/api/workspace/chat-groups/rename', { oldName, newName }),
  chatGroupDelete: (name: string) =>
    post<{ ok: boolean; name: string; moved: number; groups: string[] }>('/api/workspace/chat-groups/delete', { name }),
  chatGroupAssign: (sessionId: string, group: string) =>
    post<{ ok: boolean; id: string; group: string }>('/api/workspace/chat-groups/assign', { sessionId, group }),
  // 中断当前轮(2026-10-06): 只停本轮, 中断前的对话内容留在面板上
  chatCancel: (sessionId: string) =>
    post<ChatSnapshot>('/api/workspace/chat/cancel', { sessionId }),
  llmTest: (expected?: Pick<LlmSettings, 'provider' | 'endpoint' | 'model'>) =>
    post<LlmConnectionTest>('/api/workspace/llm-test', expected ?? {}),
  exportJq: () => post<{ ok: boolean; code?: string; path?: string; pool?: string; error?: string }>(
    '/api/workspace/export-jq', {}),
  saveStrategy: (name: string, code: string) =>
    post<{ ok: boolean; path?: string; name?: string; error?: string }>(
      '/api/workspace/strategies/save', { name, code }),
  genCode: (expression: string, name: string, hypothesis?: string, sessionId?: string) =>
    post<{ ok: boolean; name?: string; code?: string; lines?: number; path?: string; error?: string; recorded?: boolean }>(
      '/api/workspace/gen-code', { expression, name, hypothesis, sessionId }),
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
  ragDeletePreview: (doc: string, scope: 'article' | 'pdf') =>
    post<{ ok: boolean; result?: RagDeletePlan; error?: string }>('/api/workspace/rag/delete-preview', { doc, scope }),
  ragDelete: (doc: string, scope: 'article' | 'pdf', token: string) =>
    post<{ ok: boolean; result?: RagTrashItem; error?: string }>('/api/workspace/rag/delete', { doc, scope, token }),
  ragTrash: () => get<{ items: RagTrashItem[] }>('/api/workspace/rag/trash'),
  ragRestore: (id: string) => post<{ ok: boolean; error?: string }>('/api/workspace/rag/restore', { id }),
  ragArticles: () =>
    get<{ articles: RagArticle[]; crawl: RagCrawlState; groups: RagGroups }>('/api/workspace/rag/articles'),
  ragArticle: (doc: string) =>
    get<RagArticleDetail>(`/api/workspace/rag/article/${encodeURIComponent(doc)}`),
  ragPdfUrl: (fname: string) => `/api/workspace/rag/pdf/${encodeURIComponent(fname)}`,
  ragPdfPageUrl: (doc: string, hash: string, page: number) =>
    `/api/workspace/rag/pdf-page/${encodeURIComponent(doc)}/${hash}/${page}.png`,
  ragReader: (doc: string) => get<{ reader?: PaperReading; job?: PaperReadingJob; error?: string }>(
    `/api/workspace/rag/reader/${encodeURIComponent(doc)}`),
  ragReaderStart: (doc: string, page?: number, model?: string) => post<{ ok?: boolean; job?: PaperReadingJob; error?: string }>(
    '/api/workspace/rag/reader/start', { doc, page, model }),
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
export type HistoryForwardTrial = {
  id: string; state: string;
  contract: { mode: 'replay' | 'prospective'; start: string; end: string; registered_at: string; sha256: string; expression: string; direction: number; universe: string; protocol_ref: string };
  events: { at: string; stage: string; reason: string; failure_stage?: string; failure_type?: string }[];
  result: null | {
    implementation: string; forward_days: number; evidence_class: string; claim_boundary: string;
    prediction: { rankic: number | null; icir: number | null; valid_days: number; mature_days: number; pending_label_days: number; icir_definition: string };
    execution: null | { summary: Record<string, number | null>; portfolio: { net: Record<string, number | null> } };
  };
}
export type HistoryForwardResponse = {
  precheck: {
    run_id: string; blockers: string[]; binding_hash: string | null;
    binding: null | { expression: string; direction: number; universe: string; research_start: string; research_end: string; protocol_ref: string;
      trading_design: { label_horizon_days: number; rebalance_days: number } };
    replay_earliest: string | null; replay_latest: string | null; first_forward_session: string | null;
    protected_windows: string[][]; readiness_note: string; claim_boundary: string;
  };
  trials: HistoryForwardTrial[];
}
