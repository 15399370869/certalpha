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
  ingestionNote?: { text?: string; running?: boolean; error?: string } | null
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
  rankic_days?: number
  score_basis?: string
  selection_sign?: 1 | -1
  direction_declared?: boolean
  raw_rankic?: number | null
  raw_icir?: number | null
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
  layer_days?: number
  layer_spread_order?: 'Q1-Q5'
  layer_observed_returns?: number
  layer_member_observations?: number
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
  data?: {
    stocks?: number; days?: number; start?: string; end?: string; source?: string; universe?: string
    pool_profile?: { big_board_share?: number; style?: string }
    signal_window?: {
      version: string; input_start: string; evaluation_start: string; warmup_days: number
      evaluation_days: number; valid_rows: number; union_stocks: number; members_min: number; members_max: number
    }
    signal_quality?: { first_fill: string | null; daily_ic_days: number; ic_consistent: boolean | null }
  }
  universe_warning?: string
  fwd_timing?: string
}

export type PrescreenOptions = { preset: 'default' | 'explore' | 'custom'; rationale?: string; thresholds?: Record<string, number> }
export interface PrescreenSelection { preset: string; thresholds: Record<string, number>; policy_hash: string; rationale: string; scope: string }
export type StyleValues = Record<'raw'|'industry'|'size'|'joint',number>
export type StyleMatch = {status:'computed'|'insufficient';reason?:string; dates?:number;cells?:number;start?:string;end?:string
  rankic?:Record<string,StyleValues>; net?:Record<string,StyleValues>;net_reason?:string;net_start?:string;net_end?:string
  rankic_effects?:{industry:number;size:number;remaining:number}; net_effects?:{industry:number;size:number;remaining:number}}
export interface IterationReferences {
  common_sample?: {style?:StyleMatch;status:'aligned'|'diagnostic'|'insufficient'; note:string; start?:string; end?:string
    dates?:number; cells?:number; metrics?: Record<string,{rankic:number; icir:number|null}>}
  proposal_review?: import('../components/ProposalReview').Review
  notice?: string
  policy?: {workspace: string}
  scope: {source: string; universe: string; protocol: string; policy: string; pool: string}
  cutoff: string; version: string
  cases: {run_id: string; name: string; family: string; expression: string; status: string; eligible_parent: boolean; attribution_ready?: boolean; rankic?: number | null; icir?: number | null; metric_start?: string; metric_end?: string}[]
}
export interface ParentSelection {
  id: string; reference_version: string; engine: string; version: string; model: string;
  goal: string; selected_parent: string | null; candidates: IterationReferences['cases'];
  rationale: string; comparisons: string[]; next_test: string; falsifier: string; verified_note?: string;
}
export interface IntentProbe {
  syntax: string; direction: string; window: string; allowed: boolean; intent: string | null; reason: string
  activity_windows?: number[]; price_windows: number[]; expected_windows: number[]; probes: {scenario: string; up: number; down: number}[]
}
export interface BranchRule {metric:'rankic'|'icir'|'turnover';op:'gt'|'ge'|'lt'|'le';threshold:number}
export interface FailureTrace {
  stage:string|null; stdout_bytes:number|null; stderr_bytes:number|null; exit_code:number|null
  budget:'reserved'|'unknown'; reservation_seq:number|null; evaluated:boolean; trial_id:number|null
}
export interface BranchFeedback {
  assessment?: {category:string;title:string;cautions:string[];guidance:string;screen?:string|null}
  paired?: {
    style?:StyleMatch
    mode?:string; start?:string; end?:string; dates?:number; cells?:number;
    original_dates?:number[]; original_cells?:number[];
    original_rankic_delta?:number; sample_effect?:number
    segments?:{start:string; end:string; days:number; rankic_delta:number}[]
    turnover?:{reason?:string;top_n?:number;days?:number;start?:string;end?:string;values?:number[]}
    rankic?:number[]; rankic_delta?:number; icir?:(number|null)[];
    inference?:{ci_lower?:number;ci_upper?:number;reason?:string};
    net_start?:string; net_end?:string; net_return?:number[]; net_delta?:number; net_reason?:string;
  }
  parent_id:string; child_id:string; parent_expression:string|null; child_expression:string;
  expected:unknown; falsifier:string; note:string; prompt_allowed:boolean; evidence:unknown;
  edit:{operator:string;from:number;to:number}|null;
  rows:(BranchRule & {original?:(number|null)[];parent:number|null;child:number|null;delta:number|null;status:string;reason:string})[]
}
export interface RunRecord {
  proposal_review?: import('../components/ProposalReview').Review
  failure_trace?: FailureTrace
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
    avoid_repeat?:boolean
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

export type StyleLeg = {net?:number;gross?:number;turnover?:number;drawdown?:number;rankic?:number|null;ic_dates?:number;nav?:number[];reason?:string}
export type StyleAttribution = {
  status:string; reason?:string; start?:string; end?:string; dates?:string[]
  legs?:Record<string,StyleLeg>; effects?:{industry:number;size:number;remaining:number}
  coverage?:{eligible:number;matched:number;missing_size:number;missing_industry:number}
}
export interface BudgetPreview {
  related?:{counts:Record<string,number>; examples:{id:string;match:string;state:string;name:string}[]}
  reservations:number; remaining:number|null; limit:number|null; repeat_count:number
  settings_repeats:number; completed_matches:number; unscoped_trials:number
  failed_reservations:number; failed_run_ids:string[]
  blocked:'family_budget_changed'|'family_budget_exhausted'|'duplicate_prescreen_settings'|null
}
export interface ResearchCampaign {
  family_hash:string; reservations:number; unique_formulas:number; repeat_count:number
  remaining:number|null; observed_tests:number; submitted:number; generated:number
  evaluated:number; rejected:number; descriptive_bonferroni:number|null; note:string
}
export interface LedgerReviewRow {
  line:number; trial_id:number; factor_id:string|null
  reason:'no_candidate'|'multiple_candidates'|'already_observed'|'single_candidate'
  candidate_count:number
  candidates:{line:number;trial_id:number;missing:string[];occupied:boolean}[]
}
export interface TrialSummary {
  nTrials:number|null
  error?:string
  reconciliation?:{stored_count:number;attempt_count:number;next_trial_id:number;duplicate_ids:number;unbound_observations:number;checkpoint_current:boolean;review?:{rows:LedgerReviewRow[];reasons:Record<string,number>}}
}
export interface WorkspaceBuild {
  branch:string|null; commit:string|null; expected_commit:string|null; dirty:boolean|null
  source_sha256:string; frontend_sha256:string|null; verified:boolean; hashes_match:boolean
  started_at:string; built_at:string|null; runtime_match?:boolean; changed?:string[]; build_provenance?:boolean
  issues?:string[]; changed_file_count?:number
  changed_files?:{file:string;kind:'added'|'removed'|'modified'}[]
}
export interface FactorReview {
  model:string; inputHash:string; taskId:string
  findings:{evidence:string; risk:string; test:string}[]
}
export interface IterationPath {
  notices:string[]; reserved:number; unknown:number
  nodes:{id:string; parent:string|null; kind:'prescreen'|'revise'; name:string; expression:string; status:string
    edit:string; criteria:(BranchRule & {status:string;delta:number|null;reason?:string})[]; reason:string; reservation:number|null
    rankic_delta:number|null; net_delta:number|null; trial_id:number|null; started:string|null}[]
}
export interface SimulationNet {
  total_return:number; cagr:number; max_drawdown:number; n_days:number
}
export interface ReportSnapshot {
  paper_data_check?: {
    status: string
    binding_verified?: boolean
    limitations?: string[]
    tested_scope?: { universe: string; data_source: string; frequency: string; first_session?: string; last_session?: string }
  }
  iteration_path?:IterationPath|null
  failure_trace?: FailureTrace
  evaluation_inputs?: {
    benchmark_gap?: string
    benchmark?: {name:string; base_date:string; return_basis:string; returns:{date:string; return:number}[]}
  }
  portfolio_execution?: {
    status?:string
    claim_boundary?:string
    n_days?:number
    portfolio?:{net?:SimulationNet}
    trade_journal?: {
      complete:boolean; initial_date:string; initial_cash_cents:number
      daily:{date:string; begin_equity_cents:number; equity_cents:number}[]
    }
    cost_detail?: { impact_cny: number; total_cny: number }
    execution?: { impact_history?: {
      version: string; window: number; minimum_obs: number; cap_bps: number
      short_history_fill_count: number; short_history_impact_cny: number
      short_history_fills: Array<{ signal_date: string; exec_date: string; instrument: string
        order_id: string; amount_obs: number; return_obs: number; impact_cents: number }>
    } }
  }
  demo?: boolean
  campaign?:ResearchCampaign|null
  research_action?:{category:string;action:string}
  intent_probe?:IntentProbe

  style_attribution?: StyleAttribution | null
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
  paper_data_check?: ReportSnapshot['paper_data_check']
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
    direction?: number; params?: Record<string, unknown> & { direction?: number }
    family?: string; subfamily?: string; hypothesis?: string; mechanism?: string
  }
  research_verdict_effective?: string
  research_verdict_zh_effective?: string
  verdict_source?: string
  multifactor_admissible?: boolean
  definition_sha256?: string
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
export type PairedICIR = {
  delta_icir: number | null; ci95: [number,number] | null; paired_dates: number
  before_icir: number | null; after_icir: number | null
  block: number; reason: string | null; valid_draws: number
}
export type WeightMethod = 'equal' | 'manual' | 'rolling' | 'shrunk'
type WeightComparison = { available: false; reason: string } | {
  available: true; start: string; end: string; n: number; lookback: number; shrink: number
  fallback: number; excluded: Array<{date: string; reason: string}>
  methods: Record<WeightMethod, {ic_mean: number | null; icir: number | null; pos_rate: number | null
    mean_weights: number[]; last_weights: number[]; replacement: number | null}>
  pairs: Array<PairedICIR & {after: WeightMethod; before: WeightMethod}>
}

export interface MultifactorDiagnostics {
  weight_comparison: WeightComparison
  bootstrap: { draws: number; seed: number; level: number }
  target_comparison?: TargetComparison[]
  window: {
    start: string; end: string; n_dates: number; universe: string
    horizon: number; rebalance_days: number; method: string
    market_end?: string; requested_end?: string; last_exit?: string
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
    abs_matrix: Array<Array<number | null>>; counts: number[][]
    avg_abs_offdiag: number | null
    max_pair: { a: string; b: string; corr: number; mean_abs: number; n: number } | null
  }
  orthogonal: Array<{
    name: string; order: number; residual_ic_mean: number | null
    residual_icir: number | null; incremental_icir: number | null; addition: PairedICIR | null
  }>
  composite: {
    n: number; ic_mean: number | null; icir: number | null
    ic_t: number | null; pos_rate: number | null
    paired_best: PairedICIR
    net_incremental_icir: number | null; net_incremental_ic: number | null
    best_single: { name: string; icir: number | null }
    drop_one: Array<PairedICIR & { name: string; icir_without: number | null }>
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
export interface ValidationRecord {
  runId: string
  name: string
  expression: string
  queued: boolean
  level: number
  rankic?: number
  icir?: number
  provider?: string
  universe?: string
  ref?: { ast_hash: string; report_sha256: string; protocol_hash: string }
  draft?: Record<string, unknown>
  issues: string[]
  checks?: { gaps: {tests: string[]; reason: string}[]
    direction?: 1 | -1 | null
    design?: {label_horizon_days: number; rebalance_days: number; signal_update_days: number
      selection: {top_n: number}; smoothing: {method: string; window: number}; cost_assumption_ref: string}
    search?: {ids: string[]; sha256: string; fdr?: number; bonferroni?: number; dsr?: number; pbo?: number}
    net?: {value: number; start: string; end: string; benchmark: boolean
      comparison?: {name: string; source: string; value: number; excess: number; warning: string
        match?: string; input_sha256: string}} }
  related: {runId: string; status: string; reason: string; verified: boolean; missing: string[]}[]
  confirmation?: PendingFactorRow['confirmation']
  window?: {start?: string; end?: string; overlaps: string[][]; reaches_confirmation?: boolean}
}

export interface ValidationData {
  studies?: import('../components/ResearchComparison').Study[]
  records: ValidationRecord[]
  protected: string[][]
  holdoutStart: string
  benchmark: null | {
    generated_at: string
    profile: string
    source: {sha256_after_lf_normalization: string}
    stats: Record<string, {n_attempts: number; pre_screen_pass: number; pre_screen_unique_expressions: number;
      passed: number; needs_revision: number; duplicate_attempts: number; generation_failed: number; evaluation_failed: number}>
  }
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
  model?: string
  taskId?: string
  question: string
  answer: string
  ts: string
}
export interface ChatMessage {
  taskId?: string
  charts?:{kind:string;title:string;source:string}[]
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

export interface ChatToolStep {
  phase?: string
  provider?: string
  status?: string
  query?: string
  mode?: string
  reason?: string
  next?: string
  location?: string
  dur_ms?: number
  source?: number
  candidates?: number
  accepted?: number
  duplicates?: number
  mismatches?: number
  displayed?: number
  characters?: number
  start?: number
  end?: number
  total?: number
  page?: number
  limit?: number
}

export interface ChatPaperQuote {
  page_number: number
  quote: string
  quote_offsets: [number, number]
  pdf_sha256: string
  paper_id: string
  retrieval_score: number
  human_review_status: 'PENDING'
  entailment_label: 'NOT_CHECKED'
}

export type ChatEvent =
  | { ts: string; type: 'model'; status: 'received' | 'retry' | 'resume' | 'failed'; detail?: string; dur_ms: number; wait_ms?: number; first_text_ms?: number }
  | { ts: string; type: 'pit_evidence'; status: 'pending' | 'found' | 'rejected' | 'error'; as_of: string; error?: string; reason?: string; zero_reason?: string; n_entries?: number; docs?: string[]; diagnostic?: Record<string, unknown>; summary?: string; entries?: PitEvidenceEntry[]; entries_truncated?: boolean }
  | { ts: string; type: 'strategy_observation'; result: StrategyObservation }
  | { ts: string; type: 'tool_start'; action: string; detail?: string }
  | { ts: string; type: 'tool'; action: string; ok: boolean; dur_ms: number; preview: string; detail?: string; cached?: boolean; steps?: ChatToolStep[]; quotes?: ChatPaperQuote[]; quote_relocated?: boolean; mine_budget_used?: number | null; mine_budget_limit?: number | null }
  | { ts: string; type: 'switch'; text: string }
  | { ts: string; type: 'notice'; text: string }
  | { ts: string; type: 'reply'; text: string }
  | { ts: string; type: 'probe_report'; text: string }
  | { ts: string; type: 'sources'; items: { n: number; title: string; url: string; excerpt?: string; evidence_level?: string; pdf_name?: string; pdf_sha256?: string; pdf_verified?: boolean; paper_id?: string; page_store_name?: string; page_store_sha256?: string; rag_doc?: string; web_read?: boolean; web_url?: string; web_text_chars?: number; abstract_only?: boolean }[] }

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
  first_text_ms?: number
  id: string
  question_ts: string
  question_index: number
  elapsed_ms: number
  status: string
  events: ChatEvent[]
}

export type WorkflowAction = 'approve' | 'revise' | 'finish' | 'commit' | 'new_task'
export interface PrescreenForm {
  expression: string; name: string; family: string; hypothesis: string
  universe: string; start_date: string; end_date: string; direction: number
  rebalance_days: number; signal_update_days: number; smoothing_window: number
  top_n: number; comparison: string
}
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
  revision?: string
  streamTurnId?: string
  strategyTask?: { parameters: StrategyTaskParameters; task_hash: string } | null
  workflow?: ChatWorkflowState
  progress?: ChatProgressRecord[]
  pit_as_of?: string | null
  id: string
  status: ChatStatus
  created: string
  model: string
  override?: string
  taskModel?: string
  followsDefault?: boolean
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

class WorkspaceNetworkError extends Error {}

async function request(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init)
  } catch (e) {
    const err = e as Error
    // 取消是正常控制流，保持原样；网络层失败（服务未启动/连接被拒）给出可操作提示。
    if (err?.name === 'AbortError') throw err
    throw new WorkspaceNetworkError(`${OFFLINE_HINT}（${err?.message || '网络错误'}）`)
  }
}

async function get<T>(url: string, signal?: AbortSignal): Promise<T> {
  // 配置、会话和运行状态都是服务端实时状态，禁止浏览器复用旧的离线响应。
  const r = await request(url, { cache: 'no-store', signal })
  if (!r.ok) throw new Error(`GET ${url} → ${r.status}`)
  return r.json() as Promise<T>
}

async function post<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await request(url, {
    signal,
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const text = await r.text().catch(error => {
    if (r.ok && error?.name !== 'AbortError') throw new WorkspaceNetworkError('接收工作台响应时连接中断')
    throw error
  })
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

// The workbench acknowledges before model generation. This deadline covers
// only receipt/snapshot HTTP traffic, never the model response or its SSE.
function chatDeadline() {
  return typeof AbortSignal.timeout === 'function' ? AbortSignal.timeout(15_000) : undefined
}

// Only a keyed chat POST can recover a lost acknowledgement. Reuse the
// original receipt, and never replay a request rejected by the workbench.
async function sendChatTurn(body: {requestId?: string; [field: string]: unknown}) {
  const url = '/api/workspace/chat'
  try {
    return await post<ChatSnapshot>(url, body, body.requestId ? chatDeadline() : undefined)
  } catch (error) {
    if (!(error instanceof WorkspaceNetworkError) || !body.requestId) throw error
    await new Promise(resolve => setTimeout(resolve, 500))
    return post<ChatSnapshot>(url, body, chatDeadline())
  }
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
  trialSummary: () => get<TrialSummary>('/api/workspace/trial-summary'),
  workspaceBuild: () => get<{build:WorkspaceBuild|null}>('/api/workspace/health?verify=1'),
  independentReview: (factor:Record<string,unknown>, model?:string) => post<FactorReview>('/api/workspace/factor-review',{...factor,model}),
  overview: () => get<Overview>('/api/workspace/overview'),
  factors: (regen = false, signal?: AbortSignal) =>
    get<{ rows: FactorCandidate[]; generatedAt: string }>(
      `/api/workspace/factors${regen ? '?regen=1' : ''}`, signal,
    ),
  prescreenOptions: () => get<{ presets: Record<string, Record<string, number>>; ranges: Record<string, [number, number]>; min_valid_days: number }>('/api/workspace/prescreen-options'),
  intentCheck: (factor:Record<string,unknown>) => post<IntentProbe>('/api/workspace/factor-intent-check',factor),
  chooseParent: (source: string, universe: string, family: string, version: string, goal: string, model?: string) =>
    post<ParentSelection>('/api/workspace/parent-selection', {source, universe, family, version, goal, model}),
  latestParentSelection: (version: string) =>
    get<{receipt: ParentSelection | null}>(`/api/workspace/parent-selection?version=${encodeURIComponent(version)}`),
  iterationReferences: (source: string, universe: string, family: string) =>
    get<IterationReferences>(`/api/workspace/iteration-references?${new URLSearchParams({source, universe, family})}`),
  iterateFactor: (parentRef: string, factor: RunRecord['factor'], refs?:ObservationRef[]) =>
    post<RunRecord>('/api/workspace/subagents/factor-iteration', {parentRef, factor, observationRefs:refs?.length ? refs.map(({taskId,snapshotSha256})=>({taskId,snapshotSha256})):undefined}),
  analyzeStock: (parentRef:string, ref:ObservationRef, model?:string) =>
    post<{items:{text:string;evidence:{label:string;value:string}[]}[];model:string;taskId:string;snapshotSha256:string}>('/api/workspace/subagents/stock-analysis',{parentRef,model,observation:{taskId:ref.taskId,snapshotSha256:ref.snapshotSha256}}),
  dailyStock: (parentRef: string, symbol: string) =>
    post<{observationRef:ObservationRef;report: {name:string; code:string; date:string; summary:string; run:string; chart:{date:string;close:number}[]; sections:{title:string;source:string;rows:string[][]}[]}}>('/api/workspace/subagents/stock-inquiry', {parentRef, task:{kind:'daily_review',symbol}}),
  resolveStock: (parentRef: string, symbol: string) =>
    post<{code:string;name:string}>('/api/workspace/subagents/stock-inquiry', {parentRef, task:{kind:'resolve_name',symbol}}),
  inquireStock: (parentRef: string, task: StrategyTaskParameters, question = '') =>
    post<{observationRef:ObservationRef; subagent: {taskId: string}; result: StrategyObservation; answer: string}>('/api/workspace/subagents/stock-inquiry', {parentRef, task, question}),
  prescreenBudget: (factor:unknown) => post<BudgetPreview>('/api/workspace/prescreen-budget',factor),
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
  validationCenter: () => get<ValidationData>('/api/workspace/validation-center'),
  multifactorDiagnosticsStart: (body: {
    factors: { name: string; expression: string; weight?: number }[]
    universe?: string; start?: string; end?: string
    top_n?: number; horizon?: number; rebalance_days?: number; max_dates?: number | null
  }) => post<{ jobId: string; status: string; cached?: boolean }>(
    '/api/workspace/multifactor/diagnostics', body),
  multifactorDiagnosticsGet: (jobId: string) => get<{
    status: string; result?: MultifactorDiagnostics; error?: string; cached?: boolean
    stage?: string; progress?: number; elapsed?: number; hint?: string; timeout_seconds?: number
  }>(`/api/workspace/multifactor/diagnostics/${encodeURIComponent(jobId)}`),
  multifactorDiagnosticsCancel: (jobId: string) => post<{ status: string }>(
    `/api/workspace/multifactor/diagnostics/${encodeURIComponent(jobId)}/cancel`, {}),
  historyForward: (runId: string) => get<HistoryForwardResponse>(`/api/workspace/runs/${encodeURIComponent(runId)}/forward-validation`),
  createHistoryForward: (runId: string, body: { mode: 'replay' | 'prospective'; request_id: string; start?: string; end?: string; auto_advance?: boolean }) =>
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
  preparePrescreen: (sessionId: string, form: PrescreenForm, state?: ChatWorkflowState) =>
    post<ChatSnapshot>('/api/workspace/chat/workflow', { sessionId, action: 'prepare_prescreen', form,
      taskId: state?.task_id, planHash: state?.plan_hash ?? '', version: state?.version ?? 0 }),
  askNote: (sessionId: string, messageId: string, note: NoteAnchor & { id: string; question: string }, model?: string) =>
    post<ChatNote>('/api/workspace/chat/notes', { sessionId, messageId, ...note, model }),
  chatSend: (sessionId: string, message: string, model?: string, requestId?: string, strategyTask?: StrategyTaskParameters, asOf?: string, attachments?: { name: string; text: string; originalChars: number; truncated: boolean }[], observationRefs?: ObservationRef[], observationParent?: string, childRole?: ChatMessage['childRole'], factorTurn?: FactorTurnOptions | {replayMessageId:string}, mainOperation?: "revise") =>
    // as_of 为服务端权威字段名；驼峰 asOf 仅作旧客户端兼容，服务端读取顺序 as_of → asOf
    sendChatTurn({ sessionId, message, model, requestId, strategyTask, childRole, factorTurn, mainOperation, as_of: asOf, observationRefs:observationRefs?.length ? observationRefs.map(({taskId,snapshotSha256})=>({taskId,snapshotSha256})) : undefined, observationParent:observationRefs?.length ? observationParent : undefined, attachments: attachments && attachments.length ? attachments : undefined }),
  // §6.2 服务器权威活动任务表(刷新恢复, 不依赖浏览器内存)
  activeTasks: () => get<ActiveTasksResponse>('/api/workspace/tasks/active'),
  // §6.1 任务取消: 排队出队/运行中杀子进程树
  cancelRun: (runId: string) =>
    post<{ ok?: boolean; state?: string; error?: string }>('/api/workspace/runs/cancel', { runId }),
  chatSnapshot: (sessionId: string) =>
    get<ChatSnapshot>(`/api/workspace/chat/${encodeURIComponent(sessionId)}`, chatDeadline()),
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
  llmTest: (expected?: Pick<LlmSettings, 'provider' | 'endpoint' | 'model'>, testModel?: string) =>
    post<LlmConnectionTest>('/api/workspace/llm-test', { ...expected, testModel }),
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
  ragArticles: (signal?: AbortSignal, preview = false) =>
    get<{ articles: RagArticle[]; crawl: RagCrawlState; groups: RagGroups; validationPending?: boolean }>('/api/workspace/rag/articles' + (preview ? '?preview=1' : ''), signal),
  ragIngestionNote: (doc: string, model?: string) =>
    post<NonNullable<RagArticleDetail['ingestionNote']>>('/api/workspace/rag/ingestion-note/start', { doc, model }),
  ragArticle: (doc: string) =>
    get<RagArticleDetail>(`/api/workspace/rag/article/${encodeURIComponent(doc)}`),
  ragPdfUrl: (fname: string) => `/api/workspace/rag/pdf/${encodeURIComponent(fname)}`,
  ragPdfPageUrl: (doc: string, hash: string, page: number) =>
    `/api/workspace/rag/pdf-page/${encodeURIComponent(doc)}/${hash}/${page}.png`,
  ragReader: async (doc: string): Promise<{ reader?: PaperReading; job?: PaperReadingJob; error?: string }> => {
    const response = await request(`/api/workspace/rag/reader/${encodeURIComponent(doc)}`, { cache: 'no-store' })
    if (response.status === 400) {
      const { error } = await response.json()
      return { error: error === '当前权限不能读取原文' ? error : 'PDF 或页级原文校验未通过，请重新摄入并校验原文。' }
    }
    if (!response.ok) throw new Error(`读取服务错误 ${response.status}`)
    return response.json()
  },
  ragReaderStart: (doc: string, page?: number, model?: string) => post<{ ok?: boolean; job?: PaperReadingJob; error?: string }>(
    '/api/workspace/rag/reader/start', { doc, page, model }),
  ragSummarize: (doc: string, model?: string) =>
    post<{ ok?: boolean; doc?: string; summary?: string; outline?: string[]; error?: string }>(
      '/api/workspace/rag/summarize', { doc, model }),
  ragCrawl: (source: 'arxiv' | 'openalex', query: string, path: string, maxResults: number, model?: string) =>
    post<{ ok?: boolean; error?: string; state?: RagCrawlState }>(
      '/api/workspace/rag/crawl', { source, query, path, max_results: maxResults, model }),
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
  contract: { mode: 'replay' | 'prospective'; request?: {auto_advance?:boolean}; start: string; end: string; registered_at: string; sha256: string; expression: string; direction: number; universe: string; protocol_ref: string };
  events: { at: string; stage: string; reason: string; failure_stage?: string; failure_type?: string }[];
  result: null | {
    implementation: string; forward_days: number; evidence_class: string; claim_boundary: string;
    prediction: { rankic: number | null; icir: number | null; valid_days: number; mature_days: number; pending_label_days: number; icir_definition: string;
      rolling?: {start:string;end:string;available:string;n:number;rankic:number|null;icir:number|null}[] };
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
