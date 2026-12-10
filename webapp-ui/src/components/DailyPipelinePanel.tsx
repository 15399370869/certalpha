export type PipelineView = {
  enabled: boolean; heartbeat_at: string | null; heartbeat_fresh: boolean;
  lanes: { name: string; label: string; status: string; day: string | null; next_check_at?: string | null;
    attempts: number; last: { day?: string; status?: string; message?: string; finished_at?: string;
      result?: { admission?: string | { status: string }; matured_ic_dates_max?: number;
        daily?: { inputs: number; signals: number; settlements: number } } } }[]
}
const statuses: Record<string, string> = { DISABLED: '未启用', RUNNING: '正在执行', QUEUED: '已提交',
  READY: '等待调度启动', SETTLED: '本版本已处理', COOLDOWN: '等待再次检查', RETRY_LIMIT: '已达本日重试上限',
  WAITING_WINDOW: '等待执行窗口', CALENDAR_UNAVAILABLE: '日历或合同待核验',
  WAITING_1530: '等待收盘', NON_TRADING_DAY: '非交易日', BLOCKED_DAILY_CUTOFF: '本日已截止',
  BLOCKED_CALENDAR_NOT_COVERED: '前向日历未覆盖', WAITING_FIRST_SIGNAL_DATE: '等待首个前向交易日' }
const admissions: Record<string, string> = { BLOCKED: '未通过，未发布评分', STAGED_BLOCKED: '未通过，未发布评分',
  EVIDENCE_BLOCKED: '证据待核验，未发布评分', SCORED: '通过，已评分', CASH_ONLY: '通过，本日为空仓',
  STALE: '合格特征日期滞后，未发布当日评分', WAITING_CURRENT_INPUT: '等待当日合格输入', WAITING_SCORE: '等待评分检查' }
const time = (value: string) => new Date(value).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false })

export function DailyPipelinePanel({ data }: { data: PipelineView }) {
  return <div className="space-y-3 rounded-lg border border-line p-3" data-testid="daily-pipeline">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">每日运行链</h3>
      <span className={'text-sm ' + (data.enabled && data.heartbeat_fresh ? 'text-brand' : 'text-bad')}>
        {!data.enabled ? '独立调度未启用' : data.heartbeat_fresh ? '独立调度心跳正常' : '心跳未到或已过期'}
      </span>
    </div>
    <p className="text-xs text-muted">每 5 分钟检查 · 北京时间 · Windows 已登录且电脑唤醒时运行 · 不依赖网页保持打开</p>
    <p className="text-xs text-muted">最近心跳：{data.heartbeat_at ? time(data.heartbeat_at) : '尚无记录'}。下方网页收盘设置仅控制网页内调度。</p>
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
      {data.lanes.map(lane => {
        const result = lane.last.result
        const admission = typeof result?.admission === 'string' ? result.admission : result?.admission?.status
        return <article key={lane.name} className="min-w-0 space-y-1 rounded-md bg-panel2 p-3 text-sm">
          <h4 className="font-medium">{lane.label}</h4>
          <p>{statuses[lane.status] || lane.status} · {lane.day || '等待交易日'}</p>
          {lane.last.message && <p className="break-words text-muted">{lane.last.message}</p>}
          {admission && <p>数据准入：{admissions[admission] || admission}</p>}
          {result?.daily && <p>当日输入 {result.daily.inputs} · 信号 {result.daily.signals} · 结算 {result.daily.settlements}</p>}
          {result?.matured_ic_dates_max !== undefined && <p>单账户最多已成熟标签日期：{result.matured_ic_dates_max}</p>}
          <p className="text-xs text-muted">本日尝试 {lane.attempts} 次{lane.next_check_at ? ' · 下次检查 ' + time(lane.next_check_at) : ''}</p>
          {lane.last.finished_at && <p className="text-xs text-muted">最近结果 {lane.last.day} · {time(lane.last.finished_at)}</p>}
        </article>
      })}
    </div>
  </div>
}
