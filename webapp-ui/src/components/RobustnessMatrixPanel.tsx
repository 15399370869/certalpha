import { afterCommit } from '../lib/afterCommit'
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldAlert, XCircle } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, type RobustnessMatrixSummary } from '../lib/api'
import { Btn, Panel, PanelHead } from './ui'

const pct = (value: number | null | undefined) => value == null ? '—' : `${(value * 100).toFixed(1)}%`
const num = (value: number | null | undefined, digits = 4) => value == null ? '—' : value.toFixed(digits)

function Verdict({ data }: { data: RobustnessMatrixSummary }) {
  const formal = data.release_eligible
  const failed = data.verdict === 'failed'
  const Icon = formal ? CheckCircle2 : failed ? XCircle : AlertTriangle
  const label = formal ? '正式矩阵通过' : failed ? '矩阵未通过' : '证据不足'
  const cls = formal ? 'border-ok/40 text-ok' : failed ? 'border-bad/40 text-bad' : 'border-warn/40 text-warn'
  return (
    <span className={`inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-1 text-xs font-medium ${cls}`}>
      <Icon size={13} aria-hidden /> {label}
    </span>
  )
}

export function RobustnessMatrixPanel() {
  const [data, setData] = useState<RobustnessMatrixSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = useCallback(() => {
    setLoading(true)
    api.robustnessMatrix()
      .then((value) => { setData(value); setError('') })
      .catch((reason) => setError(String(reason)))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => afterCommit(() => { load() }), [load])

  const complete = useMemo(
    () => data?.dimension_coverage.filter((row) => row.complete).length ?? 0,
    [data],
  )

  return (
    <Panel>
      <PanelHead
        title="正式因子稳健性矩阵"
        sub="预注册 14 个维度；默认先看最差折、失败比例和敏感区域，不以最佳结果作结论"
        right={data ? <Verdict data={data} /> : undefined}
      />

      {loading && (
        <div className="space-y-3 p-5" aria-live="polite" aria-label="正在读取稳健性矩阵">
          <div className="h-16 animate-pulse rounded-lg bg-panel2/60" />
          <div className="h-36 animate-pulse rounded-lg bg-panel2/60" />
        </div>
      )}

      {!loading && error && (
        <div className="flex flex-wrap items-center justify-between gap-3 p-5">
          <div className="flex items-start gap-2 text-sm text-bad">
            <ShieldAlert size={17} className="mt-0.5 shrink-0" aria-hidden />
            <div><div className="font-medium">稳健性证据接口不可用</div><div className="mt-1 text-xs text-muted">{error}</div></div>
          </div>
          <Btn onClick={load}><RefreshCw size={13} /> 重新读取</Btn>
        </div>
      )}

      {!loading && !error && data && (
        <div className="p-5">
          {(!data.available || data.evidence_mode !== 'real_data') && (
            <div className="mb-4 flex items-start gap-2 rounded-lg border border-warn/35 bg-warn/5 px-3.5 py-3 text-xs leading-relaxed text-warn">
              <AlertTriangle size={16} className="mt-0.5 shrink-0" aria-hidden />
              <span>
                {!data.available
                  ? data.message ?? '尚未完成正式稳健性矩阵，不得宣称因子稳健。'
                  : '当前仅有合成机制自检：它证明矩阵、门禁和网页接线可运行，不是该因子的真实市场稳健性证据。'}
              </span>
            </div>
          )}

          <div className="grid overflow-hidden rounded-lg border border-line bg-bg/35 grid-cols-2 xl:grid-cols-4">
            <AuditValue
              label="最差时间折"
              value={data.worst_time_fold ? `${data.worst_time_fold.level} · ${num(data.worst_time_fold.mean_rankic)}` : '未形成'}
              note="RankIC；必须严格大于 0"
              bad={!data.worst_time_fold || (data.worst_time_fold.mean_rankic ?? 0) <= 0}
            />
            <AuditValue
              label="失败比例"
              value={pct(data.overall_failure_rate)}
              note="失败、证据不足与未评价均进分母"
              bad={(data.overall_failure_rate ?? 1) > 0.25}
            />
            <AuditValue
              label="方向一致率"
              value={pct(data.direction_consistency)}
              note="全部可评价扰动；阈值 75%"
              bad={(data.direction_consistency ?? 0) < 0.75}
            />
            <AuditValue
              label="维度覆盖"
              value={`${complete} / ${data.dimension_coverage.length || 14}`}
              note="缺一维即不得进入正式稳健结论"
              bad={complete !== data.dimension_coverage.length}
            />
          </div>

          <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(280px,0.65fr)]">
            <div className="min-w-0">
              <div className="mb-2 flex items-end justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-ink">逐维压力结果</h3>
                  <p className="mt-1 text-xs text-muted">表格按失败比例排序；最佳案例不在主视图展示</p>
                </div>
                <Btn onClick={load} disabled={loading}><RefreshCw size={13} /> 刷新</Btn>
              </div>
              <div className="overflow-x-auto rounded-lg border border-line">
                <table className="w-full min-w-[720px] border-collapse text-left text-xs tabular-nums">
                  <thead className="bg-panel2/55 text-muted">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">维度</th>
                      <th className="px-3 py-2.5 font-medium">案例</th>
                      <th className="px-3 py-2.5 font-medium">失败</th>
                      <th className="px-3 py-2.5 font-medium">最差层级</th>
                      <th className="px-3 py-2.5 font-medium">最差 RankIC</th>
                      <th className="px-3 py-2.5 font-medium">敏感性</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {[...data.dimension_summaries]
                      .sort((a, b) => b.failure_rate - a.failure_rate || a.label.localeCompare(b.label, 'zh-CN'))
                      .map((row) => (
                        <tr key={row.dimension_id} className="bg-panel/30 hover:bg-panel2/35">
                          <td className="px-3 py-2.5 font-medium text-ink">{row.label}</td>
                          <td className="px-3 py-2.5 text-muted">{row.n_cases}</td>
                          <td className={`px-3 py-2.5 ${row.failure_rate > 0 ? 'text-bad' : 'text-muted'}`}>{pct(row.failure_rate)}</td>
                          <td className="px-3 py-2.5 text-muted">{row.worst_case?.level ?? '—'}</td>
                          <td className="px-3 py-2.5 font-mono text-ink">{num(row.worst_case?.mean_rankic)}</td>
                          <td className="px-3 py-2.5">
                            <span className={row.sensitive ? 'text-warn' : 'text-muted'}>
                              {row.sensitive ? row.sensitivity_reasons.join('；') || '需复核' : '未触发'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    {data.dimension_summaries.length === 0 && (
                      <tr><td colSpan={6} className="px-3 py-8 text-center text-muted">尚无真实矩阵案例</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <aside className="min-w-0">
              <h3 className="text-sm font-semibold text-ink">敏感区域</h3>
              <p className="mt-1 text-xs leading-relaxed text-muted">只要某维出现失败，或 RankIC 跨度超过 0.02，就在这里暴露。</p>
              <div className="mt-3 divide-y divide-line overflow-hidden rounded-lg border border-line bg-bg/35">
                {data.sensitive_regions.map((row) => (
                  <div key={row.dimension_id} className="px-3.5 py-3">
                    <div className="flex items-start justify-between gap-3">
                      <span className="text-xs font-medium text-ink">{row.label}</span>
                      <span className="text-xs tabular-nums text-warn">失败 {pct(row.failure_rate)}</span>
                    </div>
                    <div className="mt-1.5 text-xs leading-relaxed text-muted">
                      {row.sensitivity_reasons.join('；') || '需人工复核'}
                      {row.worst_case && <>；最弱层级 {row.worst_case.level}（RankIC {num(row.worst_case.mean_rankic)}）</>}
                    </div>
                  </div>
                ))}
                {data.sensitive_regions.length === 0 && (
                  <div className="flex items-start gap-2 px-3.5 py-4 text-xs leading-relaxed text-muted">
                    <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-ok" aria-hidden />
                    当前已运行案例未触发敏感阈值。若为合成自检，这句话不代表真实因子稳健。
                  </div>
                )}
              </div>

              <div className="mt-4">
                <h3 className="text-sm font-semibold text-ink">未覆盖项</h3>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {data.dimension_coverage.filter((row) => !row.complete).map((row) => (
                    <span key={row.dimension_id} title={`缺少: ${row.missing_levels.join(', ') || '有效案例'}`}
                      className="rounded border border-warn/35 px-2 py-1 text-[11px] text-warn">
                      {row.label}
                    </span>
                  ))}
                  {data.dimension_coverage.length > 0 && complete === data.dimension_coverage.length && (
                    <span className="text-xs text-muted">14 个维度均有登记案例。</span>
                  )}
                </div>
              </div>
            </aside>
          </div>

          <div className="mt-5 border-t border-line pt-3 text-[11px] leading-relaxed text-muted">
            协议 {data.protocol_id}@{data.protocol_version} · 协议指纹 {data.protocol_sha256.slice(0, 12)}
            {data.report_sha256 ? ` · 报告指纹 ${data.report_sha256.slice(0, 12)}` : ''}
            {data.factor_id ? ` · 因子 ${data.factor_id}` : ''}。{data.claim_boundary}
          </div>
        </div>
      )}
    </Panel>
  )
}

function AuditValue({ label, value, note, bad }: {
  label: string; value: string; note: string; bad: boolean
}) {
  return (
    <div className="border-b border-line px-4 py-3.5 last:border-b-0 odd:border-r xl:border-b-0 xl:not-last:border-r">
      <div className="text-xs text-muted">{label}</div>
      <div className={`mt-1.5 text-base font-semibold tabular-nums ${bad ? 'text-warn' : 'text-ink'}`}>{value}</div>
      <div className="mt-1 text-[11px] leading-relaxed text-muted">{note}</div>
    </div>
  )
}

