// AI 生成因子面板 — 真实 LLM API(DeepSeek 兼容) + 原理闸门 + 生成代码可编辑
// 纪律: 未配置 API Key → 明确报错(离线生成仍可用); 失败显式呈现, 绝不假装成功
import { useEffect, useState } from 'react'
import { Bot, ExternalLink, Play } from 'lucide-react'
import { api, type LlmSettings, type RunRecord } from '../lib/api'
import { compactExpr, formatExpr } from '../lib/formatExpr'
import { useWorkspace } from '../state'
import { Btn, Panel, PanelHead, Spinner, StatusBadge } from '../components/ui'
import { PrincipleExplainCards } from './PrincipleExplainCards'
import { SourceLinks } from './SourceLinks'
import { EvidenceGradeBadge } from './EvidenceGradeBadge'

type Status = 'idle' | 'running' | 'done' | 'failed'

// 数据源能力合同回读 (用户贴文方案 P0-7, 2026-10-06)
type FactorCapability = {
  data_source: string; generatable: string[]; mounted: string[]
  n_generatable: number; families: string[]; family_labels: Record<string, string>
  subfamilies: string[]; text: string; hash: string; csmar_installed: boolean
}

export function AIGenPanel({ onGoChat }: { onGoChat: () => void }) {
  const { launch } = useWorkspace()
  const [settings, setSettings] = useState<LlmSettings | null>(null)
  const [status, setStatus] = useState<Status>('idle')
  const [run, setRun] = useState<RunRecord | null>(null)
  const [err, setErr] = useState('')
  const [code, setCode] = useState('')
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState('')
  // 生成参数 (贴文 P0-7): 数据源/研究家族/基本面子类/股票池
  const [genDs, setGenDs] = useState('static')
  const [genFamily, setGenFamily] = useState('auto')
  const [genSubfamily, setGenSubfamily] = useState('auto')
  const [genUniverse, setGenUniverse] = useState('hs300')
  const [cap, setCap] = useState<FactorCapability | null>(null)

  // 数据源变化 → 回读能力合同(与提示词、编译预检同一事实源)
  useEffect(() => {
    let dead = false
    setCap(null)
    api.factorCapability(genDs).then((d) => { if (!dead) setCap(d) }).catch(() => {})
    return () => { dead = true }
  }, [genDs])

  useEffect(() => {
    api.llmSettings().then((d) => {
      setSettings(d)
      if (!model && d.model) setModel(d.model)
    }).catch(() => setSettings(null))
    api.chatModels().then((m) => setModels(m.models ?? [])).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // 轮询 AI 生成任务
  useEffect(() => {
    if (status !== 'running' || !run) return
    const t = window.setInterval(async () => {
      try {
        const fresh = await api.run(run.runId)
        setRun(fresh)
        if (fresh.status !== 'running' && fresh.status !== 'queued') {
          window.clearInterval(t)
          if (fresh.status === 'failed') {
            setStatus('failed')
            setErr(fresh.stderr || fresh.result?.reason || 'AI 生成失败')
          } else {
            setStatus('done')
            setCode(fresh.factor.expression ? formatExpr(fresh.factor.expression) : '')
            setErr('')
          }
        }
      } catch { /* 单次轮询失败忽略 */ }
    }, 2000)
    return () => window.clearInterval(t)
  }, [status, run])

  const generate = async () => {
    setErr('')
    setStatus('running')
    try {
      const rec = await api.startRun('ai_generate', {
        id: `ai_${Date.now().toString(36)}`, name: 'AI 候选', expression: '',
        family: genFamily === 'auto' ? '' : genFamily, hypothesis: '', mechanism: '', model,
        // 透传(贴文 P0-7/P0-8): 后端据此组装提示词并把同一数据源保留到预筛
        data_source: genDs, universe: genUniverse,
        target_family: genFamily === 'auto' ? '' : genFamily,
        subfamily: genFamily === 'fundamental' && genSubfamily !== 'auto' ? genSubfamily : '',
      } as RunRecord['factor'])
      setRun(rec)
    } catch (e) {
      setStatus('failed')
      setErr(String((e as Error).message ?? e))
    }
  }

  const runEdited = async (kind: 'prescreen' | 'confirm') => {
    if (!run || !code.trim()) return
    await launch(kind, { ...run.factor, expression: compactExpr(code) })
  }

  const principle = run?.factor.principle as Record<string, unknown> | undefined

  return (
    <Panel>
      <PanelHead
        title="AI 生成因子"
        right={
          settings?.has_key ? (
            <span className="rounded border border-ok/40 px-2 py-0.5 text-xs text-ok">API Key 已配置</span>
          ) : (
            <span className="rounded border border-line px-2 py-0.5 text-xs text-muted">未配置 API Key</span>
          )
        }
      />
      <div className="space-y-3 px-5 py-4">
        <div className="flex flex-wrap items-center gap-3">
          <Btn variant="primary" onClick={generate} disabled={status === 'running'}>
            <Bot size={14} /> {status === 'running' ? '生成中…' : '用真实 LLM 生成候选'}
          </Btn>
          {settings?.has_key && (
            <label className="inline-flex items-center gap-1.5 text-xs text-muted">
              <span>模型</span>
              <select value={model} onChange={(e) => setModel(e.target.value)}
                className="max-w-72 min-w-0 rounded border border-line bg-bg px-2 py-1.5 text-xs"
                aria-label="选择生成模型">
                <option value="">使用服务商默认模型</option>
                {[...new Set([settings.model, model, ...models].filter(Boolean))].map(m => <option key={m} value={m}>{m}</option>)}
              </select>
            </label>
          )}
          {settings?.has_key && settings.temperature != null && (
            <span className="font-mono text-xs text-muted">T={settings.temperature}</span>
          )}
          <a href="#" onClick={(e) => { e.preventDefault(); onGoChat() }}
            className="inline-flex items-center gap-1 text-xs text-brand underline-offset-2 hover:underline">
            <ExternalLink size={12} /> 到「AI 对话」页右上 ⚙ 配置 API
          </a>
        </div>
        {/* 生成参数: 研究家族/数据源/股票池 (用户贴文方案 P0-7, 2026-10-06) */}
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1 text-xs text-muted">
            研究家族
            <select value={genFamily}
              onChange={(e) => { setGenFamily(e.target.value); setGenSubfamily('auto') }}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="研究家族">
              {['auto', 'fundamental', 'momentum', 'reversal', 'lowvol', 'volume', 'price_volume', 'liquidity', 'event'].map((f) => (
                <option key={f} value={f}>{f === 'auto' ? '自动(按知识库)' : f}</option>
              ))}
            </select>
          </label>
          {genFamily === 'fundamental' && (
            <label className="flex flex-col gap-1 text-xs text-muted">
              基本面子类
              <select value={genSubfamily} onChange={(e) => setGenSubfamily(e.target.value)}
                className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="基本面子类">
                {['auto', ...(cap?.subfamilies ?? ['value', 'quality', 'growth', 'earnings', 'balance', 'cashflow', 'investment'])].map((s) => (
                  <option key={s} value={s}>{s === 'auto' ? '自动' : s}</option>
                ))}
              </select>
            </label>
          )}
          <label className="flex flex-col gap-1 text-xs text-muted">
            数据源
            <select value={genDs} onChange={(e) => setGenDs(e.target.value)}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="数据源">
              <option value="static">静态本地(static)</option>
              <option value="csmar">CSMAR</option>
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs text-muted">
            股票池
            <select value={genUniverse} onChange={(e) => setGenUniverse(e.target.value)}
              className="rounded border border-line bg-bg px-2 py-1.5 text-xs" aria-label="股票池">
              <option value="hs300">HS300</option>
              <option value="a500">中证A500（2024-09-23起）</option>
              <option value="zz1000">ZZ1000</option>
              <option value="all">全市场</option>
            </select>
          </label>
        </div>
        {cap && (
          <div className="rounded border border-line bg-panel2/50 px-3 py-2 text-xs leading-relaxed text-muted">
            当前 <span className="text-ink">{cap.data_source}</span> 数据源可生成{' '}
            <span className="text-ink">{cap.n_generatable}</span> 个字段:{' '}
            <span className="font-mono">{cap.generatable.join(' · ')}</span>
            <div className="mt-1">能力合同指纹 <span className="font-mono">{cap.hash}</span>（提示词与编译预检同源）</div>
            {genFamily === 'fundamental' && (
              <div className="mt-1">
                本轮将强制生成 fundamental 族：表达式必须至少引用一个基本面字段。
                {cap.data_source === 'static' && ' 注意：静态财务历史含重述偏差，结果按 provisional 研究证据处理。'}
                {cap.data_source === 'csmar' && !cap.csmar_installed && (
                  <span className="text-bad"> CSMAR 数据未安装，暂不能生成可运行的 CSMAR 基本面候选。</span>
                )}
                {!cap.generatable.some((f) => ['roe', 'pe_ttm', 'pb', 'ps', 'gross_margin', 'net_profit', 'bps'].includes(f)) && (
                  <span className="text-bad"> 当前数据源无基本面字段，生成将被能力合同拒绝，请切换数据源。</span>
                )}
              </div>
            )}
          </div>
        )}
        {!settings?.has_key && (
          <p className="text-xs leading-relaxed text-muted">
            未配置 API Key 时本面板不可用 —— 离线候选生成与回测不受影响。
          </p>
        )}
        {status === 'running' && <Spinner text="LLM 正在检索知识库并提出假设(含原理闸门校验, 约 10-40s)…" />}
        {status === 'failed' && (
          <div className="rounded border border-bad/30 bg-bad/5 px-4 py-3 text-sm text-bad">
            {err}
          </div>
        )}

        {status === 'done' && run && (
          <div className="space-y-3 rounded-lg border border-line bg-panel2/40 p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-semibold">{run.factor.name}</span>
              <StatusBadge status={run.status} kind={run.kind} />
            </div>
            <p className="text-xs leading-relaxed text-muted">
              {run.factor.hypothesis}（机制: {run.factor.mechanism || '—'}）
              {run.factor.economic_rationale && ` — ${run.factor.economic_rationale}`}
            </p>
            <div>
              <EvidenceGradeBadge grade={run.factor.evidence_grade} />
            </div>
            {/* 检索线索；是否构成文献证据由 evidence_grade 与确证合同判定 */}
            {run.factor.kb_docs && run.factor.kb_docs.length > 0 && (
              <p className="text-[11px] leading-relaxed text-warn">下列内容是检索线索，不等同于已核验原文引用，也不会单独提升证据等级。</p>
            )}
            <SourceLinks sources={run.factor.kb_docs} />
            {/* 生成代码(可编辑) */}
            <div>
              <div className="mb-1 text-xs font-medium text-muted">AI 生成的因子代码（可直接修改）</div>
              <textarea
                value={code}
                onChange={(e) => setCode(e.target.value)}
                rows={3}
                spellCheck={false}
                className="w-full rounded border border-line bg-bg px-3 py-2 font-mono text-sm text-brand/90 focus:border-brand"
                aria-label="AI 生成的因子代码"
              />
              <div className="mt-2 flex flex-wrap gap-2">
                <Btn variant="primary" onClick={() => runEdited('prescreen')} disabled={!code.trim()}>
                  <Play size={13} /> 修改后运行预筛/回测
                </Btn>
                <Btn onClick={() => runEdited('confirm')} disabled={!code.trim()}>
                  修改后运行严格确认
                </Btn>
              </div>
            </div>
            {/* 三维原理讲解(数学/经济/金融) */}
            {(() => {
              const ex = run.factor.explain as
                { math?: string; econ?: string; finance?: string; source?: string } | undefined
              return ex?.math ? <PrincipleExplainCards explain={ex} /> : null
            })()}

            {/* 生成留痕 */}
            <pre className="overflow-x-auto whitespace-pre-wrap rounded border border-line bg-bg p-3 font-mono text-[11px] leading-relaxed text-muted">
              {run.stdout}
            </pre>
            {principle && (
              <p className="text-xs text-muted">
                原理闸门: 机制 <span className="text-ink">{String(principle.mechanism || '—')}</span>
                ｜ 对齐度 <span className="text-ink">{String(principle.alignment ?? '—')}</span>
                ｜ 数学合理性 <span className="text-ink">{String(principle.math_sanity ?? '—')}</span>
                {principle.critic_used ? '' : '（离线轨: 仅数学检查）'}
              </p>
            )}
          </div>
        )}
      </div>
    </Panel>
  )
}
