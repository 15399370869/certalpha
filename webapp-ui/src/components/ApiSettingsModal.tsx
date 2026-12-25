import { GenerationModelSelect } from './GenerationModelSelect'
import { refreshGenerationModels } from '../lib/generationModels'
import { afterCommit } from '../lib/afterCommit'
// API 设置页 — Hermes ModelsPage 风格: 多 Provider 注册表(可命名接入任意 OpenAI 兼容端点)
// Provider 卡片: 名称/端点/模型/key尾号 + 激活/测试/删除; 底部新建表单
import { Bot, Check, KeyRound, Loader2, Pencil, PlugZap, Plus, RefreshCw, ShieldAlert, Trash2, X } from 'lucide-react'
import { useLayoutEffect, useEffect, useRef, useState } from 'react'
import type { LlmConnectionTest, LlmSettings, ProviderRow } from '../lib/api'
import { api, type WorkspaceBuild } from '../lib/api'
import { Btn, Panel, PanelHead } from '../components/ui'

interface FormState {
  name: string
  base_url: string
  api_key: string
  model: string
  temperature: string
  models: string
  remember_key: boolean
}

const EMPTY_FORM: FormState = { name: '', base_url: '', api_key: '', model: '', temperature: '0.7', models: '', remember_key: false }

export function ApiSettingsModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [providers, setProviders] = useState<ProviderRow[]>([])
  const [s, setS] = useState<LlmSettings | null>(null)
  const [form, setForm] = useState<FormState>(EMPTY_FORM)
  const [editing, setEditing] = useState('')       // 正在编辑的 provider 名; '' = 新建
  const [saved, setSaved] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState('')             // 忙的 provider 名(激活/删除/测试中)
  const [testModel, setTestModel] = useState('')
  const [test, setTest] = useState<LlmConnectionTest | null>(null)
  const [showBoundary, setShowBoundary] = useState(false)

  const [baseline,setBaseline]=useState(EMPTY_FORM)
  const dirty=JSON.stringify(form)!==JSON.stringify(baseline)
  const closeRef=useRef(()=>{})
  const requestClose=()=>{
    if(busy)return
    if(dirty&&!window.confirm('有未保存的设置，确认放弃编辑并关闭？'))return
    setForm(EMPTY_FORM);setBaseline(EMPTY_FORM);setEditing('');onClose()
  }
  useLayoutEffect(()=>{closeRef.current=requestClose})
  useEffect(()=>{
    if(!open||(!dirty&&!busy))return
    const warn=(event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue=''}
    const leave=(event:Event)=>{
      if(busy || (dirty&&!window.confirm('有未保存的设置，确认放弃编辑并离开？'))){event.preventDefault();return}
      setForm(EMPTY_FORM);setBaseline(EMPTY_FORM);setEditing('');onClose()
    }
    window.addEventListener('beforeunload',warn)
    window.addEventListener('certalpha:navigate',leave)
    return()=>{
      window.removeEventListener('beforeunload',warn)
      window.removeEventListener('certalpha:navigate',leave)
    }
  },[open,dirty,busy,onClose])

  const load = async () => {
    const [rows, settings] = await Promise.all([api.providers(), api.llmSettings()])
    setProviders(rows.providers)
    setS(settings)
    setTestModel('')
  }

  useEffect(() => afterCommit(() => {
    if (!open) return
    setTest(null); setSaved(''); setErr('')
    load().catch((e) => setErr(`加载设置失败：${String(e.message ?? e)}`))
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') closeRef.current() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }), [open]) // eslint-disable-line react-hooks/exhaustive-deps

  const fillForm = (p: ProviderRow) => {
    if(dirty&&!window.confirm('放弃当前未保存的设置并编辑所选渠道？'))return
    setEditing(p.name)
    const loaded={
      name: p.name, base_url: p.base_url, api_key: '', model: p.model,
      temperature: p.temperature != null ? String(p.temperature) : '0.7',
      models: (p.models ?? []).join(', '),
      remember_key: Boolean(p.remember_key),
    }
    setBaseline(loaded);setForm(loaded)
    setErr(''); setSaved(''); setTest(null)
  }

  const fillSufe = () => {
    if(dirty&&!window.confirm('放弃当前未保存的设置并载入预设？'))return
    const existing = providers.find((p) => p.base_url.startsWith('https://newapi.sufe.edu.cn/'))
    setEditing(existing?.name ?? '')
    setForm({ ...EMPTY_FORM, name: existing?.name ?? '财大',
      base_url: 'https://newapi.sufe.edu.cn/v1', model: existing?.model || 'deepseek-v4.1-flash',
      temperature: existing?.temperature != null ? String(existing.temperature) : EMPTY_FORM.temperature,
      models: [...new Set([...(existing?.models || []), 'deepseek-v4.1-flash'])].join(', '),
      remember_key: Boolean(existing?.remember_key) })
    setErr(''); setSaved(''); setTest(null)
  }

  const saveProvider = async (activate: boolean) => {
    setErr(''); setSaved(''); setTest(null)
    if (!form.name.trim()) { setErr('请填写 provider 名称'); return }
    if (!form.base_url.trim()) { setErr('请填写 Base URL'); return }
    if (!form.model.trim()) { setErr('请填写默认模型'); return }
    const temperature = Number(form.temperature)
    if (!form.temperature.trim() || !Number.isFinite(temperature) || temperature < 0 || temperature > 2) {
      setErr('温度须为 0 至 2 之间的数字'); return
    }
    setBusy('__save__')
    try {
      await api.providerUpsert({
        name: form.name.trim(), base_url: form.base_url.trim(),
        model: form.model.trim(), temperature,
        models: form.models.split(',').map((x) => x.trim()).filter(Boolean),
        api_key: form.api_key,               // 非空才覆盖旧 key; 后端字段名保持一致
        remember_key: form.remember_key,
        activate,
      })
      refreshGenerationModels()
      setSaved(`${activate ? '已保存并激活' : '已保存'}「${form.name.trim()}」；尚未验证连接`)
      setForm(EMPTY_FORM); setBaseline(EMPTY_FORM); setEditing('')
      await load()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally { setBusy('') }
  }

  const activateProvider = async (name: string) => {
    setBusy(name); setErr(''); setTest(null); setSaved('')
    try {
      await api.providerActivate(name)
      refreshGenerationModels()
      setSaved(`已激活「${name}」；请测试连接确认模型可用`)
      await load()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally { setBusy('') }
  }

  const deleteProvider = async (name: string) => {
    if (!window.confirm(`删除 provider「${name}」？其配置、进程内密钥和已保存的本机凭据将被移除。`)) return
    setBusy(name); setTest(null); setErr(''); setSaved('')
    try {
      await api.providerDelete(name)
      refreshGenerationModels()
      setSaved(`已删除「${name}」`)
      await load()
    } catch (e) {
      setErr(String((e as Error).message ?? e))
    } finally { setBusy('') }
  }

  const testConnection = async () => {
    if (!s || busy) return
    setBusy('__test__'); setTest(null); setErr(''); setSaved('')
    try {
      const result = await api.llmTest({ provider: s.provider, endpoint: s.endpoint, model: s.model }, testModel || undefined)
      setTest(result.ok && (result.check !== 'chat_completion' || result.model !== (testModel || s.model))
        ? { ok: false, error: '服务器仍运行旧版测试接口；请重启工作台服务后再验证真实对话。' }
        : result)
    } catch (e) {
      setTest({ ok: false, error: String((e as Error).message ?? e) })
    } finally { setBusy('') }
  }

  // Some gateways accept model IDs omitted by /models. Keep local additions visible.
  const discovered = test?.ok ? [...new Set([
    ...(s?.model ? [s.model] : []), ...(test.models ?? []), ...(s?.models ?? []),
  ])] : []
  const locallyAdded = discovered.filter((m) => !test?.models?.includes(m))

  if (!open) return null
  return (
    <div className="api-settings fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/60 p-2 sm:p-6"
      role="dialog" aria-modal="true" aria-label="API 设置"
      onClick={(e) => { if (e.target === e.currentTarget) requestClose() }}>
      <div className="min-w-0 w-full max-w-4xl space-y-5">
      <BuildStatus />
      {/* 头部 + Provider 卡片列表 */}
      <Panel>
        <PanelHead
          title="API 设置"
          sub={s?.mode ?? '当前为离线模式，未配置 API Key'}
          right={
            <div className="flex items-center gap-2">
              <KeyRound size={15} className="text-muted" aria-hidden />
              <button type="button" onClick={requestClose}
                className="inline-flex items-center gap-1 rounded border border-line bg-panel2 px-2 py-1 text-xs text-muted transition-colors hover:border-bad/50 hover:text-bad"
                aria-label="关闭设置">
                <X size={13} /> 关闭
              </button>
            </div>
          }
        />
        <div className="space-y-3 px-5 py-4">
          {providers.length === 0 && (
            <div className="rounded border border-dashed border-line bg-panel2/40 px-4 py-6 text-center text-xs text-muted">
              尚未接入任何 Provider — 在下方表单填写「名称 + Base URL + API Key + 模型」即可接入任意 OpenAI 兼容端点（可命名多个，随时切换）。
            </div>
          )}
          {providers.map((p) => (
            <div key={p.name}
              className={`flex flex-wrap items-center gap-x-4 gap-y-2 rounded border px-4 py-3 ${
                p.active ? 'border-ok/40 bg-ok/5' : 'border-line bg-panel2/40'}`}>
              <div className="flex min-w-[180px] flex-1 flex-col">
                <div className="flex items-center gap-2">
                  <span className="font-medium text-ink">{p.name}</span>
                  {p.active
                    ? <span className="inline-flex items-center gap-1 rounded border border-ok/40 bg-ok/10 px-1.5 py-0.5 text-[10px] text-ok"><Check size={9} /> 当前</span>
                    : <span className="rounded border border-line bg-bg px-1.5 py-0.5 text-[10px] text-muted">未激活</span>}
                </div>
                <span className="mt-0.5 truncate font-mono text-[11px] text-muted" title={p.base_url}>
                  {p.base_url} · {p.model || '未设默认模型'}
                </span>
                <span className="mt-0.5 text-[11px] text-muted">
                  {p.has_key ? `API Key 已配置（…${p.key_tail}）` : '未配置 API Key'}
                  {p.remember_key && <span className="ml-2 text-muted">本机已记住 · 重启自动恢复</span>}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <Btn variant={p.active ? 'ghost' : 'primary'}
                  disabled={p.active || busy !== ''}
                  onClick={() => activateProvider(p.name)}>
                  {busy === p.name ? <Loader2 size={13} className="animate-spin" /> : <Check size={13} />}
                  {p.active ? '使用中' : '激活'}
                </Btn>
                <Btn variant="ghost"  disabled={busy !== ''} onClick={() => fillForm(p)}>
                  <Pencil size={13} /> 编辑
                </Btn>
                <Btn variant="ghost"  disabled={busy !== ''} onClick={() => deleteProvider(p.name)}>
                  <Trash2 size={13} /> 删除
                </Btn>
              </div>
            </div>
          ))}

          {/* 新建/编辑表单 */}
          <div className="rounded border border-line bg-panel2/40 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-sm font-medium text-ink">
                {editing ? <Pencil size={14} className="text-brand" /> : <Plus size={14} className="text-brand" />}
                {editing ? `编辑「${editing}」` : '接入新 Provider（可命名）'}
              </span>
              <button type="button" onClick={fillSufe} disabled={busy !== ''}
                className="text-xs text-brand hover:underline disabled:opacity-50">填入财大 NewAPI</button>
              {editing && (
                <button type="button" onClick={() => { if(dirty&&!window.confirm('确认放弃当前编辑？'))return;setEditing(''); setForm(EMPTY_FORM); setBaseline(EMPTY_FORM); setErr('') }}
                  disabled={busy !== ''}
                  className="text-xs text-muted hover:text-bad">取消编辑</button>
              )}
            </div>
            <fieldset disabled={busy !== ''} className="grid min-w-0 gap-3 grid-cols-1 md:grid-cols-2">
              <Field label="名称（自定义标识, 如 校内接口）">
                <input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })}
                  disabled={!!editing}
                  className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm"
                  placeholder="my-provider" />
              </Field>
              <Field label="Base URL（粘贴完整 /chat/completions 地址也会自动修正）">
                <input value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })}
                  className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm"
                  placeholder="https://api.b.ai/v1" />
              </Field>
              <Field label="API Key（留空则保留原 key）">
                <input type="password" value={form.api_key} onChange={(e) => setForm({ ...form, api_key: e.target.value })}
                  className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm"
                  placeholder="sk-…" autoComplete="off" />
              </Field>
              <div className="grid grid-cols-[minmax(0,1fr)_5rem] gap-3">
                <Field label="默认模型">
                  <input value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })}
                    className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm"
                    placeholder="输入默认模型 ID" />
                </Field>
                <Field label="温度 (0–2)">
                  <input value={form.temperature} onChange={(e) => setForm({ ...form, temperature: e.target.value })}
                    className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm" />
                </Field>
              </div>
              <Field fullWidth label="可选模型（用英文逗号分隔）">
                <input value={form.models} onChange={(e) => setForm({ ...form, models: e.target.value })}
                  className="w-full rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-sm"
                  placeholder="输入可选模型 ID，用英文逗号分隔" />
              </Field>
              <label className="flex items-start gap-2 text-sm text-muted col-span-full">
                <input type="checkbox" checked={form.remember_key}
                  onChange={(e) => setForm({ ...form, remember_key: e.target.checked })}
                  className="mt-1 accent-brand" />
                <span>在本机记住密钥（Windows 凭据管理器）
                  <span className="mt-1 block text-xs">当前 Windows 用户下重启自动恢复；取消勾选并保存可移除已保存凭据。项目文件不保存密钥。</span>
                </span>
              </label>
              <div className="flex flex-wrap items-center gap-3 col-span-full">
                <Btn variant="primary" disabled={busy !== ''} onClick={() => saveProvider(false)}>
                  {editing ? '保存修改' : '保存'}
                </Btn>
                <Btn variant="primary" disabled={busy !== ''} onClick={() => saveProvider(true)}>
                  保存并激活
                </Btn>
                <GenerationModelSelect label="测试模型" value={testModel} onChange={m => { setTestModel(m); setTest(null) }} disabled={!!busy || !s?.has_key}/>
                <Btn onClick={testConnection} disabled={busy !== '' || !s?.has_key}>
                  {busy === '__test__'
                    ? <Loader2 size={13} className="animate-spin" />
                    : <PlugZap size={13} />} 测试当前连接
                </Btn>
                {saved && <span role="status" className="break-words text-xs text-muted">{saved}</span>}
                {err && <span role="alert" className="break-words text-xs text-bad">{err}</span>}
              </div>
            </fieldset>
            <p className="mt-3 break-words text-xs leading-relaxed text-muted">
              测试对象为 {s?.provider || '未激活'} · {testModel || s?.model || '未设模型'}。单独选择测试模型不会修改默认配置。
            </p>
          </div>

          {/* 测试结果 + 发现的模型 */}
          <div className="flex flex-col gap-3">
            <div role="status" aria-live="polite" className={`break-words rounded border px-4 py-3 text-xs leading-relaxed ${
              test == null ? 'border-line bg-panel2/40 text-muted'
              : test.ok ? 'border-ok/30 bg-ok/5 text-ok'
              : 'border-bad/30 bg-bad/5 text-bad'
            }`}>
              {test == null && (
                <>{busy === '__test__' ? '正在用所选模型验证真实对话，请稍候…'
                  : '保存只更新配置。测试会发起一次小型流式对话（可能消耗少量额度），收到完整回复才通过；不会自动换模型。模型列表发现是附加检查。'}</>
              )}
              {test != null && test.ok && (
                <>
                  <span className="inline-flex items-center gap-1.5">
                    <Check size={13} className="shrink-0" /> 真实对话已验证 · {test.provider} · {test.model}
                  </span>
                  <div className="mt-1">{test.transport === 'sse' ? 'SSE 流式回复' : 'JSON 完整回复（上游未使用流式返回）'}
                    {' · '}{test.chat_latency_ms ?? test.latency_ms}ms · {discovered.length} 个可选模型
                    （接口列出 {test.models_count ?? 0} 个{locallyAdded.length > 0 ? `，本地补充 ${locallyAdded.length} 个` : ''}）</div>
                  <div className="mt-1 break-all">接口返回型号 · {test.returned_model || '未提供'}</div>
                  {test.returned_model && test.returned_model !== test.model &&
                    <div className="text-warn">返回型号和请求不同，请核对服务商的模型映射。</div>}
                  <div className="mt-1 break-all">{test.endpoint} · {test.checked_at}</div>
                  {test.models_warning && <div className="mt-1 text-muted">对话可用，但模型列表获取失败：{test.models_warning}</div>}
                </>
              )}
              {test != null && !test.ok && (
                <span className="inline-flex items-center gap-1.5">
                  <ShieldAlert size={13} className="shrink-0" /> {test.stale ? '测试结果已过期' : '对话验证失败'}: {test.error}
                </span>
              )}
            </div>
            {discovered.length > 0 && (
              <div className="rounded border border-line bg-panel2/40 p-3">
                <div className="mb-2 flex items-center justify-between text-xs text-muted">
                  <span className="min-w-0 flex-1">可选模型（含本地补充；点击填入表单，保存后生效；未逐个验证）</span>
                  <button type="button" disabled={busy !== ''} onClick={testConnection}
                    className="inline-flex shrink-0 items-center gap-1 text-brand hover:underline">
                    <RefreshCw size={11} /> 重新测试
                  </button>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {discovered.map((m) => (
                    <button key={m} type="button"
                      disabled={busy !== ''}
                      onClick={() => setForm((f) => ({ ...f, model: m }))}
                      className={`inline-flex items-center gap-1 rounded border px-2 py-1 font-mono text-[11px] transition-colors ${
                        m === form.model ? 'border-ok/50 bg-ok/10 text-ok' : 'border-line bg-bg text-muted hover:border-brand-dim hover:text-brand'
                      }`}>
                      {m === form.model && <Check size={10} />} {m}
                      {locallyAdded.includes(m) && <span className="text-[10px]">（本地补充）</span>}
                    </button>
                  ))}
                </div>
              </div>
            )}
            <ul className="space-y-1.5 rounded border border-line bg-panel2/40 p-3 text-xs leading-relaxed text-muted">
              <li>· Provider 名称/端点/模型保存在本地注册表（<span className="font-mono">certalpha_runs/workspace/providers.json</span>），重启后自动恢复上次激活项。</li>
              <li>· API Key 默认仅保存在当前进程。选择「在本机记住」后由 Windows 凭据管理器保存，重启自动恢复；端点变更会解除原凭据绑定。BAI 环境密钥仅用于 BAI provider。</li>
              <li>· Key 不写入运行历史、报告与 trial ledger。</li>
              <li>· 未配置 Key 时，离线因子生成与回测完全可用。</li>
              <li>· 真实调用失败显式报错，绝不静默回退为"成功"。</li>
            </ul>
          </div>
        </div>
      </Panel>

      {/* AI 对话入口提示 */}
      <Panel>
        <PanelHead title="生效范围" sub="配置如何作用到各功能" />
        <div className="grid gap-3 px-5 py-4 text-xs leading-relaxed text-muted md:grid-cols-3">
          <div className="rounded border border-line bg-panel2/40 p-3">
            <div className="mb-1 inline-flex items-center gap-1.5 font-medium text-ink">
              <Bot size={13} className="text-brand" /> AI 对话
            </div>
            在对话页选择本轮模型，或跟随默认。切换会保留历史，失败时只重试原模型。
          </div>
          <div className="rounded border border-line bg-panel2/40 p-3">
            <div className="mb-1 inline-flex items-center gap-1.5 font-medium text-ink">
              <Bot size={13} className="text-brand" /> AI 生成因子
            </div>
            生成因子和选择父因子时可以单独选择模型。其他任务仍使用各自的设置。
          </div>
          <div className="rounded border border-line bg-panel2/40 p-3">
            <div className="mb-1 inline-flex items-center gap-1.5 font-medium text-ink">
              <Bot size={13} className="text-brand" /> 模型留痕
            </div>
            新任务记录所选模型。已登记的研究沿用原模型，修改默认设置不会改写历史。
          </div>
        </div>
      </Panel>

      {/* 研究边界与风险披露(折叠保留) */}
      <Panel className="border-warn/25">
        <PanelHead
          title="研究边界与风险披露"
          sub="默认折叠 — 展开查看治理控制与诚实声明"
          right={
            <Btn onClick={() => setShowBoundary((v) => !v)}>
              {showBoundary ? '收起' : '展开'}
            </Btn>
          }
        />
        {showBoundary && (
          <div className="space-y-2.5 px-5 py-4 text-sm leading-relaxed">
            <div className="flex flex-wrap gap-2 text-xs">
              {['NO AUTO-FILL CITATIONS', 'RAG FAIL-CLOSED', 'MODEL VERSION LOGGED', 'PROTOCOL SEALED'].map((t) => (
                <span key={t} className="rounded border border-ok/40 px-2 py-0.5 font-mono text-ok">{t}</span>
              ))}
            </div>
            <p className="flex items-start gap-2 text-xs">
              <ShieldAlert size={14} className="mt-0.5 shrink-0 text-warn" aria-hidden />
              <span><span className="font-mono text-warn">snapshot_padded</span>
                ：当前股票池为单期快照，不等同于完整历史 PIT 成分，存在幸存者偏差——所有结论以此为限。</span>
            </p>
            <p className="flex items-start gap-2 text-xs">
              <ShieldAlert size={14} className="mt-0.5 shrink-0 text-warn" aria-hidden />
              <span><span className="font-mono text-warn">next_open</span>
                ：正式研究使用下一交易日开盘执行口径，杜绝"当日收盘算信号当日收盘成交"的泄漏。</span>
            </p>
            <p className="flex items-start gap-2 text-xs">
              <ShieldAlert size={14} className="mt-0.5 shrink-0 text-bad" aria-hidden />
              <span><span className="font-medium text-bad">不构成投资建议</span>
                ：历史回测不代表未来收益，系统不会自动下单。通过验证仅表示"证据链完整"。</span>
            </p>
          </div>
        )}
      </Panel>
      </div>
    </div>
  )
}

function Field({ label, children, fullWidth }: { label: string; children: React.ReactNode; fullWidth?: boolean }) {
  return (
    <label className={fullWidth ? 'block col-span-full' : 'block'}>
      <span className="mb-1 block text-xs text-muted">{label}</span>
      {children}
    </label>
  )
}

function BuildStatus(){
  const [build,setBuild]=useState<WorkspaceBuild|null>()
  useEffect(()=>{
    let active=true
    api.workspaceBuild().then(r=>{if(active)setBuild(r.build??null)}).catch(()=>{if(active)setBuild(null)})
    return ()=>{active=false}
  },[])
  if(!build)return <p className="rounded-lg bg-panel px-3 py-2 text-xs text-muted">{build===null?'运行版本待核实':'正在读取版本…'}</p>
  const fields: Record<string, string> = {commit:'提交',branch:'分支',source_sha256:'源码',frontend_sha256:'前端',index_sha256:'页面入口',dirty:'工作区状态',built_at:'构建时间',build_provenance:'构建记录',startup:'启动记录',manifest_sha256:'构建清单'}
  const issues: Record<string,string> = {
    dirty:'源码有未提交修改',git_unknown:'无法读取 Git 信息',manifest_missing:'缺少构建清单',
    manifest_invalid:'构建清单无效',identity_mismatch:'当前文件与构建记录不符',
    frontend_missing:'前端入口或脚本缺失',runtime_drift:'启动后文件已变化',startup_unverified:'启动时未通过版本核验',
  }
  const kinds = {added:'新增',removed:'删除',modified:'修改'}
  const status = build.runtime_match === false ? '运行版本与当前文件不一致'
    : build.verified && build.runtime_match ? '已核对运行版本'
    : build.dirty ? '工作区有未提交修改' : !build.build_provenance ? '缺少有效构建记录' : '版本未核实'
  return <details className="rounded-lg border border-line bg-panel p-3 text-xs break-all">
    <summary className="cursor-pointer">启动版本 · {build.commit?.slice(0,10)??'未知'} · {status}</summary>
    <div className="mt-2 space-y-1 text-muted">
      {!!build.changed?.length && <p>与启动时不同的项目包括 {build.changed.map(key=>fields[key]??key).join('、')}</p>}
      {!!build.issues?.length && <p>待核对 · {build.issues.map(k=>issues[k]??k).join('、')}</p>}
      {!!build.changed_files?.length && <details>
        <summary className="cursor-pointer">启动后变动的文件（显示 {build.changed_files.length} / {build.changed_file_count}）</summary>
        <ul>{build.changed_files.map(item=><li key={item.file}>{kinds[item.kind]} · <code>{item.file}</code></li>)}</ul>
      </details>}
      <p>分支 {build.branch??'未知'} · 目标 {build.expected_commit??'无构建清单'}</p>
      <p>启动时工作区 {build.dirty===null?'未知':build.dirty?'有未提交修改':'干净'}</p>
      <p>源码 {build.source_sha256}</p><p>前端 {build.frontend_sha256??'缺少构建'}</p>
      <p>构建 {build.built_at??'未知'} · 启动 {build.started_at}</p>
    </div>
  </details>
}
