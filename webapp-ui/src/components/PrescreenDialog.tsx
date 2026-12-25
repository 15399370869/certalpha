import { useEffect, useRef, useState } from 'react'
import { FlaskConical, X } from 'lucide-react'
import type { ChatMessage, ChatWorkflowState, PrescreenForm } from '../lib/api'
import { ChatWorkflow } from './ChatWorkflow'
import { Btn } from './ui'
import { indexNotice, useIndexCatalog } from '../lib/indexCatalog'

const lowVol = 'rank(-ts_std(close/delay(close,1)-1, 20))'
const compact = (s: string) => s.replace(/\s/g, '')
const isLowVol = (s: string) => compact(s) === compact(lowVol)

export function initialPrescreen(expression: string, name: string, mechanism: string, family: string,
                                 messages: ChatMessage[]): PrescreenForm {
  const formula = expression.trim() || lowVol
  const low = isLowVol(formula)
  const user = messages.filter(m => m.role === 'user').map(m => m.text)
  // Only reuse user instructions in the current candidate discussion.
  const index = user.findLastIndex(text => compact(text).includes(compact(formula)))
  const context = index < 0 ? [] : user.slice(Math.max(0, index - 1)).reverse()
  const named = context.map(t => t.match(/(?:命名为|名称[：:])\s*([^\s，。；,]{1,60})/)?.[1]).find(Boolean)
  const extra = context.find(t => /分组数量|成本假设/.test(t))
  const smooth = context.find(t => /平滑/.test(t))
  return {
    expression: formula, name: name || named || (low ? '20日低波动率' : '对话因子'),
    family: low && !mechanism && (!family || family === 'reversal') ? 'lowvol' : family || 'price_volume',
    hypothesis: mechanism || (low ? '过去20个交易日收益波动率较低的股票，预期后续收益较高。' : '检验按指定方向选股后，高分组的未来收益是否高于低分组。'),
    universe: 'zz1000', start_date: '2012-01-01', end_date: '2024-12-31',
    direction: low ? -1 : 1, rebalance_days: 5, signal_update_days: 1,
    smoothing_window: smooth && !/不做|不平滑|无平滑/.test(smooth) ? 5 : 1,
    top_n: 30, comparison: extra?.match(/(?:分组数量|成本假设)[^\n]*/)?.[0].slice(0, 400) ?? '',
  }
}

const control = 'mt-1.5 block w-full min-w-0 rounded-md border border-line bg-bg px-3 py-2 text-sm text-ink focus:border-brand'
const label = 'block min-w-0 text-xs text-muted'

export function PrescreenDialog({ initial, review, busy, error, close, submit, approve, edit }: {
  initial: PrescreenForm; review?: ChatWorkflowState; busy: boolean; error: string
  close: () => void; submit: (form: PrescreenForm) => void; approve: () => void; edit: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [form, set] = useState(initial)
  const { indices, catalogError } = useIndexCatalog()
  const domestic = indices.filter(x => x.currency !== 'USD')
  const selected = domestic.find(x => x.id === form.universe)
  const historical = form.end_date > '2023-08-31' || !['zz1000','hs300','all'].includes(form.universe)
  const [confirmed, confirm] = useState(false)
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    return () => el.close()
  }, [])
  useEffect(() => { ref.current?.scrollTo(0, 0) }, [review])
  const low = isLowVol(form.expression)
  const periods = [
    ['rebalance_days', '调仓间隔（交易日）', 252],
    ['signal_update_days', '信号更新间隔（交易日）', 252],
    ['smoothing_window', '均线平滑天数（1 为关闭）', 252],
    ['top_n', '等权持股数量', 100],
  ] as const
  return <dialog ref={ref} aria-labelledby="prescreen-title" onCancel={e => { e.preventDefault(); if (!busy) close() }}
    className="m-auto max-h-[90dvh] w-[min(42rem,94vw)] overflow-y-auto rounded-xl border border-line bg-panel p-0 text-ink shadow-xl backdrop:bg-black/45">
    <header className="sticky top-0 z-10 flex items-center gap-2 border-b border-line bg-panel px-5 py-3">
      <FlaskConical size={17} className="text-brand" />
      <h2 id="prescreen-title" className="flex-1 font-semibold">{review ? '核对并批准预筛计划' : '制定预筛计划'}</h2>
      <button type="button" disabled={busy} onClick={close} aria-label="关闭计划" className="p-1"><X size={18}/></button>
    </header>
    {review ? <div className="space-y-3 p-5 [&_.max-h-80]:max-h-none">
      <p className="text-sm">已保存 v{review.version}，尚未执行。请核对以下服务端记录。</p>
      <ChatWorkflow state={review} busy={busy} actionBusy={busy} onContinue={() => {}}
        onAction={action => { if (action === 'approve') approve(); if (action === 'revise') edit() }} />
      {error && <p role="alert" className="text-sm text-bad">{error}</p>}
    </div> :
    <form onSubmit={e => { e.preventDefault(); if (!busy && (!low || confirmed)) submit(form) }}>
      <div className="space-y-4 px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className={label}>因子名称<input required maxLength={60} className={control} value={form.name} onChange={e => set({...form,name:e.target.value})}/></label>
          <label className={label}>股票池 · CSMAR<select className={control} value={form.universe} onChange={e => set({...form,universe:e.target.value})}>
            {!domestic.length && <option value="zz1000" disabled>{catalogError || '正在加载十指数…'}</option>}
            {domestic.map(x => <option key={x.id} value={x.id}>{x.name} · {x.code}</option>)}
            <option value="all">全市场</option>
          </select></label>
        </div>
        <label className={label}>表达式<textarea rows={2} required maxLength={8000} className={control+' font-mono'} value={form.expression}
          onChange={e => {set({...form,expression:e.target.value}); confirm(false)}}/></label>
        <label className={label}>研究假设<input required maxLength={200} className={control} value={form.hypothesis} onChange={e => set({...form,hypothesis:e.target.value})}/></label>
        <div>
          <p className="mb-2 text-xs text-muted">{low ? '公式已对波动率取负，请确认买入方向。' : '按原公式分数确定买入方向'}</p>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">{[1,-1].map(sign =>
            <label key={sign} className="flex cursor-pointer items-center gap-2 rounded-md border border-line px-3 py-2 text-sm has-checked:border-brand has-checked:bg-brand/5">
              <input type="radio" required name="direction" checked={(!low || confirmed) && form.direction===sign}
                onChange={() => {set({...form,direction:sign}); confirm(true)}}/>
              {sign===1 ? '+1 高分买入' : '−1 低分买入'}{low && (sign===1 ? ' · 买低波' : ' · 买高波')}
            </label>)}</div>
          {low && <p className="mt-1 text-xs leading-5 text-muted">原填 −1 会买入高波动股票。保留低波假设请选择 +1。</p>}
        </div>
        <div>
          <div className="grid grid-cols-2 gap-3">
            <label className={label}>申请开始日<input type="date" required className={control} value={form.start_date} onChange={e => set({...form,start_date:e.target.value})}/></label>
            <label className={label}>申请结束日<input type="date" required className={control} value={form.end_date} onChange={e => set({...form,end_date:e.target.value})}/></label>
          </div>
          {historical && <div className="mt-2 space-y-1 text-xs leading-5 text-muted" role="status">
            {selected && <p>{indexNotice(selected,form.start_date,form.end_date)}</p>}
            {selected && form.start_date < selected.start && <p>保留申请起点，计算从可用成分首日开始，指标还需预热。</p>}
            <p>按申请结束日计算。结果仅供历史研究，不进入待确认队列。</p>
          </div>}
          {catalogError && <p role="alert" className="text-sm text-bad">{catalogError}</p>}
        </div>
        <fieldset className="grid grid-cols-2 gap-3">
          <legend className="mb-2 text-sm font-medium">交易设计</legend>
          {periods.map(([key,title,max]) => <label key={key} className={label}>{title}
            <input type="number" min={1} max={max} required className={control} value={form[key] || ''}
              onChange={e => set({...form,[key]:Number(e.target.value)})}/></label>)}
        </fieldset>
        <div className="space-y-1 rounded-lg bg-bg px-3 py-2 text-xs leading-5 text-muted">
          <strong className="text-ink">验证口径与基准</strong>
          <p>次日开盘至第 5 日收盘，检查 RankIC、ICIR、覆盖率、换手与 5 组等权分层。组合按注册协议扣费，调仓按交易日间隔计算。</p>
          <p>交付内容包含一次预筛回执、分层诊断及可用的组合与基准证据。</p>
          <p>{form.universe==='all' ? '全市场无默认指数。' : selected && '历史成分和指数行情齐备时，对照'+selected.name+'指数。'}</p>
        </div>
        <label className={label}>补充对照（仅记录，本次不执行）<textarea rows={2} maxLength={400} className={control}
          placeholder="可记录其他分组、费率、市值加权或波动率结构比对照" value={form.comparison} onChange={e => set({...form,comparison:e.target.value})}/></label>
      </div>
      <footer className="sticky bottom-0 border-t border-line bg-panel px-5 py-3">
        {error && <p role="alert" className="mb-2 text-sm text-bad">{error}</p>}
        <div className="flex items-center justify-end gap-3">
          <Btn disabled={busy} onClick={close}>取消</Btn>
          <button className="rounded-md bg-action px-4 py-2 text-sm font-medium text-white disabled:opacity-50" type="submit" disabled={busy || (!selected && form.universe!=='all')}>{busy ? '提交中…' : '提交计划并核对'}</button>
        </div>
      </footer>
    </form>}
  </dialog>
}
