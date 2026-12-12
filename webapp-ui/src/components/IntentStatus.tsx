import { useEffect, useState } from 'react'
import { api, type IntentProbe, type RunRecord, type FactorReview } from '../lib/api'

export function useIntentCheck(factor: Record<string, unknown> | null) {
  const key = factor ? JSON.stringify(factor) : ''
  const [state, setState] = useState<{key: string; value?: IntentProbe; error?: string}>()
  useEffect(() => {
    if (!key) return
    let active = true
    const timer = window.setTimeout(() => api.intentCheck(JSON.parse(key))
      .then(value => { if (active) setState({key, value}) })
      .catch(e => { if (active) setState({key, error: String(e.message || e)}) }), 200)
    return () => {active = false; window.clearTimeout(timer)}
  }, [key])
  return state?.key === key ? state : undefined
}

export function IntentStatus({check,run}:{check:ReturnType<typeof useIntentCheck>;run?:RunRecord|null}) {
  const p=check?.value
  const backtest=!run || run.kind==='ai_generate' ? '未运行' : run.demo ? '演示记录' :
    ['queued','running'].includes(run.status) ? '进行中' :
    run.evaluated === false || ['not_evaluated','failed','cancelled','timeout'].includes(run.status) ? '未完成评价' :
    run.status==='rejected' ? '未通过' : run.status==='success' ? '通过' : '无可核实结果'
  const labels:Record<string,string>={pass:'通过',fail:'不符合',unverified:'未能验证',not_applicable:'未检验此机制',unchecked:'未检查'}
  return <section aria-label="因子验证状态" aria-live="polite" className="my-2 space-y-1 rounded border border-line p-3 text-xs">
    <div className="flex flex-wrap gap-x-4 gap-y-1">
      <span>公式语法 · {p ? labels[p.syntax] : check?.error ? '核验失败' : '检查中'}</span>
      <span>因子方向 · {p ? labels[p.direction] : '待检查'}</span>
      <span>回测结果 · {backtest}</span>
      <span>独立验证 · {run?.factor.evidence_grade?.basis?.independent_validation === true ? '已有独立验证记录' : '未取得独立验证记录'}</span>
    </div>
    {p && <><p>{p.reason}</p>{p.price_windows.length>0 && <p>价格回看窗口 · 公式 {p.price_windows.join('、') || '未识别'} 日；要求 {p.expected_windows.join('、') || '未指定'}{p.expected_windows.length > 0 && ' 日'}</p>}
      {p.probes.map(t=><p key={t.scenario}>{t.scenario}对照 · 上涨股 {Number(t.up.toPrecision(5))} 分，下跌股 {Number(t.down.toPrecision(5))} 分</p>)}</>}
    {check?.key && p?.allowed && <ReviewRequest key={check.key} input={check.key}/>}
    {check?.error && <p role="alert">{check.error}</p>}
  </section>
}

function ReviewRequest({input}:{input:string}){
  const [review,setReview]=useState<FactorReview>()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const request=async()=>{
    if(busy)return
    setBusy(true)
    setError('')
    try {setReview(await api.independentReview(JSON.parse(input)))}
    catch(e){setError(e instanceof Error ? e.message : '评审请求失败')}
    finally{setBusy(false)}
  }
  return <div className="mt-2 border-t border-line pt-2">
    <button type="button" className="text-brand font-semibold" disabled={busy||!!review} onClick={request}>
      {busy?'正在独立评审…':review?'已完成独立评审':'请求独立评审'}
    </button>
    <span className="ml-2 text-muted">调用已配置模型，仅提供建议，不执行预筛</span>
    {error && <p role="alert" className="mt-2 text-bad">{error}</p>}
    {review && <div className="space-y-2 break-words">
      {review.findings.map((f,i)=><div key={i} className="mt-2">
        <p>{i+1}. {f.risk}</p><p className="text-muted">核查方法 · {f.test}</p>
        <small>依据 · {f.evidence}</small>
      </div>)}
      <details className="break-all"><summary>{review.model} · 评审记录</summary>
        任务 {review.taskId}<br/>输入指纹 {review.inputHash}
      </details>
    </div>}
  </div>
}
