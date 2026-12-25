import type { FailureTrace } from '../lib/api'

const bytes = (n:number|null) => n == null ? '未取得' : n + ' 字节'

export function FailureTraceCard({trace:t}:{trace:FailureTrace}) {
  return <section aria-label="运行与预算核对" className="space-y-1 rounded border border-warn/50 bg-warn/5 p-3 text-sm">
    <h3 className="font-semibold">运行与预算核对</h3>
    <p>最后上报阶段 · {t.stage || '未上报'}　退出码 · {t.exit_code == null || t.exit_code===-1 ? '未取得' : t.exit_code}</p>
    <p>标准输出 · {bytes(t.stdout_bytes)}　错误日志 · {bytes(t.stderr_bytes)}</p>
    {t.stdout_bytes===0 && t.stderr_bytes===0 && <p>两个日志均为空，单凭最后阶段无法确定失败原因。</p>}
    <p>{t.budget==='reserved' ? '探索预算已占用 1 次' + (t.reservation_seq!=null ? '，登记序号 '+t.reservation_seq : '') : '探索预算占用情况待核对'}。
      {t.trial_id!=null ? '试验编号 '+t.trial_id : '未取得试验编号'}，{t.evaluated ? '已有评价记录' : '未形成评价'}。</p>
  </section>
}
