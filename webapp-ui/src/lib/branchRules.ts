import type { BranchRule } from './api'

const labels = {rankic:'RankIC', icir:'ICIR', turnover:'日均单边换手'}
const ops = {gt:'>', ge:'≥', lt:'<', le:'≤'}
export const ruleText = (r:BranchRule) => labels[r.metric] + ' 差值 ' + ops[r.op] + ' ' + r.threshold
export function rankicPlan(cap:string) {
  const criteria:BranchRule[]=[{metric:'rankic',op:'gt',threshold:0}]
  if(cap.trim()) {
    const threshold=Number(cap)/100
    if(!Number.isFinite(threshold) || threshold<0) throw new Error('换手增幅上限须为非负数（百分点）')
    criteria.push({metric:'turnover',op:'le',threshold})
  }
  return {criteria,expected_metric:criteria.map(ruleText).join('；'),falsifier:'对应差值未满足登记判据即否证该项预期。'}
}
