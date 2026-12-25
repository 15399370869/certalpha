export type Bar = {date:string;open:number;high:number;low:number;close:number;volume:number}
export function splitAnnualBars(rows:Bar[], day?:string){
  for(let i=0;i<rows.length;i++){
    const b=rows[i]
    if ((i>0 && rows[i-1].date>=b.date) || ![b.open,b.high,b.low,b.close,b.volume].every(Number.isFinite) ||
      b.low<=0 || b.volume<0 || b.high<Math.max(b.open,b.close) || b.low>Math.min(b.open,b.close))
      throw Error('选区存在重复日期、无效价格或成交量，本次不计算')
  }
  const groups=day?[['披露前',rows.filter(x=>x.date<day)],['披露当日',rows.filter(x=>x.date===day)],['披露后',rows.filter(x=>x.date>day)]] as const:[['所选区间',rows]] as const
  return groups.flatMap(([label,bars])=>{
    if(!bars.length)return []
    const first=bars[0],last=bars[bars.length-1],volume=bars.reduce((a,b)=>a+b.volume,0)
    return [{label,first,last,count:bars.length,volume,average:volume/bars.length,change:100*(last.close/first.open-1)}]
  })
}
