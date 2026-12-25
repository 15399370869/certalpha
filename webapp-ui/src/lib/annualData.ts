export async function annualData(code:string,end:string,window=false,signal?:AbortSignal){
  const q=new URLSearchParams({code:code.split('.')[0],end,mode:window?'window':'evidence'})
  const r=await fetch('/api/workspace/market-tools/annual-chart?'+q,{signal})
  if(!r.ok){const d=await r.json().catch(()=>({}));throw Error(d.error||'年报服务暂不可用')}
  return r.json()
}
