export type WorkspacePulse = {
  tasks:{id:string;status:string;revision:string}[]
  chats:{id:string;status:string;revision:string}[]
}
type Listener=(pulse:WorkspacePulse)=>void
const listeners=new Set<Listener>()
let source:EventSource|null=null
let connected=false
export function streamConnected(){return connected}
export function subscribeWorkspace(listener:Listener){
  listeners.add(listener)
  if(!source && typeof EventSource==='function'){
    source=new EventSource('/api/workspace/events')
    source.onopen=()=>{connected=true}
    source.onerror=()=>{connected=false}
    source.addEventListener('snapshot',event=>{
      try{
        const pulse=JSON.parse((event as MessageEvent).data) as WorkspacePulse
        if(!Array.isArray(pulse.tasks)||!Array.isArray(pulse.chats))return
        for(const notify of listeners)notify(pulse)
      }catch{/* A later authoritative snapshot can recover this connection. */}
    })
  }
  return ()=>{
    listeners.delete(listener)
    if(!listeners.size){source?.close();source=null;connected=false}
  }
}
