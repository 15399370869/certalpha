export type Width = '20'|'50'
export type Phase = 'dev'|'audit'
export type Counts = {n_pairs:number,n_scheduled:number}
export type Score = Counts & {rank_ic:number|null,root_net_delta?:number,parent_net_delta?:number,n_ic:number,
  status:'keep'|'discard'|'insufficient',reason:string}
type Match = Counts & {single?:number,blend?:number,change?:number,enough:boolean}
type Stage = {single:Record<Width,Score>,blend:Record<Width,Score>,matched:Record<Width,Match>}
type Code = {expression:string,condition:string,modifier?:string,curve:string}
type Item = {dev:Stage,audit?:Stage,ast:string,code:Code,parent:string}
type Review = {id:string,schema:string,tail:string,search:string[],audit:string[],rows:Record<string,Item>}
export type LayerResult = Review | {error:string} | null
export type StudyRef = {id:string,verified:boolean,contract_version?:string,generator?:string,search?:string[],audit_dates?:string[],layer_tail?:string,layers?:LayerResult,
  rows:{id:string,code?:Code,parent?:string,decision?:{status:string}}[],selected:Record<string,{candidate:string}>}

export const compareCode=(c:Code)=>JSON.stringify([c.expression,c.modifier,c.curve,c.condition])
const assetHashes:Record<string,string>=JSON.parse(import.meta.env.VITE_AR_LAYER_HASHES||'{}')
const downloads=new Map<string,Promise<Review>>()
// Support a running server predating the optional field, with pinned local review assets.
async function snapshot(hash:string){
  const response=await fetch('/assets/ar-layers-'+hash+'.json')
  if(!response.ok)throw Error('读取失败')
  const bytes=await response.arrayBuffer()
  const digest=await crypto.subtle.digest('SHA-256',bytes)
  if(Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('')!==hash)throw Error('摘要不符')
  return JSON.parse(new TextDecoder().decode(bytes)).data as Review
}
export async function loadLayers(s:StudyRef):Promise<LayerResult>{
  if(!s.verified)return null
  const invalid={error:'invalid_layer_evidence'}
  try{
    let data=s.layers
    const hash=assetHashes[s.id]
    if(data===undefined && hash){
      if(!downloads.has(hash))downloads.set(hash,snapshot(hash))
      data=await downloads.get(hash)
    }
    if(!data||'error' in data)return data||null
    if(data.id!==s.id||data.schema!=='certalpha.layers/v1'||(s.layer_tail&&s.layer_tail!==data.tail)
      ||data.search.join()!==s.search?.join()||data.audit.join()!==s.audit_dates?.join())return invalid
    const parents=new Map(s.rows.map(r=>[r.id,r.code]))
    const evaluated=s.rows.filter(r=>r.parent&&r.code&&r.decision&&r.decision.status!=='failed')
    if(evaluated.length!==Object.keys(data.rows).length)return invalid
    for(const r of evaluated){
      const item=data.rows[r.id]
      if(!item||item.parent!==r.parent||!parents.get(item.parent)||compareCode(item.code)!==compareCode(r.code!)
        ||!!item.audit!==(s.selected[r.id.split('/')[0]]?.candidate===r.id))return invalid
      for(const v of [item.dev,...(item.audit?[item.audit]:[])]){
        for(const k of ['20','50'] as const){
          if(!v.single[k]||!v.blend[k]||!v.matched[k])return invalid
        }
      }
    }
    return data
  }catch{downloads.delete(assetHashes[s.id]);return invalid}
}

