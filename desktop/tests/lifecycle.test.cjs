const test=require('node:test')
const assert=require('node:assert/strict')
const vm=require('node:vm')
const fs=require('node:fs')
const path=require('node:path')
const crypto=require('node:crypto')
const code=fs.readFileSync(path.join(__dirname,'../main.cjs'),'utf8')
async function boot({own=false,busy=false,foreign=false}={}){
  const root=path.resolve(__dirname,'../..')
  const projectId=crypto.createHash('sha256').update(root.replaceAll('\\','/').toLowerCase()).digest('hex')
  const calls=[],events={};let first=true,quit=0,destroyed=0,ready
  const child={pid:12345,exitCode:null,once(){}}
  const app={setPath(){},requestSingleInstanceLock:()=>true,on(name,fn){events[name]=fn},quit(){quit++},whenReady:()=>({then(fn){ready=fn()}}),getVersion:()=> 'fixture'}
  class Window{
    constructor(){this.webContents={setWindowOpenHandler(){},on(){}}}
    once(){} on(name,fn){events['window:'+name]=fn}
    async loadFile(){} async loadURL(url){calls.push({loadURL:url})}
    destroy(){destroyed++} isMinimized(){return false} show(){} focus(){}
  }
  const sandbox={__dirname:path.resolve(__dirname,'..'),process:{env:{}},setTimeout,URL,
    AbortSignal,fetch:async(url,options)=>{
      calls.push({url,options})
      if(own&&first){first=false;throw Object.assign(new Error('refused'),{cause:{code:'ECONNREFUSED'}})}
      return {ok:true,json:async()=>({service:'certalpha-workspace',project_id:foreign?'other':projectId,busy})}
    },require(name){
      if(name==='electron')return {app,BrowserWindow:Window,Menu:{setApplicationMenu(){},buildFromTemplate:x=>x},shell:{},dialog:{showMessageBox:async()=>({response:1})}}
      if(name==='node:fs')return {mkdirSync(){},existsSync:()=>true,openSync:()=>42,closeSync(){}}
      if(name==='node:child_process')return {spawn:(...args)=>{calls.push({spawn:args});return child}}
      return require(name)
    }}
  vm.runInNewContext(code,sandbox);await ready
  return {calls,events,get quit(){return quit},get destroyed(){return destroyed}}
}
test('attaching to an existing matching backend never stops it',async()=>{
 const app=await boot();assert.equal(app.calls.filter(x=>x.spawn).length,0)
 app.events['window:close']({preventDefault(){}})
 await new Promise(r=>setImmediate(r))
 assert.equal(app.calls.filter(x=>x.url?.endsWith('/stop')).length,0);assert.equal(app.destroyed,1)
})
test('foreign project identity refuses connection without spawning Python',async()=>{
 const app=await boot({foreign:true});assert.equal(app.calls.filter(x=>x.spawn).length,0)
 assert.equal(app.calls.filter(x=>x.loadURL).length,0);assert.equal(app.quit,1)
})
test('owned idle backend is stopped using a private ownership capability',async()=>{
 const app=await boot({own:true});const spawn=app.calls.find(x=>x.spawn).spawn
 assert.equal(spawn[2].windowsHide,true)
 const capability=spawn[2].env.CERTALPHA_DESKTOP_TOKEN;assert.equal(capability.length,64)
 app.events['window:close']({preventDefault(){}});await new Promise(r=>setImmediate(r))
 const stop=app.calls.find(x=>x.url?.endsWith('/stop'))
 assert.equal(stop.options.headers['X-CertAlpha-Desktop'],capability);assert.equal(app.destroyed,1)
})
test('closing a busy owned workspace preserves its background work',async()=>{
 const app=await boot({own:true,busy:true});app.events['window:close']({preventDefault(){}})
 await new Promise(r=>setImmediate(r))
 assert.equal(app.calls.filter(x=>x.url?.endsWith('/stop')).length,0)
 assert.equal(app.calls.filter(x=>x.spawn?.[0]==='taskkill').length,0);assert.equal(app.destroyed,1)
})
