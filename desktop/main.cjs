const {app,BrowserWindow,dialog,Menu,shell}=require('electron')
const fs=require('node:fs')
const path=require('node:path')
const crypto=require('node:crypto')
const {spawn}=require('node:child_process')
const root=path.resolve(__dirname,'..')
const runtime=path.join(root,'certalpha_runs','desktop')
const origin='http://127.0.0.1:8600'
const projectId=crypto.createHash('sha256').update(root.replaceAll('\\','/').toLowerCase()).digest('hex')
const token=crypto.randomBytes(32).toString('hex')
let child=null
let window=null
let quitting=false
let closing=false
fs.mkdirSync(runtime,{recursive:true})
app.setPath('userData',path.join(runtime,'profile'))

async function health(){
  const response=await fetch(origin+'/api/workspace/health',{signal:AbortSignal.timeout(2000)})
  if(!response.ok)throw new Error('端口已占用，请先重启更新后的 CertAlpha 工作台服务。')
  const result=await response.json()
  if(result.service!=='certalpha-workspace'||result.project_id!==projectId)
    throw new Error('端口上运行的服务属于其他项目。')
  return result
}
async function backend(){
  try{return await health()}catch(error){
    if(!error.cause || !['ECONNREFUSED','UND_ERR_CONNECT_TIMEOUT'].includes(error.cause.code))throw error
  }
  const python=path.join(root,'.venv','Scripts','python.exe')
  if(!fs.existsSync(python))throw new Error('项目 Python 环境缺失，请恢复 .venv 后重试。')
  const output=fs.openSync(path.join(runtime,'backend.log'),'a')
  child=spawn(python,['-u','scripts/workspace_server.py','--port','8600'],{
    cwd:root,windowsHide:true,stdio:['ignore',output,output],
    env:{...process.env,CERTALPHA_DESKTOP_TOKEN:token},
  })
  fs.closeSync(output)
  let failure=null
  child.once('error',error=>{failure=error})
  for(let attempt=0;attempt<60;attempt++){
    if(failure)throw failure
    if(child.exitCode!==null)throw new Error('后端启动失败，请打开运行日志。')
    try{return await health()}catch(error){
      if(error.name!=='TimeoutError' && (!error.cause || !['ECONNREFUSED','UND_ERR_CONNECT_TIMEOUT'].includes(error.cause.code)))throw error
    }
    await new Promise(resolve=>setTimeout(resolve,1000))
  }
  throw new Error('后端启动超时，请检查 certalpha_runs/desktop/backend.log。')
}
async function close(){
  if(closing)return
  closing=true
  try{
    if(child){
      const status=await health()
      if(status.busy){
        const answer=await dialog.showMessageBox(window,{
          type:'question',buttons:['继续工作','关闭窗口并保留后台任务'],defaultId:0,cancelId:0,
          message:'仍有任务运行中',detail:'后台任务会继续执行，再次启动桌面工作台可重新连接。',
        })
        if(answer.response===0)return
      }else{
        const response=await fetch(origin+'/api/workspace/desktop/stop',{
          method:'POST',headers:{Origin:origin,'X-CertAlpha-Desktop':token},
          signal:AbortSignal.timeout(3000),
        })
        if(!response.ok)throw new Error('后端状态发生变化，请稍后再次关闭。')
      }
    }
    quitting=true
    window.destroy()
    app.quit()
  }catch(error){await dialog.showMessageBox(window,{type:'error',message:'暂时无法关闭工作台',detail:error.message})}
  finally{closing=false}
}
if(!app.requestSingleInstanceLock()){
  app.quit()
}else{
  app.on('second-instance',()=>{if(window){if(window.isMinimized())window.restore();window.show();window.focus()}})
  app.on('before-quit',event=>{if(!quitting&&window){event.preventDefault();void close()}})
  app.whenReady().then(async()=>{
    window=new BrowserWindow({width:1360,height:900,minWidth:390,minHeight:600,
      webPreferences:{nodeIntegration:false,contextIsolation:true,sandbox:true}})
    window.once('ready-to-show',()=>window.show())
    Menu.setApplicationMenu(Menu.buildFromTemplate([
      {label:'工作台',submenu:[
        {label:'打开运行日志目录',click:()=>shell.openPath(runtime)},
        {label:'关于 CertAlpha',click:()=>dialog.showMessageBox(window,{message:'CertAlpha 本地工作台',detail:'桌面壳 '+app.getVersion()+'，复用项目中的 Web 界面与 Python 环境。'})},
        {label:'退出',click:()=>void close()},
      ]},
      {label:'视图',submenu:[{role:'reload'},{role:'resetZoom'},{role:'zoomIn'},{role:'zoomOut'}]},
    ]))
    window.on('close',event=>{if(!quitting){event.preventDefault();void close()}})
    window.webContents.setWindowOpenHandler(({url})=>{
      if(/^https?:\/\//i.test(url))void shell.openExternal(url)
      return {action:'deny'}
    })
    window.webContents.on('will-navigate',(event,url)=>{if(new URL(url).origin!==origin)event.preventDefault()})
    await window.loadFile(path.join(__dirname,'loading.html'))
    try{await backend();await window.loadURL(origin+'/?page=home')}
    catch(error){
      await dialog.showMessageBox(window,{type:'error',message:'工作台启动失败',detail:error.message})
      quitting=true
      if(child?.pid)spawn('taskkill',['/PID',String(child.pid),'/T','/F'],{windowsHide:true,stdio:'ignore'})
      app.quit()
    }
  })
}
