'use strict';
const {app,BrowserWindow,ipcMain,dialog,net,session,shell}=require('electron');
const fs=require('node:fs'), path=require('node:path'), readline=require('node:readline');
const {spawn}=require('node:child_process');
const base='http://127.0.0.1:8090/', desk=path.resolve(__dirname,'..'), root=path.resolve(desk,'..');
const qa=process.argv.includes('--check-ui'),dev=qa||process.argv.includes('--dev');
const profile=qa?'FrameTest':dev?'ElectronPreview':'Electron';
app.setPath('userData',path.join(app.getPath('appData'),'Wizza',profile));
app.setAppUserModelId('Wizza.Desktop.'+profile);
const title=dev?'Wizza Dev Preview · Electron':'Wizza Desktop';
let win,host,info,exiting=false,requested=false,watcher;
const overlay=dark=>({color:dark?'#101010':'#efefef',symbolColor:dark?'#dedede':'#212121',height:32});
function front(){
  if(win){if(win.isMinimized())win.restore();win.show();win.focus();}
}
if(!app.requestSingleInstanceLock()){app.quit();}
else {
  app.on('second-instance',front);
  app.whenReady().then(open).catch(fail);
}
function fail(e){
  if(qa)require('./test.cjs').fail(e);
  else dialog.showErrorBox(title,String(e.message||e));
  host?.stdin.end();app.exit(1);
}
const assets=new Map([['/',path.join(root,'web/index.html')]]);
for(const name of ['app.js','scene.js','attachments.js','chat-render.js','styles.css','inter-latin.woff2','wizza.svg','favicon.svg','flux.png','ascii_art.js'])
  assets.set('/wizza-assets/'+name,path.join(root,'web',name));
for(const name of ['desktop.js','desktop.css']) assets.set('/'+name,path.join(desk,name));
for(const name of ['frame.js','frame.css'])assets.set('/'+name,path.join(__dirname,name));
const mime={'.js':'application/javascript','.css':'text/css','.html':'text/html','.woff2':'font/woff2','.svg':'image/svg+xml','.png':'image/png'};
function substitute(src,word,withText){
  if(!src.includes(word))throw Error('Incompatible Wizza Studio adapter: '+word);
  return src.replace(word,()=>withText);
}
function readAsset(route,file){
  if(route==='/')return fs.readFileSync(file,'utf8').replace('</head>',
    '<link rel="stylesheet" href="/desktop.css"><link rel="stylesheet" href="/frame.css"><script defer src="/desktop.js"></script><script defer src="/frame.js"></script></head>');
  if(route==='/desktop.js')return substitute(fs.readFileSync(file,'utf8'),'window.chrome.webview','window.wizzaHost');
  if(route==='/wizza-assets/attachments.js')return substitute(fs.readFileSync(file,'utf8'),'async function add(selection) {',
    'async function add(selection) { if(local() && !await window.desktopFiles(selection)) return;');
  if(route!=='/wizza-assets/app.js')return fs.readFileSync(file);
  let text=fs.readFileSync(file,'utf8').replace('Chats saved in this browser','Chats saved in Wizza Desktop');
  text=substitute(text,'const files = attachments.take();',
    'if (isLocalWizzaBase(state.settings.baseUrl) && !window.desktopGate(overrideText,sendPrompt)) return; const files = attachments.take();');
  return substitute(text,'initLayerMatrix();',fs.readFileSync(path.join(__dirname,'adapter.js'),'utf8')+'\ninitLayerMatrix();');
}
async function serve(request){
  const u=new URL(request.url);
  if(u.origin===base.slice(0,-1)){
    const f=assets.get(u.pathname);
    if(f){
      try{return new Response(readAsset(u.pathname,f),{headers:{'Content-Type':mime[path.extname(f)],'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});}
      catch(e){return new Response(e.message,{status:500});}
    }
    if(info?.status!=='online')return Response.json({error:'Engine offline'},{status:503});
  }
  return net.fetch(request,{bypassCustomProtocolHandlers:true});
}
function controller(){
  const env={...process.env,PYTHONUTF8:'1',WIZZA_COLOR:'0'};
  delete env.PYTHONHOME;delete env.PYTHONPATH;
  const k=Object.keys(env).find(v=>v.toLowerCase()==='path')||'Path';
  env[k]=path.join(root,'bin')+';'+env[k];
  host=spawn(path.join(root,'python/python.exe'),['-B','-u','-X','utf8',path.join(desk,'host.py')],{cwd:root,env,windowsHide:true});
  host.on('error',fail);
  host.stdin.on('error',e=>{if(!exiting)console.error(e.message);});
  host.stderr.on('data',buf=>fs.appendFile(path.join(root,'logs/desktop-electron.log'),buf,()=>{}));
  readline.createInterface({input:host.stdout}).on('line',line=>{
    let next;
    try{next=JSON.parse(line);}catch{return;}
    if(!Array.isArray(next.models))return;
    // For UI-only tests, expose model choices without taking ownership of a live engine.
    if(qa&&!process.argv.includes('--chat-check')&&next.status==='online'){
      next.status='offline';next.live='';next.owned=false;
    }
    info=next;requested=false;
    if(!exiting&&!win.isDestroyed())win.webContents.send('state',info);
  });
  host.on('exit',()=>{if(!exiting)fail(new Error('Controller stopped. Check logs/desktop-electron.log.'));});
}
function enableReload(){
  const files=[...assets.values(),path.join(__dirname,'adapter.js')];
  const stamp=f=>fs.statSync(f,{throwIfNoEntry:false})?.mtimeMs;
  const stamps=new Map(files.map(f=>[f,stamp(f)]));
  let pending=false,checking=false;
  watcher=setInterval(async()=>{
    if(checking||exiting||win.webContents.isLoading())return;
    checking=true;
    try{
      let css=false;
      for(const f of files){
        const t=stamp(f);
        if(!t||t===stamps.get(f))continue;
        stamps.set(f,t);
        if(f.endsWith('.css'))css=true;else pending=true;
      }
      if(css)win.webContents.send('styles');
      if(pending && await win.webContents.executeJavaScript("!window.wizzaUI?.streaming()&&!document.querySelector('#chatInput')?.value&&!document.querySelector('#fileTray')?.childElementCount&&!document.querySelector('dialog[open],:popover-open,#deskPower:disabled:not([data-state=external])')")){
        pending=false;win.webContents.reloadIgnoringCache();
      }
    }catch(e){if(!exiting)console.error(e.message);}finally{checking=false;}
  },500);
}
async function open(){
  session.defaultSession.protocol.handle('http',serve);
  session.defaultSession.setPermissionRequestHandler((_w,p,done)=>done(p==='clipboard-sanitized-write'));
  win=new BrowserWindow({width:1360,height:900,minWidth:800,minHeight:570,show:false,title,
    icon:path.join(desk,'build/Wizza.ico'),backgroundColor:'#101010',titleBarStyle:'hidden',titleBarOverlay:overlay(true),
    webPreferences:{preload:path.join(__dirname,'preload.cjs'),sandbox:true,nodeIntegration:false,contextIsolation:true,devTools:dev}});
  win.setMenu(null);
  win.on('page-title-updated',e=>e.preventDefault());
  win.webContents.on('will-navigate',(e,url)=>{if(url!==base)e.preventDefault();});
  win.webContents.setWindowOpenHandler(({url})=>{
    if(!qa && /^https?:\/\//i.test(url))shell.openExternal(url);
    return {action:'deny'};
  });
  win.webContents.on('before-input-event',(e,key)=>{
    if(dev&&key.type==='keyDown'&&key.key==='F12'){e.preventDefault();win.webContents.toggleDevTools();}
    if(dev&&key.type==='keyDown'&&key.key==='F5'){e.preventDefault();win.webContents.reloadIgnoringCache();}
  });
  function trusted(e){return e.senderFrame===win.webContents.mainFrame && e.senderFrame.url===base;}
  const {adapters,gateway}=require('./lan.cjs');
  const {clipboard,safeStorage}=require('electron');
  const keyFile=path.join(app.getPath('userData'),'lan-key.bin');
  const interfaces=qa?()=>[{name:'Ethernet',ip:'127.0.0.1'},{name:'Wi-Fi',ip:'127.0.0.2'},{name:'Virtual Ethernet (Development)',ip:'127.0.0.3'}]:adapters;
  let server=null,sharing=false;
  function stopSharing(){
    server?.close();
    server?.closeAllConnections();
    server=null;
  }
  function lanState(error=''){
    const active=server?.address();
    return {addresses:interfaces(),url:active?'http://'+active.address+':'+active.port+'/v1':'',
      saved:fs.existsSync(keyFile),error};
  }
  ipcMain.handle('lan',async(e,action,ip,input)=>{
    if(!trusted(e)||exiting)return;
    if(sharing)return lanState('Please wait for the current change.');
    sharing=true;
    try{
      if(action==='stop')stopSharing();
      if(action==='copyKey'||action==='start'){
        const key=input||(await safeStorage.decryptStringAsync(fs.readFileSync(keyFile))).result;
        if(typeof key!=='string'||!/^[!-~]{24,256}$/.test(key))return lanState('Use 24–256 printable ASCII characters without spaces.');
        if(action==='copyKey')clipboard.writeText(key);
        else{
          if(server||!interfaces().some(x=>x.ip===ip))return lanState('Choose an available private IPv4 address.');
          const encrypted=input?await safeStorage.encryptStringAsync(key):null;
          if(exiting)return;
          const next=gateway(key,()=>info?.status==='online');
          server=next;
          await new Promise((resolve,reject)=>{
            next.once('error',reject);
            next.listen(qa?0:8091,ip,resolve);
          });
          if(encrypted)fs.writeFileSync(keyFile,encrypted);
        }
      }
      return lanState();
    }catch(err){
      if(action==='start')stopSharing();
      return lanState(err.code==='EADDRINUSE'?'Port 8091 is busy.': 'Unable to use this address or saved key. Generate a new key and retry.');
    }finally{sharing=false;}
  });
  ipcMain.on('theme',(e,dark)=>{if(trusted(e))win.setTitleBarOverlay(overlay(!!dark));});
  ipcMain.on('control',(e,msg)=>{
    if(!trusted(e)||!['init','scan','select','start','stop'].includes(msg?.action))return;
    if(qa&&!['init','scan'].includes(msg.action)&&!process.argv.includes('--chat-check')){
      // Keep preview tests local to the QA renderer even if another instance is serving.
      if(msg.action==='select'&&info?.models[msg.index]?.key===msg.key){
        info={...info,mode:msg.mode,index:msg.index};
        win.webContents.send('state',info);
      }
      return;
    }
    const line=JSON.stringify(msg);
    if(line.length>2048||exiting)return;
    if(msg.action==='start')requested=true;
    host.stdin.write(line+'\n');
  });
  win.on('close',e=>{
    if(!qa&&!exiting && (info?.owned||requested) && dialog.showMessageBoxSync(win,{type:'question',title,message:'Close Wizza and stop this engine?',detail:'Active requests to this engine will end.',buttons:['Keep open','Close'],defaultId:0,cancelId:0})!==1){e.preventDefault();return;}
    stopSharing();exiting=true;clearInterval(watcher);host?.stdin.end();
  });
  if(qa)win.webContents.on('console-message',details=>{
    if(details.level==='error')console.error(details.message,details.sourceId,details.lineNumber);
  });
  controller();
  await win.loadURL(base);
  if(dev&&!qa)enableReload();
  if(qa)await require('./test.cjs').run(win);
  else front();
}
