const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('wizzaHost',{
  addEventListener:(name,fn)=>{
    if(name==='message') ipcRenderer.on('state',(_event,data)=>fn({data}));
    if(name==='styles') ipcRenderer.on('styles',()=>fn());
  },
  postMessage:msg=>ipcRenderer.send('control',msg),
  theme:dark=>ipcRenderer.send('theme',!!dark)
});