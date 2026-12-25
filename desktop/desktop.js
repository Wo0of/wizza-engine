(() => {
  const $=id=>document.getElementById(id), bridge=window.chrome.webview;
  let info, current, mode, waiting=null, switching=null, sent=false;
  const post=(action,extras={})=>bridge.postMessage({action,...extras});
  function request(action){
    if(!current || sent)return;
    sent=true;
    localStorage.setItem('desktopChoice',JSON.stringify({key:current.key,mode}));
    const contextCap=action==='start'?window.wizzaUI.contextCap?.(current):undefined;
    post(action,{index:info.models.indexOf(current),key:current.key,mode,contextCap});
    draw();
  }
  function start(){
    if(!current) return $('library').showPopover();
    if(!window.wizzaUI.local()) window.wizzaUI.localBase();
    request('start');
  }
  const preparing=new Set();
  window.desktopFiles=async files=>{
    if(!files.some(f=>/^image\//i.test(f.type)||/\.(png|jpe?g|webp|gif|bmp|pdf|docx|pptx|xlsx)$/i.test(f.name)))return true;
    if(info?.status==='online')return true;
    if(!current||!['offline','loading'].includes(info.status)){
      window.wizzaUI.toast('Start a local model before attaching this file.');return false;
    }
    const session=window.wizzaUI.session();
    const done=new Promise(resolve=>preparing.add(resolve));
    if(info.status==='offline'&&!sent)start();
    const ok=await done;
    if(!ok || session!==window.wizzaUI.session() || !window.wizzaUI.local()){
      window.wizzaUI.toast('Please attach the file again when ready.');return false;
    }
    return true;
  };
  window.desktopGate=(override,send)=>{
    if(!info || sent || info.status!=='offline'){
      if(info?.status==='online'&&!sent)return true;
      window.wizzaUI.toast('Wait for the engine to be ready.');
      return false;
    }
    if(!$('chatInput').value.trim() && !override && !$('fileTray').childElementCount)return false;
    if(!current){$('library').showPopover();return false;}
    const originalFiles=Array.from($('fileTray').children);
    const session=window.wizzaUI.session(), input=$('chatInput').value;
    waiting=()=>{if(window.wizzaUI.local() && window.wizzaUI.session()===session && input===$('chatInput').value && originalFiles.length===$('fileTray').childElementCount && originalFiles.every(n=>n.parentNode===$('fileTray')))
      send(override);else window.wizzaUI.toast('Engine ready. Check your message and send again.');};
    start();return false;
  };
  const title=m=>m.label.replace('Qwen4-35B-A3B','Qwen4 35B A3B').replace('·  Q3_K_XL','·  '+(m.file.includes('UD-Q3_K_XL')?'UD-Q3_K_XL':'Q3_K_XL'))+(m.key.endsWith('iq4-xs-atomic')?' · Atomic':m.file.includes('trunk40')?' · Strata':'');
  function change(m,nextMode) {
    if(!info||sent||!['online','offline'].includes(info.status))return;
    if(info.status==='online'){
      if(!info.owned)return;
      if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation before changing models.');
      if(!confirm('Stop the running engine and start '+title(m)+' ('+nextMode+')?'))return;
      switching={key:m.key,mode:nextMode};sent=true;post('stop');
    }else{
      current=m; mode=nextMode;window.wizzaUI.localBase();request('select');
    }
    $('library').hidePopover();
  }
  function draw(){
    if(!info)return;
    const live=info.status==='online', external=live&&!info.owned;
    const busy=sent||!['online','offline'].includes(info.status);
    $('localName').textContent=current?title(current):info.live||'Choose a model';
    $('localName').title=current?.file||info.live||'Select a GGUF';
    $('deskPower').disabled=busy||external||(!current&&!live);
    $('deskPower').dataset.state=external?'external':live?'on':'off';
    $('powerText').textContent=sent?'Please wait…':external?'Connected':live?'Stop engine':
      ({loading:'Starting…',stopping:'Stopping…',busy:'Port busy'})[info.status]||'Start engine';
    $('deskPower').title=external?'Managed by another Wizza session':live?'Unload the model and release GPU memory':'Start on 127.0.0.1:8090';
    $('localInfo').textContent=external?'This engine is managed outside Wizza Desktop.':info.status==='loading'?
       (waiting?'Loading the model. Your message will send when ready.':'Loading the model and tuning for your hardware…'):
       info.status==='stopping'?'Releasing model memory…':info.error||'';
    $('desktopNotice').hidden=!$('localInfo').textContent;
    $('cancelQueue').hidden=!waiting;
    $('rescan').disabled=busy||live;
    $('modeLine').hidden=!current?.modes||external;
    $('localMode').value=mode;
    $('localMode').disabled=busy||external;
    $('listLocal').replaceChildren();
    for(const m of info.models){
      const b=document.createElement('button');
      b.disabled=external||busy;
      b.className='entry'; b.setAttribute('aria-pressed',String(current===m));
      const name=document.createElement('b'), size=document.createElement('small'), sub=document.createElement('span');
      name.textContent=title(m);size.textContent=m.size.toFixed(1)+' GiB';
      sub.textContent=m.file; b.title=m.file;
      b.append(name,size,sub);
      b.onclick=()=>{if(current===m){$('library').hidePopover();if(!window.wizzaUI.local())window.wizzaUI.localBase();}else change(m,'focus');};
      $('listLocal').append(b);
    }
    if(!info.models.length)$('listLocal').textContent='Add a GGUF to the models folder, then refresh.';
    document.body.classList.toggle('engineLive',live);
    window.wizzaUI.updateQuickSettings?.(current,info.status,external);
    document.dispatchEvent(new CustomEvent('wizza:about',{detail:{
      hardware:info.hardware, model:current, title:current && title(current), status:info.status, live:info.live, mode
    }}));
  }
  document.addEventListener('DOMContentLoaded',()=>{
    $('selectModel').insertAdjacentHTML('beforebegin',
      '<button id="localLibrary" popovertarget="library" title="Local models"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5"/></svg><span id="localName">Finding models…</span><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="m3 6 5 5 5-5"/></svg></button>'+
      '<div id="library" popover><div class="dpRow"><strong>Local models</strong><button id="rescan">Refresh</button></div><div id="listLocal"></div><label id="modeLine" class="dpRow">Engine mode<select id="localMode"><option value="focus">Focus</option><option value="lossless">Lossless</option><option value="turbo">Turbo</option><option value="hyper">Hyper</option></select></label></div>');
    $('options').insertAdjacentHTML('beforebegin','<button disabled id="deskPower"><svg viewBox="0 0 20 20" height="15" width="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 2v7M5.4 5.2a7 7 0 1 0 9.2 0"/></svg><span id="powerText">Checking…</span></button>');
    document.querySelector('.composer').insertAdjacentHTML('beforebegin','<div hidden id="desktopNotice" role="status"><span id="localInfo"></span><button id="cancelQueue" hidden>Cancel send</button></div>');
    $('cancelQueue').onclick=()=>{waiting=null;draw();};
    $('library').ontoggle=()=>{
      const rect=$('localLibrary').getBoundingClientRect();
      $('library').style.left=Math.max(10,Math.min(innerWidth-485,rect.left))+'px';
      $('library').style.top=rect.bottom+7+'px';
    };
    $('rescan').onclick=()=>post('scan');
    $('localMode').onchange=e=>{change(current,e.target.value);draw();};
    $('deskPower').onclick=()=>{
      if(info.status==='offline')start();
      else if(info.owned){
        if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation first.');
        if(!confirm('Stop the engine and unload the model? Active API requests will end.'))return;
        waiting=null; sent=true;post('stop');draw();
      }
    };
    bridge.addEventListener('message',async({data})=>{
      const prev=info?.status;
      info=data; sent=false; current=info.models[info.index];mode=info.mode;
      if(!prev && info.status==='offline'){
        let saved;
        try {saved=JSON.parse(localStorage.getItem('desktopChoice'));}catch{}
        const model=info.models.find(m=>m.key===saved?.key);
        if(model && (model!==current||saved.mode!==mode)){
          current=model;mode=saved.mode;request('select');return;
        }
      }
      if(info.status!=='loading'){
        for(const done of preparing)done(info.status==='online');
        preparing.clear();
      }
      if(info.error || info.status==='busy'){waiting=null;switching=null;}
      if(switching && info.status==='offline'){
        current=info.models.find(m=>m.key===switching.key);mode=switching.mode;switching=null;start();
      }
      draw();
      if(info.status==='online' && prev!=='online'){
        await window.wizzaUI.poll();
        if(info.status==='online'&&waiting){
          const send=waiting;waiting=null;draw();send();
        }
      }
    });
    post('init');
  });
})();