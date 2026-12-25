'use strict';
const {app}=require('electron'),fs=require('fs'),path=require('path');
const out=path.resolve(__dirname,'../build'), test=path.join(out,'frame-test.txt');
const note=s=>fs.appendFileSync(test,s+'\n');
exports.fail=e=>{note(String(e.stack||e));app.exit(1);};
exports.run=async win=>{
  fs.writeFileSync(test,'Wizza Electron '+process.versions.electron+'\n');
  win.webContents.setBackgroundThrottling(false);
  const pause=n=>new Promise(r=>setTimeout(r,n));
  const js=s=>win.webContents.executeJavaScript(s);
  const click=async i=>{await js("document.getElementById('"+i+"').click()");await pause(200);};
  // Hidden Windows renderers can defer transitions until the next screen capture.
  const settle=async()=>js("document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish())");
  async function check(expr){
    await settle();
    if(!await js(expr))throw Error('Failed '+expr);
    note('OK '+expr.slice(0,72));
  }
  async function shot(name){
    await settle();await win.webContents.capturePage();await pause(220);
    fs.writeFileSync(path.join(out,'frame-'+name+'.png'),(await win.webContents.capturePage()).toPNG());
  }
  async function until(expr,ms=16000){
    for(let t=0;t<ms;t+=250){if(await js(expr))return;await pause(250);}
    note(await js('document.body.innerText.slice(-750)'));
    throw Error(expr);
  }
  await until("document.querySelector('#listLocal')?.children.length>0");
  note(await js('document.body.innerText.slice(0,200).replaceAll("\\n"," ")'));
  await shot('home');
  await check("document.querySelector('#localLibrary') && document.querySelector('#windowBar')");
  await check("document.querySelector('#listLocal').children.length>0");
  await check("document.querySelector('main').getBoundingClientRect().top===32");
  await click('frameSidebar');await check("document.querySelector('#sidebar').inert");
  await click('frameSidebar');await check("!document.querySelector('#sidebar').inert");
  await click('options');
  await check("Math.abs(document.querySelector('#actions').getBoundingClientRect().top-document.querySelector('header').getBoundingClientRect().bottom)<1");
  await shot('actions');
  await click('options');
  await js("document.querySelector('[data-view=api]').click()");
  await check("document.querySelector('#view-api h1').textContent==='About'&&!document.querySelector('[id^=snip]')");
  const settlePage=()=>js("document.getAnimations().filter(a=>a.animationName==='page-in').forEach(a=>a.finish())");
  await settlePage();await shot('about');
  await check("['aboutGpu','aboutCpu','aboutRam','aboutVram','apiModelIdText','apiAnthropic'].every(id=>document.getElementById(id).textContent.length>1)");
  await click('frameBack');await check("window.wizzaUI.current().view==='chat'");
  await click('frameForward');await check("window.wizzaUI.current().view==='api'");
  await click('frameBack');
  await check("!document.querySelector('#frameContext')&&!document.getElementById('sessionSearch').getClientRects().length");
  await check("getComputedStyle(document.querySelector('#btnToggleTelemetry')).borderTopWidth==='1px'&&getComputedStyle(document.querySelector('#btnToggleTelemetry')).borderTopColor!=='rgba(0, 0, 0, 0)'");
  await check("document.querySelector('header').lastElementChild.id==='quickToggle'&&!document.querySelector('#quickToggle').textContent.trim()");
  await click('btnToggleTelemetry');await shot('telemetry');
  await check("!document.getElementById('telemetryRail').hidden&&!document.querySelector('dialog[open]')&&document.getElementById('quickPanel').offsetWidth>=260");
  await check("document.querySelector('#chatInput').getBoundingClientRect().right<document.querySelector('#telemetryRail').getBoundingClientRect().left");
  await click('quickToggle');
  await check("document.querySelector('#telemetryRail').hidden&&!document.querySelector('#settings').hidden");
  await click('device');
  await check("!document.querySelector('#telemetryRail').hidden&&document.querySelector('#settings').hidden");
  await click('btnToggleTelemetry');await pause(100);
  if(!process.argv.includes('--chat-check')){
    // Use a temporary chat only in the dedicated FrameTest profile.
    await js("document.getElementById('btnNewChat').click();const s=window.wizzaUI.session();s.messages=[{role:'user',content:'What is 17 times 23?',id:'qa-u'},{role:'assistant',content:'Plain text and HTML examples\\n\\n\x60\x60\x60plaintext\\nWelcome to Wizza\\n\x60\x60\x60\\n\\n\x60\x60\x60html\\n<main>Welcome to Wizza</main>\\n\x60\x60\x60',id:'qa-a',metrics:{tokens:3,tps:'34.2',totalMs:295,ttftMs:251,status:'complete'}}];window.wizzaUI.revise(s.messages[0],'What is 17 times 23? Reply with only the number.');");
    await until("document.querySelectorAll('.assistant .msg-actions button').length===4");
    await check("getComputedStyle(document.querySelector('.user .msg-body')).borderWidth==='0px'");
    const answer = [
      'For $ax^2 + bx + c = 0$ with \\(a \\ne 0\\), the two roots are',
      '\\[x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}\\]',
      'Substitute $a=1$, $b=-5$ and $c=6$.',
      '$$x=\\frac{5\\pm\\sqrt{25-24}}{2}=\\frac{5\\pm1}{2}$$',
      'So **the solutions** are $x=2$ and $x=3$.'
    ].join('\n\n');
    const original=await js("window.wizzaUI.session().messages[1].content");
    await js("window.wizzaUI.session().messages[1].content="+JSON.stringify(answer)+";window.wizzaUI.session().messages[1].think='Use $b^2-4ac$.';window.wizzaUI.revise(window.wizzaUI.session().messages[0],'Solve $x^2-5x+6=0$.')");
    await check("document.querySelectorAll('.assistant .msg-body .katex-display').length===2&&!!document.querySelector('.user .katex')&&!!document.querySelector('.think-body .katex')");
    await js("document.fonts.ready.then(()=>true)");
    await check("Array.from(document.fonts).some(f=>f.family.includes('KaTeX_Main')&&f.status==='loaded')");
    await shot('equations');
    await js("window.wizzaUI.session().messages[1].content="+JSON.stringify(original)+";delete window.wizzaUI.session().messages[1].think;window.wizzaUI.revise(window.wizzaUI.session().messages[0],'What is 17 times 23? Reply with only the number.');");
    const replyStats="Array.from(document.querySelectorAll('.assistant .msg-metrics span'),s=>s.textContent).join(' | ')";
    await check(replyStats+"==='295 ms | 34.2 token/s | 3 tokens'");
    await js("Object.assign(window.wizzaUI.session().messages[1].metrics,{totalMs:50100,tps:'202.5',tokens:3162});window.wizzaUI.revise(window.wizzaUI.session().messages[0],'Show a sample reply.');");
    await check(replyStats+"==='50.1s | 202.5 token/s | 3,162 tokens'");
    note('Footer fixture: '+await js(replyStats));
    await check("document.querySelectorAll('.assistant .code-block-wrap').length===2");
    await check("Array.from(document.querySelectorAll('.assistant .code-block-wrap,.assistant .code-block-bar,.assistant pre')).every(el=>getComputedStyle(el).borderWidth==='0px')");
    await check("getComputedStyle(document.querySelector('.assistant .msg-metrics span+span'),'::before').content==='none'");
    const widths=await js("['#messageList','.composer'].map(sel=>document.querySelector(sel).getBoundingClientRect().width)");
    note('Message and composer widths '+widths);
    if(widths[0]>=widths[1])throw Error('Message list too wide');
    const boxStyle="(()=>{const s=getComputedStyle(document.querySelector('.composer'));return [s.backgroundColor,s.borderWidth,s.boxShadow].join('|')})()";
    const normal=await js(boxStyle);
    if(!normal.endsWith('|0px|none'))throw Error('Composer stroke '+normal);
    // A hidden test window has no OS pointer. Force Chromium's hover state.
    const debug=win.webContents.debugger;
    debug.attach();
    try{
      await debug.sendCommand('DOM.enable');
      await debug.sendCommand('CSS.enable');
      const {root}=await debug.sendCommand('DOM.getDocument');
      const {nodeId}=await debug.sendCommand('DOM.querySelector',{nodeId:root.nodeId,selector:'.composer'});
      await debug.sendCommand('CSS.forcePseudoState',{nodeId,forcedPseudoClasses:['hover']});
      await pause(250);
      if(await js(boxStyle)!==normal)throw Error('Composer hover style changed');
      note('Composer hover PASS');
    }finally{debug.detach();}
    await js("document.querySelector('#chatInput').focus()");
    if(await js(boxStyle)!==normal)throw Error('Composer focus style changed');
    note('Composer '+normal);
    // Refresh the hidden window after closing the telemetry dialog.
    await win.webContents.capturePage();
    await shot('footer');
    const rect=await js("(()=>{const r=document.querySelector('.assistant .msg-foot').getBoundingClientRect();return {x:Math.round(r.left)-10,y:Math.round(r.top)-10,width:405,height:Math.ceil(r.height)+20}})()");
    fs.writeFileSync(path.join(out,'footer-preview.png'),(await win.webContents.capturePage(rect)).toPNG());
    await check("document.querySelector('#quickPanel').offsetWidth===0");
    await click('quickToggle');await pause(80);
    await check("document.querySelector('#quickPanel').offsetWidth>=260&&Math.abs(document.querySelector('#view-chat').getBoundingClientRect().right-document.querySelector('#quickPanel').getBoundingClientRect().left)<1&&document.querySelector('#quickPanel').getBoundingClientRect().top===document.querySelector('header').getBoundingClientRect().bottom");
    await check("!document.getElementById('animateLogo')&&!document.querySelector('#settings .settings-foot')");
    await check("document.querySelectorAll('#contextChoices button:enabled').length>1");
    if(await js("document.querySelector('#localName').textContent.includes('Qwen4 35B')")){
      await check("['512K','1M'].every(t=>Array.from(document.querySelectorAll('#contextChoices button:enabled')).some(b=>b.textContent===t))");
      await js("document.querySelector('#contextChoices button:last-child').click()");
      await check("document.querySelector('#contextChoices [aria-pressed=true]').value==='1048576'&&document.querySelector('#contextHint').textContent.includes('RAM')");
    }
    await js("document.querySelector('#contextChoices button[value=\"32768\"]').click()");
    await check("document.querySelector('#contextChoices [aria-pressed=true]').textContent==='32K'&&document.querySelector('#contextHint').textContent.includes('Next start')");
    await js("const temp=document.querySelector('#rngTemp');temp.value='0';temp.dispatchEvent(new Event('input'))");
    await check("document.querySelector('#rngTopP').disabled&&document.querySelector('#rngTopK').disabled");
    await js("const t=document.querySelector('#rngTemp');t.value='1';t.dispatchEvent(new Event('input'))");
    await js("const p=document.querySelector('#rngTopP');p.value='0.95';p.dispatchEvent(new Event('input'))");
    await click('cfgEffort');
    await js("document.querySelectorAll('#effortMenu button')[2].click()");
    await check("document.querySelector('#selThinking').value==='high'&&document.getElementById('reasonName').textContent==='High'");
    await js("document.querySelector('#extraSampling').open=true");
    await js("for(const [sel,val] of [['#cfgSeed',42],['#rngMaxTok',8192],['[name=min_p]',0.07],['[name=repetition_penalty]',1.03]]){const el=document.querySelector(sel);el.value=val;el.dispatchEvent(new Event('input'))}document.querySelector('#sysPresets [data-preset=coder]').click()");
    await pause(300);
    await check("document.querySelector('#cfgSystemPrompt').value.length>0&&window.wizzaUI.samplingValue('min_p')===0.07&&document.querySelector('#cfgSeed').value==='42'");
    await js("document.querySelector('#extraSampling').open=false");
    await win.webContents.capturePage();await shot('quick');
    await check("document.querySelector('#settingsBody').scrollWidth<=document.querySelector('#settingsBody').clientWidth");
    await js("document.querySelector('[data-tab=connect]').click()");
    await pause(180);
    await check("document.querySelector('#lanStatus').innerText==='Off'&&document.querySelector('#lanLive').hidden");
    await js("window.originalDark=document.documentElement.classList.contains('dark');document.documentElement.classList.add('dark')");
    await click('lanAddress');
    await check("document.querySelector('#lanNetworks').matches(':popover-open')&&document.querySelector('#lanNetworks').offsetWidth>180");
    const panelShot=async name=>{
      await shot(name);
      const region=await js("(()=>{const r=document.querySelector('#quickPanel').getBoundingClientRect();return {x:Math.floor(r.left),y:Math.floor(r.top),width:Math.floor(r.width),height:490}})()");
      fs.writeFileSync(path.join(out,name+'-detail.png'),(await win.webContents.capturePage(region)).toPNG());
    };
    await panelShot('network-dark');
    await js("document.documentElement.classList.remove('dark')");
    await panelShot('network-light');
    await js("document.documentElement.classList.toggle('dark',window.originalDark);document.querySelector('#lanNetworks button').click()");
    await check("!document.querySelector('#lanNetworks').matches(':popover-open')");
    await click('lanGenerate');
    await check("document.querySelector('#lanKey').value.length===67&&!document.querySelector('#lanCopyKey').disabled&&document.querySelector('#settingsBody').scrollWidth<=document.querySelector('#settingsBody').clientWidth");
    await click('lanToggle');
    await check("document.querySelector('#lanStatus').innerText.startsWith('On')&&!document.querySelector('#lanLive').hidden&&document.querySelector('#lanURL').value.startsWith('http://127.0.0.1:')&&document.querySelector('#lanKey').value===''");
    await shot('lan-active');
    await click('lanToggle');
    await check("document.querySelector('#lanLive').hidden&&!document.querySelector('#lanToggle').disabled");
    await click('lanToggle');
    await check("!document.querySelector('#lanLive').hidden");
    await click('lanToggle');
    await shot('lan');
    await check("!document.querySelector('#connect').hidden&&document.querySelector('#gen').hidden&&!document.querySelector('dialog[open]')");
    await js("document.querySelector('[data-tab=gen]').click()");
    await click('btnResetSampling');
    await check("document.querySelector('#valTemp').textContent==='Auto'&&window.wizzaUI.samplingValue('min_p')==null&&document.querySelector('#cfgSeed').value==='42'&&document.querySelector('#rngMaxTok').value==='8192'");
    await js("for(const sel of ['#cfgSeed','#rngMaxTok']){const el=document.querySelector(sel);el.value='';el.dispatchEvent(new Event('input'))} document.querySelector('#sysPresets [data-preset=default]').click();const r=document.getElementById('selThinking');r.value='off';r.dispatchEvent(new Event('change'))");
    await js("document.querySelector('#contextChoices button').click()");
    await click('quickClose');await pause(100);
    await check("document.querySelector('#quickPanel').offsetWidth===0");
    await js("document.querySelector('.assistant .act-edit-msg').click();document.querySelector('#msgEditor textarea').value='Edited in QA';document.querySelector('#msgEditor [value=apply]').click()");
    await until("document.querySelector('.assistant .msg-body').innerText.includes('Edited in QA')");
    await js("document.querySelector('.assistant .act-delete-msg').click();document.querySelector('#msgEditor [value=cancel]').click()");
    await check("window.wizzaUI.session().messages.length===2");
    await js("document.querySelector('.assistant .act-delete-msg').click();document.querySelector('#msgEditor [value=apply]').click()");
    await until("window.wizzaUI.session().messages.length===1");
    await js("window.wizzaUI.revise(window.wizzaUI.session().messages[0],null)");
    note('Edit, cancel, delete PASS');
  }
  await click('localLibrary');await shot('models');
  if(await js("!document.getElementById('modeLine').hidden")){
    await click('modeTrigger');
    await check("document.getElementById('modePicker').matches(':popover-open') && document.querySelectorAll('#modePicker [role=menuitemradio]').length===4");
    await shot('modes');
    await check("document.getElementById('modePicker').getBoundingClientRect().width>150");
    await js("document.querySelector('#modePicker [aria-checked=true]').click()");
    if(!process.argv.includes('--chat-check')){
      await js("document.querySelector('#modeTrigger').click();document.querySelector('#modePicker [data-mode=lossless]').click()");
      await until("document.querySelector('#modeValue').textContent==='Lossless'&&!document.getElementById('modeTrigger').disabled");
      await click('localLibrary');await click('modeTrigger');
      await js("document.querySelector('#modePicker [data-mode=focus]').click()");
      await until("document.querySelector('#modeValue').textContent==='Focus'&&!document.getElementById('modeTrigger').disabled");
      note('Mode picker round trip PASS (isolated UI)');
    }
  }
  await js("document.getElementById('library').hidePopover()");
  if(process.argv.includes('--chat-check')){
    await check("document.getElementById('powerText').innerText==='Start engine'&&document.getElementById('localName').innerText.includes('UD-Q3_K_XL')");
    const extended=process.argv.includes('--extended-context');
    const target=extended?1048576:32768;
    await click('btnNewChat');
    await click('quickToggle');
    await js("document.querySelector('#contextChoices button[value=\""+target+"\"]').click()");
    await js("const t=document.getElementById('chatInput');t.value='What is 17 times 23? Reply with only the number.';t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()");
    await until("document.querySelector('#deskPower').dataset.state==='on'",330000);
    await until("document.querySelector('#messageList').innerText.includes('391')&&!window.wizzaUI.streaming()",55000);
    note('PASS local chat 17 x 23 = 391');
    await until("window.wizzaUI.contextLength()==="+target+"",8000);
    await check("document.getElementById('activeContext').textContent==='Active "+(extended?'1M':'32K')+"'");
    await win.webContents.capturePage();
    await shot(extended?'context-1m':'context-live');
    if(extended){
      await check("!document.querySelector('#contextHint').textContent.includes('Next start')");
      await click('theme');await shot('light-1m');await click('theme');
    }
    await click('btnToggleTelemetry');await pause(700);
    await until("document.querySelector('#rateTitle').textContent==='Last decode'&&parseFloat(document.querySelector('#hudTpsBadge').textContent)>0",6000);
    await check("!document.querySelector('#telemetryRail').hidden&&document.querySelector('#railPhase').textContent==='Idle'&&document.querySelector('#railStats').textContent.includes('MiB')");
    await win.webContents.capturePage();await shot('telemetry-live');await click('quickToggle');
    await js("document.querySelector('#contextChoices button').click()");
    await check("window.wizzaUI.contextLength()==="+target+"&&document.querySelector('#contextChoices [aria-pressed=true]').textContent==='Auto'");
    await click('quickToggle');
    await pause(400);
    await check("document.querySelector('.assistant .msg-metrics').textContent.includes('tokens') && document.querySelector('.assistant .msg-metrics span:first-child').textContent.endsWith('s')");
    await shot('chat');
    await js("window.confirm=()=>true;document.querySelector('#deskPower').click()");
    await until("document.querySelector('#powerText').innerText==='Start engine'",45000);
    note('Engine stopped');
  }
  win.setSize(820,645);await click('quickToggle');await win.webContents.capturePage();await shot('small');
  await check("document.querySelector('.quickGrid').scrollWidth<=document.querySelector('#quickPanel').clientWidth");
  await check("document.querySelector('header').scrollWidth<=document.querySelector('header').clientWidth");
  await check("document.body.scrollWidth<=innerWidth&&document.querySelector('main').getBoundingClientRect().right<innerWidth");
  await click('theme');await shot('light');
  await check("!document.documentElement.classList.contains('dark')&&document.querySelector('#contextChoices').scrollWidth<=document.querySelector('#contextChoices').clientWidth");
  win.setSize(1360,900);await pause(400);await shot('light-wide');
  await click('quickToggle');await click('btnNewChat');await shot('light-home');
  await check("document.querySelector('#pixelSky').getBoundingClientRect().height>0");
  await js("document.querySelector('[data-view=api]').click()");
  await settlePage();await shot('light-about');
  win.setSize(820,645);await pause(400);await shot('small-about');
  await check("document.querySelector('#view-api').scrollWidth<=document.querySelector('#view-api').clientWidth");
  await click('theme');
  win.maximize();await pause(300);note('maximize '+win.isMaximized());
  win.unmaximize();await pause(350);note('restore '+!win.isMaximized());
  win.minimize();await pause(320);note('minimize '+win.isMinimized());
  note('PASS');win.close();
};