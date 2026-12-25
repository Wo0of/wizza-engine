// Inserted in Studio's boot closure for the Electron renderer only.
const advancedFields=[
  ['min_p','Min P',0,1],['repetition_penalty','Repeat penalty',0.01,2],
  ['presence_penalty','Presence penalty',-2,2],['frequency_penalty','Frequency penalty',-2,2]
];
const studioOptions=chatOptions;
chatOptions=(settings,local)=>{
  const options=studioOptions(settings,local);
  if(local)for(const [key,,min,max] of advancedFields){
    const value=settings.desktopSampling?.[key];
    if(Number.isFinite(value)&&value>=min&&value<=max)options[key]=value;
  }
  return options;
};
const studioMonitor=paintMonitor;
paintMonitor=data=>{studioMonitor(data);window.wizzaUI.refreshRail?.(data);};
openSettings=(connection=false)=>window.wizzaUI.showSettings(!!connection);
window.wizzaUI={
  queuePoll,telemetry:()=>state.telemetry,
  samplingLimits:advancedFields,
  samplingValue:key=>state.settings.desktopSampling?.[key],
  setSampling(key,value){
    const next=state.settings.desktopSampling??={};
    if(Number.isFinite(value))next[key]=value;else delete next[key];
    saveState();
  },
  local:()=>isLocalWizzaBase(state.settings.baseUrl), poll:pollTelemetry,
  streaming:()=>state.isStreaming, toast:showToast, session:()=>getActiveSession(),
  contextLength:()=>state.telemetry?.max_context,
  contextCap(model){
    const value=Number(localStorage.getItem('contextCap:'+model.key));
    return model.contexts?.includes(value)?value:undefined;
  },
  resetQuickSampling(){
    delete state.settings.desktopSampling;
    for(const [, ,field] of samplingFields)state.settings[field]=null;
    // Reuse the Studio handler that persists settings and synchronizes all controls.
    $("selThinking").dispatchEvent(new Event("change"));
  },
  localBase(){
    if(!this.local())state.settings.apiKey='';
    state.settings.baseUrl=DEFAULT_LOCAL_BASE;
    state.settings.model='';
    saveState();refreshEndpointUiAndSnippets();
  },
  current:()=>({view:state.activeView,id:getActiveSession().id}),
  exists:item=>item.view!=='chat'||state.sessions.some(s=>s.id===item.id),
  go(item){
    if(!this.exists(item))return;
    if(item.view==='chat'&&state.activeSessionId!==item.id){
      if(state.isStreaming){showToast('Finish the current reply before switching chats.');return false;}
      rememberDraft();
      state.activeSessionId=item.id;
      saveState();renderSessionList();renderChatMessages();
    }
    switchView(item.view);return true;
  },
  revise(msg,text){
    const sess=getActiveSession(),index=sess.messages.indexOf(msg);
    if(index<0||state.isStreaming)return;
    const scroll=$('chatScroll'),top=scroll.scrollTop;
    if(text===null){
      if(msg.attachments?.length)attachments.clear({messages:[msg]});
      sess.messages.splice(index,1);
    }else{
      if(!text||msg.content===text)return;
      msg.content=text;msg.edited=true;
    }
    if(!index)sess.title=sess.messages.find(m=>m.role==='user')?.content.slice(0,56)||'New chat';
    sess.updatedAt=Date.now();
    saveState();renderSessionList();renderChatMessages();
    scroll.scrollTop=top;
  }
};
// Use the same renderer for stored messages and the final stream update.
buildMetricsHtml=function compactMetrics(metrics){
  if(!metrics)return '';
  const tags=[];
  const detail=[Number.isFinite(metrics.totalMs)?totalLabel(metrics):'',
    Number.isFinite(metrics.ttftMs)?metrics.ttftMs+' ms to first token':''].filter(Boolean).join(' · ');
  const tag=(path,text)=>'<span title="'+escapeHtml(detail)+'"><svg aria-hidden="true" viewBox="0 0 24 24">'+path+'</svg>'+escapeHtml(text)+'</span>';
  if(Number.isFinite(metrics.totalMs)){
    const time=elapsed(metrics.totalMs);
    tags.push(tag('<circle cx="12" cy="12" r="9"/><path d="M12 6.5V12l3.5 2"/>',time));
  }
  if(metrics.tps)tags.push(tag('<path d="M4 18a9 9 0 1 1 16 0M12 14l5-6"/><circle cx="12" cy="14" r="1.35"/>',metrics.tps+' token/s'));
  if(Number.isFinite(metrics.tokens))tags.push(tag('<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',metrics.tokens.toLocaleString('en-US')+(metrics.tokens===1?' token':' tokens')));
  if(['stopped','error','limit'].includes(metrics.status))tags.push('<span class="incomplete">'+escapeHtml(({stopped:'Stopped',error:'Failed',limit:'Token limit'})[metrics.status])+'</span>');
  else if(!tags.length&&detail)tags.push('<span>'+escapeHtml(detail)+'</span>');
  return tags.join('');
};
