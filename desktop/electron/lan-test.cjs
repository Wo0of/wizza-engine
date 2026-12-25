const {gateway}=require('./lan.cjs');
const http=require('node:http'),assert=require('node:assert/strict');
const listen=s=>new Promise(resolve=>s.listen(0,'127.0.0.1',()=>resolve(s.address().port)));
const close=s=>{s.close();s.closeAllConnections();};
(async()=>{
 const key=require('node:crypto').randomBytes(32).toString('hex');
 const api=gateway(key,()=>true);
 const url='http://127.0.0.1:'+await listen(api);
 const headers={Authorization:'Bearer '+key};
 try{
  assert.equal((await fetch(url+'/v1/models')).status,401);
  assert.equal((await fetch(url+'/v1/models',{headers:{Authorization:'Bearer wrong'}})).status,401);
  assert.equal((await fetch(url+'/health',{headers})).status,404);
  assert.equal((await fetch(url+'/api/wizza/vision',{headers,method:'POST'})).status,404);
  if(process.argv.includes('--live')){
   const r=await fetch(url+'/v1/models',{headers});
   assert.equal(r.status,200);assert.ok((await r.json()).data.length);
   console.log('Live Wizza model list OK');
  }
 }finally{close(api);}
 await assert.rejects(fetch(url+'/v1/models',{headers}));
 const mock=http.createServer((req,res)=>{
   assert.notEqual(req.headers.authorization,headers.Authorization);
   res.writeHead(200,{'Content-Type':'text/event-stream'});
   res.write('data: hello\n\n');setTimeout(()=>res.end('data: [DONE]\n\n'),30);
 });
 const stream=gateway(key,()=>true,await listen(mock));
 try{
   const r=await fetch('http://127.0.0.1:'+await listen(stream)+'/v1/chat/completions',{headers,method:'POST',body:'{}'});
   assert.equal(await r.text(),'data: hello\n\ndata: [DONE]\n\n');
 }finally{close(stream);close(mock);}
 console.log('Missing/wrong key, blocked routes, shutdown and simulated SSE PASS');
})().catch(err=>{console.error(err.message);process.exitCode=1;});
