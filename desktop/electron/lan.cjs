'use strict';
const http=require('node:http'),os=require('node:os'),crypto=require('node:crypto');
const privateIP=ip=>/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip);
function adapters(){
  return Object.entries(os.networkInterfaces()).flatMap(([name,items])=>
    items.filter(x=>!x.internal&&x.family==='IPv4'&&privateIP(x.address))
      .map(x=>({name,ip:x.address}))).sort((a,b)=>Number(/virtual|vethernet|vpn/i.test(a.name))-Number(/virtual|vethernet|vpn/i.test(b.name)));
}
const routes=new Set(['GET /v1/models','POST /v1/chat/completions','POST /v1/completions','POST /v1/responses']);
const digest=s=>crypto.createHash('sha256').update(s).digest();
function gateway(key,ready,port=8090){
  const expected=digest('Bearer '+key);
  return http.createServer({maxHeaderSize:16384},(req,res)=>{
    function fail(status,message){
      if(res.headersSent)return res.destroy();
      res.writeHead(status,{'content-type':'application/json','connection':'close'});
      res.end(JSON.stringify({error:{message}}));
    }
    if(!privateIP(req.socket.remoteAddress)&&req.socket.remoteAddress!=='127.0.0.1')return fail(403,'Private network only');
    if(!crypto.timingSafeEqual(expected,digest(req.headers.authorization||'')))return fail(401,'Invalid LAN API key');
    const path=req.url.split('?')[0];
    if(!routes.has(req.method+' '+path))return fail(404,'Unknown API route');
    if(!ready())return fail(503,'Start the Wizza engine in Desktop');
    const chunks=[];
    let size=0;
    req.on('error',()=>res.destroy());
    req.on('data',chunk=>{
      size+=chunk.length;
      if(size<=16*1024*1024)chunks.push(chunk);
      else if(!res.writableEnded)fail(413,'Request exceeds 16 MiB');
    });
    req.on('end',()=>{
      if(res.writableEnded||res.destroyed)return;
      const headers={'content-type':'application/json','content-length':size};
      if(process.env.WIZZA_API_KEY)headers.authorization='Bearer '+process.env.WIZZA_API_KEY;
      const upstream=http.request({host:'127.0.0.1',port,path,method:req.method,headers,agent:false},reply=>{
        res.writeHead(reply.statusCode,{'content-type':reply.headers['content-type']||'application/json','cache-control':'no-store'});
        reply.on('error',()=>res.destroy());
        reply.pipe(res);
      });
      res.on('close',()=>upstream.destroy());
      upstream.on('error',()=>fail(502,'Engine unavailable'));
      upstream.end(Buffer.concat(chunks));
    });
  });
}
module.exports={adapters,gateway};
