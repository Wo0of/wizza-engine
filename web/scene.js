/* Black Orbit. Animated pixel sprite above the wordmark. */
(() => {
  "use strict";
  const view = document.getElementById("view-chat");
  const canvas = document.getElementById("pixelSky");
  const toggle = document.getElementById("animateLogo");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const { sin, cos, PI, abs, floor, round } = Math;
  const tau = 2 * PI;
  let dark, timer, frame = 0;
  let running = true;
  try { running = localStorage.wizza_motion !== "off"; } catch {}

  const ctx=canvas.getContext("2d");
  const cx = canvas.width/2, cy = canvas.height/2;
  const sparkles = [[-63,4,2],[-42,-15,1],[-30,-25,2],[-53,18,1],
    [44,-18,2],[58,-6,1],[36,16,1],[67,-13,1],[53,8,2],[-38,11,1]];
  // Vary the blades independently. Integer scan lines keep the checkerboard and edges crisp.
  function burst(time, ink) {
    const beat = sin(time*2);
    const p = [[-52-4*beat,-1],[-14,-3],[-6,-4],[-8,-19-2*beat],[0,-7],
      [28+beat*2,-31-beat*2],[11,-7],[29,-14],[13,-3],[49+4*beat,1],[10,4],
      [15,9],[4,6],[8,20+beat],[0,9],[-28-beat*2,31+beat*2],[-12,7],[-28,12],[-17,4]];
    ctx.fillStyle=ink;
    for (let y=-34; y<=34; y++) {
      const hits=[];
      for(let i=0;i<p.length;i++){
        const [x0,y0]=p[i], [x1,y1]=p[(i+1)%p.length];
        if ((y0>y)!==(y1>y)) hits.push(x0+(x1-x0)*(y-y0)/(y1-y0));
      }
      hits.sort((a,b)=>a-b);
      for(let i=0;i<hits.length;i+=2){
        for(let x=round(hits[i]);x<=round(hits[i+1]);x++){
          const depth=x-y*.54 + 2.4*sin(time*2.5);
          if(depth<-6 && ((x+y)&1))continue;
          if(depth>=-6 && depth<8 && (x&1) && ((y+((x>>1)&1))&1))continue;
          ctx.fillRect(cx+x,cy+y,1,1);
        }
      }
    }
  }
  function draw(){
    const time=frame/12;
    const ink=dark?"#c0ff30":"#5d8b00", white=dark?"#f9faf7":"#161817";
    ctx.clearRect(0,0,canvas.width,canvas.height);
    burst(time,ink);
    const phase=2.24-time*.56;
    ctx.fillStyle=white;
    for(let i=0;i<320;i++){
      const theta=tau*i/320, l=cos(theta-phase);
      const x=round(23*cos(theta)), y=round(23*sin(theta));
      if (l<-.35 && (i%13<4 || abs(x+y)<4)) continue;
      const thick=l>.66?2:1;
      if(l>.8)ctx.clearRect(cx+x-1,cy+y-1,4,4);
      ctx.fillRect(cx+x,cy+y,thick,thick);
      if(l>.92)ctx.fillRect(cx+x+round(cos(theta)),cy+y+round(sin(theta)),2,2);
    }
    const star=(x,y,r,color)=>{
      ctx.fillStyle=color;
      ctx.fillRect(cx+x-r,cy+y,r*2+1,1);
      ctx.fillRect(cx+x,cy+y-r,1,r*2+1);
      if(r>=3)ctx.fillRect(cx+x-1,cy+y-1,3,3);
    };
    star(round(24*cos(phase)),round(24*sin(phase)),3,white);
    sparkles.forEach(([x,y,r],i)=>{
      const s=sin(time*2.5 + i*2.2);
      if(s<-.75)return;
      star(x,y,round(r*(.5+s*.5)),i%3?ink:white);
    });
    for(let i=0;i<12;i++){
      const d=(frame+i*31)%96, x=34+floor(d*.58);
      if(d>64 || (i%3===0 && d>30)) continue;
      ctx.fillStyle=i%4?ink:white;
      ctx.fillRect(cx+(i%2 ? -x:x),cy+((i*7)%11-5),d<17?3:1,1);
    }
  }
  function update() {
    clearInterval(timer);
    dark=document.documentElement.classList.contains("dark");
    const active=view.matches(".active.empty") && !document.hidden;
    toggle.checked=running && !reduced.matches;
    toggle.disabled=reduced.matches;
    toggle.title=reduced.matches?"Motion disabled by system preferences":"";
    if (!active || !view.clientWidth || !view.clientHeight) return;
    draw();
    if(toggle.checked && canvas.clientHeight)timer=setInterval(()=>{frame++;draw();},1000/12);
  }
  toggle.onchange=()=>{
    running=toggle.checked;
    update();
    try { localStorage.wizza_motion=running?"on":"off"; } catch {}
  };
  reduced.onchange=update;
  const observer=new MutationObserver(update);
  for (const el of [view,document.documentElement])observer.observe(el,{attributes:true,attributeFilter:["class"]});
  new ResizeObserver(update).observe(view);
  document.addEventListener("visibilitychange",update);
  update();
})();
