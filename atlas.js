'use strict';
const $=id=>document.getElementById(id), sky=$('sky'), c=sky.getContext('2d'), tau=2*Math.PI;
let data, index=0, pinned=null, playing=true, live=false, last=0, positions=[], W,H,background;
const now=()=>data.events[index], focus=()=>pinned??now().w??0;
const colors=['#8198ff','#e0a1ff','#5de4f0','#f7997a','#61e5b5','#edbb81','#9696ff'];
const lit=x=>x?'lit':'dark';
function chart(){
 const el=$('plot'),g=el.getContext('2d'),w=el.width=el.clientWidth*2,h=el.height=116;
 const xy=(e,i)=>[6+i*(w-12)/Math.max(1,data.done?data.events.length-1:data.budget),h-9-e.hits*(h-18)/42];
 g.strokeStyle='#25324d';for(let j of [9,58,107])g.strokeRect(0,j,w,0.5);
 g.beginPath();data.events.slice(0,index+1).forEach((e,i)=>g.lineTo(...xy(e,i)));
 g.lineWidth=4;g.strokeStyle='#74eed6';g.stroke();g.beginPath();g.arc(...xy(now(),index),6,0,tau);g.fillStyle=g.strokeStyle;g.fill();
}
function render(){
 const e=now(),w=focus(),end=data.events.length-1;
 $('source').textContent=(live?'Live · ':'')+(data===DEMO?'Demo · random':data.policy==='qwen'?(data.model||'Qwen'):data.policy)+' · seed '+data.seed;
 $('mode').textContent=index===end&&data.done?'Replay complete':live?'Local experiment':'Construction replay';
 $('hits').textContent=e.hits;$('pct').textContent=Math.round(100*e.hits/42)+'%';
 $('solved').textContent=e.left.filter(n=>n===1).length+' / 7';
 $('step').textContent='Test '+index+' / '+(data.done?end:data.budget);
 $('seek').max=end;$('seek').value=index;$('inspect').value=w;
 $('play').textContent=playing?'Ⅱ Pause':index===end&&data.done?'↻ Replay':'▶ Play';
 $('follow').style.color=pinned===null?'#74eed6':'';
 $('rule').textContent=data.rules[e.guesses[w]];
 $('left').textContent=e.left[w]===1?'Confirmed by elimination':e.left[w]+' possible rules';
 const history=data.events.slice(1,index+1).reverse(),recent=history.find(r=>r.w===w);
 $('detail').textContent=!recent?'Initial guess · no evidence yet':recent.signals+' → '+lit(recent.actual)+'. '+(recent.old!==recent.guesses[w]?'Revised from '+data.rules[recent.old]+'.':'Rule retained.');
 $('logtitle').textContent=pinned===null?'Recent tests':data.worlds[w]+' · evidence';
 const log=$('log');log.replaceChildren();
 for(const r of history.filter(r=>pinned===null||r.w===w).slice(0,pinned===null?3:12)){
  const div=document.createElement('div'),line=document.createElement('small'),name=document.createElement('b');
  div.className='record';name.textContent=data.worlds[r.w]+' · '+r.signals;
  line.textContent='Predicted '+lit(r.forecast)+' → observed '+lit(r.actual);
  line.style.color=r.forecast===r.actual?'#9ccfc6':'#ffb681';div.append(name,line);log.append(div);
 }
 if(!log.childElementCount)log.textContent='Waiting for the first test.';
 chart();
}
function jump(i,play=false){index=Math.max(0,Math.min(data.events.length-1,i));playing=play&&(!data.done||index<data.events.length-1);last=performance.now();render()}
function openRun(d,isLive=false){
 const num=(x,n)=>Number.isInteger(x)&&x>=0&&x<n;
 if(!d||d.version!==1||!['qwen','split','random'].includes(d.policy)||!Array.isArray(d.events)||!d.events.length||
 ['inputs','rules','worlds','test'].some(k=>JSON.stringify(d[k])!==JSON.stringify(DEMO[k]))||
 !d.events.every((e,i)=>num(e.hits,43)&&e.guesses.length===7&&e.guesses.every(x=>num(x,18))&&e.left.length===7&&e.left.every(x=>num(x-1,18))&&(!i||num(e.w,7))))throw Error('Choose a JSON file made by construct.py.');
 data=d;live=isLive;pinned=null;$('notice').textContent='';
 $('inspect').replaceChildren(...data.worlds.map((s,i)=>new Option(s,i)));jump(live?d.events.length-1:0,true);
}
$('play').onclick=()=>jump(!playing&&data.done&&index===data.events.length-1?0:index,!playing);
$('prev').onclick=()=>jump(index-1);$('next').onclick=()=>jump(index+1);
$('seek').oninput=e=>jump(+e.target.value);$('inspect').onchange=e=>{pinned=+e.target.value;render()};
$('follow').onclick=()=>{pinned=null;render()};$('demo').onclick=()=>openRun(DEMO);
$('info').onclick=()=>{$('help').showModal();jump(index)};$('close').onclick=()=>$('help').close();
$('load').onchange=async e=>{try{openRun(JSON.parse(await e.target.files[0].text()))}catch{$('notice').textContent='Could not read run. Choose a construction JSON.'}e.target.value=''};
sky.onclick=e=>{const i=positions.findIndex(([x,y])=>Math.hypot(x-e.offsetX,y-e.offsetY)<35);if(i>=0){pinned=i;render()}};
function dot(g,x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,tau);g.fill()}
function glow(g,x,y,r,color){
 const grad=g.createRadialGradient(x,y,0,x,y,r);grad.addColorStop(0,color);grad.addColorStop(1,color.slice(0,7)+'00');dot(g,x,y,r,grad)
}
function resize(){
 const ratio=Math.min(devicePixelRatio,2);W=sky.clientWidth;H=sky.clientHeight;
 background=document.createElement('canvas');background.width=sky.width=W*ratio;background.height=sky.height=H*ratio;
 const g=background.getContext('2d');for(const ctx of [g,c])ctx.scale(ratio,ratio);
 g.fillStyle='#050916';g.fillRect(0,0,W,H);
 let seed=97651;const rand=()=>((seed=seed*16807%2147483647)/2147483647);
 g.globalCompositeOperation='lighter';
 for(let i=0;i<470;i++){
  const t=rand(),x=W*t,y=H*(.86-.65*t+.12*Math.sin(6*t))+(rand()+rand()-1)*H*.44;
  glow(g,x,y,15+rand()*W*.2,t<.48?'#4244ab0c':t<.72?'#893eab0a':'#155c9c0d')
 }
 for(let i=0;i<W*H/130;i++){
  const x=rand()*W,y=rand()*H,r=rand()**8;
  g.globalAlpha=.12+rand()*.72;dot(g,x,y,.25+r*.9,'#d7e6ff');if(r>.88)glow(g,x,y,5,'#87aaff80')
 }
 chart()
}
function label(t,x,y,size,color){
 c.font='500 '+size+'px system-ui';c.textAlign='center';c.shadowColor='#030615';c.shadowBlur=5;c.fillStyle=color;c.fillText(t,x,y);c.shadowBlur=0
}
function draw(time){
 c.drawImage(background,0,0,W,H);
 const cx=W*.5,cy=H*.54,rx=Math.min(W*.39,H*.61),ry=Math.min(H*.34,W*.46),r=Math.max(11,Math.min(rx*.064,23)),active=focus(),e=now();
 const point=(i,n,x,y)=>[cx+x*Math.cos(i*tau/n-1.57),cy+y*Math.sin(i*tau/n-1.57)];
 positions=data.worlds.map((_,i)=>point(i,7,rx,ry));
 const sources=data.inputs.map((_,i)=>point(i,4,rx*.36,ry*.39));
 c.strokeStyle='#97aeec29';c.lineWidth=1;
 for(let f of [.46,.73,1,1.08]){c.beginPath();c.ellipse(cx,cy,rx*f,ry*f,0,0,tau);c.stroke()}
 // A world joins the graph after its first observation.
 positions.forEach(([x,y],i)=>{
  if(e.left[i]===18&&i!==active)return;
  const rule=data.rules[e.guesses[i]].split(' ');
  for(const name of [rule[0],rule[2]]){
   const [u,v]=sources[data.inputs.indexOf(name)],highlight=i===active;
   const color=e.left[i]===1?'#74eed6':highlight?'#ffc181':'#bbc5ff';
   const mx=(u+x)/2+(y-v)*.18,my=(v+y)/2-(x-u)*.18;
   c.globalAlpha=highlight?1:e.left[i]===1?.7:.35;c.strokeStyle=color;c.lineWidth=highlight?2:1.2;
   c.setLineDash(e.left[i]===1?[]:[4,6]);c.beginPath();c.moveTo(u,v);c.quadraticCurveTo(mx,my,x,y);c.stroke();c.setLineDash([]);c.globalAlpha=1;
   if(highlight){
    const t=time%1800/1800,b=1-t,px=b*b*u+2*b*t*mx+t*t*x,py=b*b*v+2*b*t*my+t*t*y;
    glow(c,px,py,12,color+'ba');dot(c,px,py,2.6,'#fff')
   }
  }
 });
 glow(c,cx,cy,r*4,'#6989ff68');glow(c,cx,cy,r*1.6,'#b4e2ff');dot(c,cx,cy,r*.43,'#fff');
 sources.forEach(([x,y],i)=>{
  const on=e.w===active&&(e.x&(1<<i));glow(c,x,y,20,on?'#ffc071':'#a2baff99');dot(c,x,y,4,on?'#ffd391':'#d7e5ff');
  label(data.inputs[i],x,y+(i===0?-10:18),12,on?'#ffcf97':'#c4cfee')
 });
 positions.forEach(([x,y],i)=>{
  const a=i===active,col=colors[i],confirmed=e.left[i]===1;
  glow(c,x,y,r*3.1,col+'66');
  const g=c.createRadialGradient(x-r*.43,y-r*.55,r*.05,x,y,r);
  g.addColorStop(0,'#fff');g.addColorStop(.28,col);g.addColorStop(.85,'#202243');g.addColorStop(1,col);
  dot(c,x,y,r,g);
  c.save();c.beginPath();c.arc(x,y,r,0,tau);c.clip();c.translate(x,y);c.rotate(-.43);
  for(let j=0;j<20;j++){c.strokeStyle=j%3?'#13163726':'#ffffff21';c.lineWidth=1+j%4;c.beginPath();c.ellipse(0,(j/9-1.5)*r,r*1.8,r*.45,0,0,tau);c.stroke()}c.restore();
  if(a||confirmed){c.strokeStyle=confirmed?'#74eed6':'#ffc181';c.lineWidth=1.5;c.beginPath();c.arc(x,y,r+5,0,tau);c.stroke()}
  if(a){c.strokeStyle='#ffde9e99';c.beginPath();c.arc(x,y,r+10,time/800,time/800+4);c.stroke()}
  label(data.worlds[i]+(confirmed?' ✓':''),x,y+r+22,W<520?12:14,a?'#ffce94':confirmed?'#74eed6':'#edf1ff')
 })
}
let prev=0;
function tick(t){
 if(playing&&t-last>2450/+$('speed').value&&index<data.events.length-1)jump(index+1,true);
 if(t-prev>32){draw(t);prev=t}requestAnimationFrame(tick)
}
openRun(DEMO);resize();window.addEventListener('resize',resize);requestAnimationFrame(tick);
if(new URLSearchParams(location.search).has('live')){
 live=true;playing=false;let first=true;
 async function poll(){
  if(!live)return;
  try{
   const d=await (await fetch('construction-live.json',{cache:'no-store'})).json();
   if(!live)return;
   if(first){openRun(d,true);first=false;if(d.done)jump(0,true)}
   else{data=d;if(playing)jump(d.events.length-1,true);else render()}
   $('notice').textContent='';if(d.done)return
  }catch{$('notice').textContent='Waiting for the local construction run. Showing last available frame.'}
  setTimeout(poll,850)
 }
 poll()
}
else if(new URLSearchParams(location.search).has('featured')){
 fetch('featured.json').then(r=>r.json()).then(d=>openRun(d)).catch(()=>{
  $('notice').textContent='Featured run unavailable. Showing the demo.'
 })
}
