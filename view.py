"""Write a single self-contained view.html from a list of episodes. Open it in a browser."""
import json

PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ThoughtBuilder</title>
<style>
:root{--bg:#10141a;--panel:#171d26;--ink:#e6e9ee;--mute:#8b95a5;--line:#2a3340;--a:#6cb6ff;--b:#f0a35e;--c:#e86a6a;--g:#7bd88f}
@media (prefers-color-scheme:light){:root{--bg:#f4f5f7;--panel:#fff;--ink:#1b2430;--mute:#667085;--line:#d8dde5;--a:#1f6fd1;--b:#c4661a;--c:#c0392b;--g:#2c8a4a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}h1{font-size:20px;margin:0 0 4px}
.sub{color:var(--mute);margin:0 0 12px}.row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
select,input[type=range]{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px}
input[type=range]{flex:1;min-width:200px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px}
.card h2{font-size:13px;margin:0 0 8px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
canvas{width:100%;height:260px;display:block}
.goal{border-left:3px solid var(--g);padding-left:10px;margin-bottom:12px}
.t{padding:6px 8px;border-radius:8px;margin:2px 0;border:1px solid transparent}
.t.in{background:color-mix(in srgb,var(--a) 14%,transparent);border-color:var(--line)}
.t.out{color:var(--mute)}.t.now{border-color:var(--a)}
.op{display:inline-block;min-width:104px;font-weight:600;font-size:12px;color:var(--b)}
.op.E,.op.F{color:var(--g)}.alarm{color:var(--c);font-weight:600}
.ex{color:var(--mute);font-size:13px;margin-top:6px}.stat{display:flex;gap:16px;flex-wrap:wrap;margin-top:6px}
.stat b{font-size:18px}
</style></head><body><main>
<h1>ThoughtBuilder</h1><p class="sub">Highlighted thoughts are in the model's window. Faded ones have left it; the vestibule still holds them as vectors.</p>
<div class="row"><select id="ep"></select><input id="sl" type="range" min="0" max="0" value="0"></div>
<div class="goal"><b id="goal"></b></div>
<div class="grid">
<div class="card"><h2>Path through thought space (2D view of the model's states)</h2><canvas id="path"></canvas></div>
<div class="card"><h2>Circulation and new ground</h2><canvas id="chart"></canvas>
<div class="stat"><span><i style="color:var(--c)">━</i> circulation <b id="c"></b></span><span><i style="color:var(--a)">━</i> new ground <b id="n"></b></span><span>goal <b id="g"></b></span><span id="al"></span></div></div>
</div>
<div class="card" style="margin-top:12px"><h2>Thoughts</h2><div id="list"></div><div class="ex" id="ex"></div></div>
</main>
<script>
const E=__DATA__;const NAMES={A:'Continue',B:'Compare',C:'Question',D:'Recall',E:'Zoom out',F:'Change strategy',G:'Conclude','-':'Start'};
const $=id=>document.getElementById(id);let cur=0,t=0;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
E.forEach((e,i)=>{const o=document.createElement('option');o.value=i;o.textContent=e.cond+' · seed '+(e.seed||0)+' · '+e.goal.slice(0,42);$('ep').appendChild(o)});
function fit(c){const r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*r;c.height=h*r;const x=c.getContext('2d');x.setTransform(r,0,0,r,0,0);return [x,w,h]}
function draw(){const e=E[cur],S=e.steps;$('goal').textContent=e.goal;$('sl').max=S.length-1;$('sl').value=t;
const s=S[t];$('c').textContent=s.vest.circ.toFixed(2);$('n').textContent=s.vest.new.toFixed(2);$('g').textContent=s.vest.goal.toFixed(2);
$('al').innerHTML=(s.vest.state?'<span>'+({still:'standing still',circ:'circling',prog:'progressing'}[s.vest.state])+'</span> ':'')+(s.vest.alarm?'<span class="alarm">loop alarm</span>':'');
let [x,w,h]=fit($('path'));x.clearRect(0,0,w,h);const P=e.xy,xs=P.map(p=>p[0]),ys=P.map(p=>p[1]);
const lo=a=>Math.min(...a),hi=a=>Math.max(...a),px=v=>20+(v-lo(xs))/(hi(xs)-lo(xs)+1e-9)*(w-40),py=v=>20+(v-lo(ys))/(hi(ys)-lo(ys)+1e-9)*(h-40);
x.lineWidth=1.5;for(let i=1;i<=t;i++){x.strokeStyle=css(S[i].op=='F'?'--g':'--a');x.globalAlpha=.25+.75*i/t;x.beginPath();x.moveTo(px(xs[i-1]),py(ys[i-1]));x.lineTo(px(xs[i]),py(ys[i]));x.stroke()}
x.globalAlpha=1;for(let i=0;i<=t;i++){x.fillStyle=css(S[i].vest.alarm?'--c':'--a');x.beginPath();x.arc(px(xs[i]),py(ys[i]),i==t?6:3,0,7);x.fill()}
[x,w,h]=fit($('chart'));x.clearRect(0,0,w,h);const line=(k,col)=>{x.strokeStyle=css(col);x.lineWidth=2;x.beginPath();S.forEach((q,i)=>{const X=10+i/(S.length-1||1)*(w-20),Y=h-14-Math.max(0,Math.min(1,q.vest[k]))*(h-28);i?x.lineTo(X,Y):x.moveTo(X,Y)});x.stroke()};
S.forEach((q,i)=>{const X=10+i/(S.length-1||1)*(w-20);if(q.op=='E'||q.op=='F'){x.fillStyle=css('--g');x.globalAlpha=.25;x.fillRect(X-3,0,6,h);x.globalAlpha=1}});
line('circ','--c');line('new','--a');const X=10+t/(S.length-1||1)*(w-20);x.strokeStyle=css('--mute');x.beginPath();x.moveTo(X,0);x.lineTo(X,h);x.stroke();
const win=new Set(s.window||[]);$('list').innerHTML=S.slice(0,t+1).map((q,i)=>'<div class="t '+(i==t?'now ':'')+(win.has(i)||i==t?'in':'out')+'"><span class="op '+q.op+'">'+i+' · '+NAMES[q.op]+'</span>'+(q.vest.alarm?'<span class="alarm">⟲ </span>':'')+q.thought.replace(/</g,'&lt;')+'</div>').join('');
$('ex').textContent=(s.exhausted&&s.exhausted.length)?'Routes given up: '+s.exhausted.join(' · '):''}
$('ep').onchange=e=>{cur=+e.target.value;t=E[cur].steps.length-1;draw()};$('sl').oninput=e=>{t=+e.target.value;draw()};addEventListener('resize',draw);
t=E[0].steps.length-1;draw();
</script></body></html>'''

def write_view(episodes, path):
    slim = []
    for e in episodes:
        slim.append(dict(goal=e['goal'],cond=e['cond'],seed=e.get('seed',0),xy=e['xy'],
            steps=[dict(t=s['t'],op=s['op'],thought=s['thought'],window=s['window'],
                        exhausted=s['exhausted'],vest=s['vest']) for s in e['steps']]))
    path.write_text(PAGE.replace('__DATA__',json.dumps(slim)),encoding='utf-8')
