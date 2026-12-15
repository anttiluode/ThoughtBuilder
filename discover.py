"""Discover: can Qwen's own thoughts and operations find a hidden rule, with software only checking?

A hidden function f(a,b) returns an integer; a and b are digits 0-9. Qwen has to work out what it is.
Everything that counts is written by Qwen in words:
  Test        it chooses which (a,b) to try, digit by digit through constrained token probabilities (a motor
              channel; v1 asked for text and Qwen announced it would test but never named a pair: 0 observations
              in 301 tries). The software only removes pairs already seen or reserved, then reveals f
  Revise      it rewrites its formula, shown which observations the current formula gets wrong
  Start over  it drops the current formula and proposes a different kind
  Reflect     it writes a sentence about the observations (changes nothing: the Zoom-out of this world)
The software never proposes, eliminates or ranks anything. It evaluates what Qwen wrote: a formula in a, b,
+ - * ** // % abs min max (parsed safely) is scored on 20 reserved pairs that cannot be tested. Progress is the
share of those 20 that Qwen's CURRENT formula gets exactly right. That is the outside measure the geometric
vestibule never had.

The same moving window, pinned goal and shuffled menu as tb.py: the last 4 thoughts are text, the observations
are the external memory, the vestibule watches the embedding of each thing Qwen writes.

Arms (same hidden rules, same seeds, 16 steps):
  qwen      chooses the operation by scoring a letter on a shuffled menu
  told      the same, plus the vestibule reading as a line of text
  random    operations drawn at random
  cycle     software rule: Revise when the formula contradicts an observation, else Test   (assisted)
  predictive  like qwen, but the prompt also says how many observations the current formula fits ("fits 3 of 3")
  protected   predictive, and the formula held as Qwen's belief is the best-fitting one it has ever written
              (earliest wins ties); a worse new formula is shown as "last tried" and cannot overwrite it   (assisted)
The first full run showed the retention problem: of 4 solves by Qwen-chosen or random arms, 3 were overwritten.
Nothing in the prompt ever told Qwen that its formula fitted, so `predictive` asks whether information is enough,
and `protected` whether software retention is needed.
Content is always written by Qwen. Only the operation differs between arms.

Pre-registered (paired by rule and seed; 95% bootstrap over episodes):
  Qwen's operation choice is useful   qwen mean accuracy over steps minus random > 0, CI above 0
  the cycle rule is a ceiling         cycle minus qwen reported, not tested
  telling it the vestibule helps      told minus qwen > 0, CI above 0
  the vestibule is calibrated         P(held-out accuracy rises within 3 steps | alarm) below P(... | calm), CI
                                      for the difference excludes 0. If alarm steps are NOT followed by
                                      less progress, the alarm does not measure stuckness.
  chance                              a formula written blind scores about 5-10% on the reserved pairs; report it.
"""
import argparse, ast, json, random, re, time
from pathlib import Path
from statistics import mean
import torch
import tb

RULES = ['a+2*b','a*b','a*a-b','(a+b)%5','abs(a-b)','a*b+a','3*a-b','(a*b)%7',
         'max(a,b)+2*min(a,b)','a*a+b*b','abs(a-2*b)','(a+b)//2']
OPS = {
    'T': ('Test', 'Choose one new pair of digits to test: a, then b.'),
    'R': ('Revise', 'Rewrite your formula so that it fits every observation, written exactly as: f(a,b) = <formula>'),
    'S': ('Start over', 'Drop the current formula and propose a different kind of formula, written exactly as: f(a,b) = <formula>'),
    'W': ('Reflect', 'Write one sentence about what the observations suggest.'),
}
ORDER = list('TRSW')
HEADER = ('A hidden function f(a,b) returns an integer. a and b are digits from 0 to 9. Work out what f is. '
          'Formulas may use a, b, whole numbers, + - * ** // % abs(...) min(...) max(...) and parentheses.')
ALLOWED_CALLS = {'abs':abs,'min':min,'max':max}

def formula_fn(text):
    """Safely turn a formula string into f(a,b), or None. Nothing but arithmetic is allowed."""
    text = text.strip().strip('`').strip().rstrip('.').strip()
    if not text or len(text) > 60:
        return None
    try:
        tree = ast.parse(text,mode='eval')
    except SyntaxError:
        return None
    n = 0
    for node in ast.walk(tree):
        n += 1
        if n > 40:
            return None
        ok = (isinstance(node,(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Load,ast.Add,ast.Sub,ast.Mult,
                               ast.FloorDiv,ast.Mod,ast.Pow,ast.USub,ast.UAdd))
              or (isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value) <= 1000)
              or (isinstance(node,ast.Name) and node.id in ('a','b'))
              or (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ALLOWED_CALLS
                  and not node.keywords))
        if isinstance(node,ast.Name) and node.id in ALLOWED_CALLS:
            ok = True
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow):
            if not (isinstance(node.right,ast.Constant) and type(node.right.value) is int and 0 <= node.right.value <= 3):
                return None
        if not ok:
            return None
    code = compile(tree,'<formula>','eval')
    def f(a,b):
        try:
            v = eval(code,{'__builtins__':{}},dict(ALLOWED_CALLS,a=a,b=b))
        except Exception:
            return None
        return v if type(v) is int else None
    return f

def extract_formula(text):
    m = re.search(r'f\s*\(\s*a\s*,\s*b\s*\)\s*=\s*([^\n]+)',text)
    if not m:
        return None
    rest = m.group(1).strip().strip('`')
    rest = re.split(r'\s+(?:because|which|where|since|so|and|is|for|when|as|if|that|with|but)\b|;|\.\s|\s[\u2014\u2013]\s|\*\*\s*$',rest)[0]
    rest, depth, cut = rest.strip(), 0, None
    for i,ch in enumerate(rest):            # a comma outside brackets ends the formula; max(a, b) keeps its comma
        depth += ch == '('
        depth -= ch == ')'
        if ch == ',' and depth <= 0:
            cut = i
            break
    rest = rest[:cut] if cut is not None else rest
    rest = rest.strip().strip('`').strip('*').rstrip('.').strip()
    if formula_fn(rest) is None and ' (' in rest:      # "a+b (the sum)": drop a trailing remark, keep "a * (b+1)"
        short = rest.split(' (')[0].strip()
        if formula_fn(short) is not None:
            return short
    return rest

def extract_pair(text):
    m = re.search(r'a\s*=\s*(\d)\D+?b\s*=\s*(\d)',text)
    return (int(m.group(1)),int(m.group(2))) if m else None

def make_world(rule_index, seed):
    rng = random.Random(f'world-{rule_index}-{seed}')
    pairs = [(a,b) for a in range(10) for b in range(10)]
    reserved = sorted(rng.sample(pairs,20))
    truth = formula_fn(RULES[rule_index])
    return truth,reserved

def accuracy(fn, truth, reserved):
    if fn is None:
        return 0.0
    return mean(float(fn(a,b) == truth(a,b)) for a,b in reserved)

def mismatches(fn, obs):
    if fn is None:
        return list(obs.items())
    return [((a,b),y) for (a,b),y in obs.items() if fn(a,b) != y]

class Episode:
    def __init__(self, mind, rule_index, arm, seed, steps=16, window=4, cfg=tb.CFG):
        self.m,self.rule,self.arm,self.seed,self.steps,self.window,self.cfg = mind,rule_index,arm,seed,steps,window,cfg
        self.truth,self.reserved = make_world(rule_index,seed)
        self.rng = random.Random(f'ep-{rule_index}-{arm}-{seed}')
        assert arm in ('qwen','told','random','cycle','predictive','protected'),arm
        self.obs,self.said,self.thoughts,self.Z,self.log = {},{},[],[],[]
        self.formula,self.fn = None,None
        self.tried,self.last_tried = [],None
        self.zg = mind.embed(HEADER)
        self.t = 0
        self.rate = 0

    def vest(self):
        return tb.vestibule(self.Z,self.zg,self.window,self.cfg) if self.Z else dict(circ=0.0,new=1.0,goal=0.0,alarm=False,state='prog',travel=0.0,disp=0.0)

    def context(self, readout=None, extra=''):
        obs = '\n'.join(f'  a={a}, b={b}  ->  {y}'+(f'   (your formula then said {self.said[(a,b)]})' if self.said.get((a,b)) is not None else '')
                        for (a,b),y in self.obs.items()) or '  (none yet)'
        recent = '\n'.join(f'- {t}' for t in self.thoughts[-self.window:]) or '- (nothing yet)'
        parts = [HEADER,'OBSERVATIONS:\n'+obs,
                 self.formula_block(),
                 'WHAT YOU WROTE RECENTLY:\n'+recent]
        if readout:
            parts.append(readout)
        if extra:
            parts.append(extra)
        return '\n\n'.join(parts)

    def fit(self, fn):
        n = len(self.obs)
        return n - len(mismatches(fn,self.obs)) if fn else 0

    def formula_block(self):
        if not self.formula:
            return 'CURRENT FORMULA: none yet'
        n = len(self.obs)
        if self.arm not in ('predictive','protected'):
            return f'CURRENT FORMULA: f(a,b) = {self.formula}'
        fit = (f'fits {self.fit(self.fn)} of {n} observations' if n else 'no observations yet to check it against')
        if self.arm == 'predictive' or not self.last_tried or self.last_tried[0] == self.formula:
            return f'CURRENT FORMULA: f(a,b) = {self.formula}   ({fit})'
        lt = self.last_tried
        return (f'ESTABLISHED FORMULA (best fit so far): f(a,b) = {self.formula}   ({fit})\n'
                f'LAST TRIED: f(a,b) = {lt[0]}   (fits {self.fit(lt[1])} of {n} observations)')

    def adopt(self, f, fn):
        """A new formula was written. qwen/told/random/predictive: it becomes the belief. protected: the best-fitting
        formula ever written stays the belief (earliest wins ties)."""
        self.last_tried = (f,fn)
        self.tried.append((f,fn))
        if self.arm != 'protected':
            self.formula,self.fn = f,fn
        else:
            self.rebest()

    def rebest(self):
        if self.tried:
            self.formula,self.fn = max(self.tried,key=lambda t: (self.fit(t[1]),-self.tried.index(t)))

    def layout(self, t):
        return random.Random(f'dmenu-{self.rule}-{self.seed}-{t}').sample(ORDER,len(ORDER))

    @torch.inference_mode()
    def op_probs(self, user, layout):
        menu = '\n'.join(f'{"ABCD"[i]} {OPS[k][0]}: {OPS[k][1]}' for i,k in enumerate(layout))
        text = self.m.chat(user+'\n\nOPERATIONS:\n'+menu+'\n\nChoose one letter.','Operation:')
        ids = self.m.tok.encode(text,add_special_tokens=False)
        logits = self.m.model(torch.tensor([ids],device=self.m.model.device),use_cache=False).logits[0,-1].float()
        p = torch.softmax(logits[[self.m.letters[l] for l in 'ABCD']],0).cpu()
        return {k:float(p[i]) for i,k in enumerate(layout)}

    def choose(self):
        vest = self.vest()
        readout = tb.readout_line(vest) if self.arm == 'told' and self.Z else None
        layout = self.layout(self.t+1)
        probs = None
        if self.arm == 'random':
            op = self.rng.choice(ORDER)
        elif self.arm == 'cycle':
            # no formula yet: write one (the old rule tested forever and never wrote any); then repair when
            # contradicted, else gather evidence
            op = 'S' if not self.formula else ('R' if mismatches(self.fn,self.obs) else 'T')
        else:
            probs = self.op_probs(self.context(readout),layout)
            op = max(probs,key=probs.get)
        return op,probs,layout,readout

    @torch.inference_mode()
    def digit(self, user, start, allowed):
        """Qwen's choice among the allowed digits: the highest token probability, no text to parse."""
        ids = [self.m.tok.encode(str(d),add_special_tokens=False)[0] for d in allowed]
        text = self.m.chat(user,start)
        x = torch.tensor([self.m.tok.encode(text,add_special_tokens=False)],device=self.m.model.device)
        logits = self.m.model(x,use_cache=False).logits[0,-1].float()
        return allowed[int(logits[ids].argmax())]

    def choose_pair(self, readout):
        """Test is a motor channel: Qwen picks a, then b, by constrained digit probabilities. The software only
        removes pairs that cannot be tested (already seen, or reserved for scoring)."""
        legal = [(a,b) for a in range(10) for b in range(10) if (a,b) not in self.obs and (a,b) not in self.reserved]
        if not legal:
            return None
        user = self.context(readout)+f'\n\nOPERATION CHOSEN: Test. {OPS["T"][1]}'
        a = self.digit(user,'a=',sorted({p[0] for p in legal}))
        b = self.digit(user,f'a={a}, b=',sorted(p[1] for p in legal if p[0] == a))
        return a,b

    def write(self, op, readout):
        extra = ''
        if op == 'R' and self.formula:
            bad = mismatches(self.fn,self.obs)
            if bad:
                extra = 'Your current formula is wrong for: '+'; '.join(
                    f'a={a}, b={b} gives {self.fn(a,b) if self.fn else "nothing"} but the answer is {y}' for (a,b),y in bad[:4])
        user = self.context(readout,extra)+f'\n\nOPERATION CHOSEN: {OPS[op][0]}. {OPS[op][1]}'
        # Formula channel: the reply is started for it ("f(a,b) =") and ends at the first line break, so Qwen
        # composes only the formula. Free-running, it wrote "Let's analyze the observations..." for 48 tokens
        # and ran out before any formula (12 usable of 151 Revise tries).
        lead = 'f(a,b) =' if op in 'RS' else ''
        prompt = self.m.chat(user,lead)
        ids = self.m.tok.encode(prompt,add_special_tokens=False)
        torch.manual_seed(hash((self.rule,self.arm,self.seed,self.t)) % (2**31))
        x = torch.tensor([ids],device=self.m.model.device)
        with torch.inference_mode():
            out = self.m.model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=32 if lead else 48,do_sample=True,
                                        temperature=0.7,top_p=0.9,pad_token_id=0)
        text = self.m.tok.decode(out[0,len(ids):].tolist(),skip_special_tokens=True)
        if lead:
            return (lead+' '+text.split('\n')[0].strip()).strip()
        return text.strip() or '...'

    def step(self):
        pre_vest = self.vest()
        op,probs,layout,readout = self.choose()
        pair = self.choose_pair(readout) if op == 'T' else None
        text = f'a={pair[0]}, b={pair[1]}' if pair else (self.write(op,readout) if op != 'T' else '...')
        self.t += 1
        valid,note = True,''
        if op == 'T':
            if pair is None:
                valid,note = False,'no pair left'
            else:
                self.said[pair] = self.fn(*pair) if self.fn else None
                self.obs[pair] = self.truth(*pair)
        elif op in 'RS':
            f = extract_formula(text)
            fn = formula_fn(f) if f else None
            if fn is None:
                valid,note = False,'not a usable formula'
            else:
                self.formula,self.fn = f,fn
        shown = ' '.join(text.split())[:200]
        self.thoughts.append(shown)
        self.Z.append(self.m.embed(shown))
        acc = accuracy(self.fn,self.truth,self.reserved)
        self.log.append(dict(t=self.t,op=op,probs=probs,layout=layout,text=text,valid=valid,note=note,
                             formula=self.formula,acc=acc,n_obs=len(self.obs),
                             wrong=len(mismatches(self.fn,self.obs)) if self.formula else None,
                             vest=self.vest(),pre_vest=pre_vest))

    def run(self):
        while self.t < self.steps:
            self.step()
        return dict(rule=RULES[self.rule],rule_index=self.rule,arm=self.arm,seed=self.seed,steps=self.log,
                    reserved=self.reserved)

def _boot(xs, rng, boots=2000):
    if not xs:
        return float('nan'),float('nan'),float('nan')
    bs = sorted(mean(rng.choice(xs) for _ in xs) for _ in range(boots))
    return mean(xs),bs[int(.025*boots)],bs[int(.975*boots)-1]

def curve(ep):
    return [s['acc'] for s in ep['steps']]

def summary(episodes, seed=0):
    rng = random.Random(seed)
    arms = list(dict.fromkeys(e['arm'] for e in episodes))
    key = lambda e: (e['rule_index'],e['seed'])
    by = {a:{key(e):e for e in episodes if e['arm'] == a} for a in arms}
    lines = ['accuracy = share of the 20 reserved pairs the CURRENT formula gets exactly right; mean = average over the 16 steps',
             f"{'arm':8} {'eps':>4} {'final':>6} {'mean':>6} {'solved':>7} {'invalid':>8}  Test Revise Start Reflect"]
    for a in arms:
        es = list(by[a].values())
        ops = [s['op'] for e in es for s in e['steps']]
        lines.append(f"{a:8} {len(es):4d} {mean(curve(e)[-1] for e in es):6.2f} {mean(mean(curve(e)) for e in es):6.2f} "
                     f"{mean(float(curve(e)[-1] == 1.0) for e in es):7.2f} "
                     f"{mean(float(not s['valid']) for e in es for s in e['steps']):8.2f}  "
                     + '  '.join(f"{ops.count(o)/len(ops):5.2f}" for o in ORDER))
    lines.append('')
    def paired(a,b,f):
        ks = [k for k in by[a] if k in by[b]]
        return _boot([f(by[a][k])-f(by[b][k]) for k in ks],rng)
    for a,b in (('qwen','random'),('told','qwen'),('cycle','qwen'),('cycle','random'),('predictive','qwen'),('protected','predictive'),('protected','cycle')):
        if a in by and b in by:
            m,lo,hi = paired(a,b,lambda e: mean(curve(e)))
            f,flo,fhi = paired(a,b,lambda e: curve(e)[-1])
            lines.append(f'{a:6} minus {b:6}  mean accuracy {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   final {f:+.3f} [{flo:+.3f}, {fhi:+.3f}]')
    return '\n'.join(lines)

def calibration(episodes, horizon=3, seed=0):
    """Is an alarm followed by less progress? Per episode: P(accuracy rises within `horizon` steps) at alarm
    steps minus at calm steps. Only episodes with both, only steps that are not already solved."""
    rng = random.Random(seed)
    gaps,n_a,n_c = [],0,0
    for e in episodes:
        a,c = [],[]
        s = e['steps']
        for i in range(len(s)-horizon):
            if s[i]['acc'] >= 1.0:
                continue
            rises = float(max(x['acc'] for x in s[i+1:i+1+horizon]) > s[i]['acc'])
            (a if s[i]['vest']['alarm'] else c).append(rises)
        n_a += len(a); n_c += len(c)
        if a and c:
            gaps.append(mean(a)-mean(c))
    m,lo,hi = _boot(gaps,rng)
    verdict = ('alarm steps ARE followed by less progress' if hi < 0 else
               'alarm steps are followed by MORE progress (it does not mean stuck)' if lo > 0 else
               'alarm does not predict progress either way')
    return (f'calibration: P(accuracy rises within {horizon} steps | alarm) minus P(... | calm) = {m:+.2f} [{lo:+.2f}, {hi:+.2f}] '
            f'over {len(gaps)} episodes with both ({n_a} alarm steps, {n_c} calm steps)\n  -> {verdict}')

def knowledge(episodes):
    """Best accuracy ever reached, final, and knowledge loss = best - final. A solve is accuracy 1.0 on the reserved
    pairs at some step; lost = solved earlier but not at the end."""
    lines = ['knowledge retention (best = highest accuracy at any step; loss = best minus final)',
             f"{'arm':10} {'eps':>4} {'best':>6} {'final':>6} {'loss':>6} {'solved':>7} {'lost it':>8} {'first solve':>12}"]
    for a in dict.fromkeys(e['arm'] for e in episodes):
        es = [e for e in episodes if e['arm'] == a]
        best = [max(curve(e)) for e in es]
        fin = [curve(e)[-1] for e in es]
        solved = [e for e in es if max(curve(e)) == 1.0]
        first = [next(i for i,x in enumerate(curve(e)) if x == 1.0) for e in solved]
        lines.append(f"{a:10} {len(es):4d} {mean(best):6.2f} {mean(fin):6.2f} {mean(b-f for b,f in zip(best,fin)):6.2f} "
                     f"{len(solved):7d} {sum(curve(e)[-1] < 1.0 for e in solved):8d} {(f'{mean(first):.1f}' if first else '-'):>12}")
    return '\n'.join(lines)

def chance_line(episodes):
    first = [e['steps'][0]['acc'] for e in episodes if e['steps'][0]['formula']]
    return (f'formulas written on step 1 (any arm): {len(first)} usable, mean accuracy {mean(first):.2f} '
            f'(a random formula scores about 0.05-0.10)') if first else 'no usable formula was written on step 1'

def report(episodes):
    return '\n\n'.join([summary(episodes),knowledge(episodes),calibration(episodes),chance_line(episodes)])

PAGE = '''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Discover</title><style>
:root{--bg:#fff;--fg:#1a1a1a;--mute:#666;--line:#ddd;--a:#2a6fdb;--b:#d9822b;--c:#c0392b;--ok:#2a8a4a}
@media(prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e6e6e6;--mute:#999;--line:#333;--a:#6aa3ff;--b:#f0a458;--c:#ff7a6b;--ok:#5fcf84}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:960px;margin:auto}
select{background:var(--bg);color:var(--fg);border:1px solid var(--line);padding:4px}canvas{width:100%;height:200px;border:1px solid var(--line)}
.row{padding:6px 0;border-bottom:1px solid var(--line)}.op{font-weight:600}.bad{color:var(--c)}.mute{color:var(--mute)}code{font-family:ui-monospace,monospace}
</style><h2>Discover</h2><p class=mute>Accuracy of the model's current formula on 20 reserved pairs, step by step. Red dots: vestibule alarm.</p>
<p><select id=ep></select></p><canvas id=cv></canvas><p id=meta class=mute></p><div id=rows></div>
<script>const E=__DATA__;const NAMES={T:'Test',R:'Revise',S:'Start over',W:'Reflect'};
const $=id=>document.getElementById(id);$('ep').innerHTML=E.map((e,i)=>`<option value=${i}>${e.arm} · rule ${e.rule} · seed ${e.seed}</option>`).join('');
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v)}
function draw(){const e=E[$('ep').value],c=$('cv'),r=devicePixelRatio||1;c.width=c.clientWidth*r;c.height=200*r;const x=c.getContext('2d');x.scale(r,r);
const w=c.clientWidth,h=200,S=e.steps;x.strokeStyle=css('--line');x.strokeRect(0,0,w,h);x.strokeStyle=css('--a');x.lineWidth=2;x.beginPath();
S.forEach((s,i)=>{const X=10+i/(S.length-1||1)*(w-20),Y=h-10-s.acc*(h-20);i?x.lineTo(X,Y):x.moveTo(X,Y)});x.stroke();
S.forEach((s,i)=>{const X=10+i/(S.length-1||1)*(w-20),Y=h-10-s.acc*(h-20);x.fillStyle=s.vest.alarm?css('--c'):css('--a');x.beginPath();x.arc(X,Y,s.vest.alarm?5:3,0,7);x.fill()});
$('meta').textContent='hidden rule: '+e.rule+' · final accuracy '+S[S.length-1].acc.toFixed(2);
$('rows').innerHTML=S.map(s=>`<div class=row><span class=op>${s.t} ${NAMES[s.op]}</span> ${s.valid?'':'<span class=bad>('+s.note+')</span>'} acc ${s.acc.toFixed(2)} · ${s.vest.state}${s.vest.alarm?' <span class=bad>alarm</span>':''}<br><code>${s.text.replace(/</g,'&lt;')}</code></div>`).join('')}
$('ep').onchange=draw;addEventListener('resize',draw);draw();</script>'''

def write_view(episodes, path):
    slim = [dict(rule=e['rule'],arm=e['arm'],seed=e['seed'],
                 steps=[dict(t=s['t'],op=s['op'],text=s['text'],valid=s['valid'],note=s['note'],acc=s['acc'],
                             vest=dict(state=s['vest']['state'],alarm=s['vest']['alarm'])) for s in e['steps']])
            for e in episodes]
    Path(path).write_text(PAGE.replace('__DATA__',json.dumps(slim)),encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=tb.DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--rules',type=int,default=len(RULES),help='how many of the 12 hidden rules')
    p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--arms',nargs='+',default=['qwen','told','random','cycle','predictive','protected'])
    a = p.parse_args()
    model,tok = tb.load(a)
    mind = tb.Mind(model,tok)
    out = Path('runs')/(time.strftime('%Y%m%d-%H%M%S')+'-discover')
    out.mkdir(parents=True)
    eps = []
    for r in range(a.rules):
        for seed in range(a.seeds):
            for arm in a.arms:
                e = Episode(mind,r,arm,seed,a.steps).run()
                eps.append(e)
                (out/'trace.json').write_text(json.dumps(eps))
                print(f"{arm:7} rule {RULES[r]:20} seed {seed} ops {''.join(s['op'] for s in e['steps'])} "
                      f"acc {' '.join(f'{x:.1f}' for x in curve(e)[::3])}",flush=True)
    text = report(eps)
    print(text)
    (out/'report.txt').write_text(text+'\n',encoding='utf-8')
    write_view(eps,out/'view.html')
    print('Saved to',out)

if __name__=='__main__':
    main()
