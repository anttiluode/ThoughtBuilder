"""ThoughtBuilder v2: a frozen model develops an idea by choosing operations in thought space.

Three things persist at three speeds:
  GOAL      pinned in every prompt, never leaves
  WINDOW    the last few thoughts as text; older ones drop out of the prompt
  VESTIBULE the model's own states for every thought, kept as vectors, never as text

Each step the model picks ONE operation by scoring a single letter, then writes one sentence.
The letter-to-operation layout is shuffled at every step, so a taste for a letter or a menu
position cannot pass for a taste for an operation.

The vestibule tells three states apart (over the last `span` thoughts):
  still        travel is tiny: the same thing again and again
  circling     travel is real but displacement is small: C = 1 - D/L is high
  progressing  travel and displacement
New ground N = 1 - max cosine to any thought that has left the window.
Alarm = still or circling, AND N low. A candidate, not proof.

Two views of every thought are measured:
  said      the sentence encoded on its own (this drives the vestibule online)
  computed  the model's hidden states while writing it, WITH the goal and window in context,
            at several depths (recorded, never used to steer)

Arms (same goals, seeds and minimum length; Conclude is blocked before --min-steps in all arms):
  blind    sees the window only                        } unassisted
  told     also gets the vestibule reading as text     }
  random   operations drawn at random                  }
  auto     software forces Change strategy on alarm    ] assisted: kept separate on purpose
  nostick  the same operation cannot be picked twice   ]
  fresh    a thought that repeats the last is redrawn  ]  (rejected drafts are kept in the record)
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch, transformers

DEFAULT = 'Qwen/Qwen3-1.7B'
NAMES = {'A':'Continue','B':'Compare','C':'Question','D':'Recall','E':'Zoom out','F':'Change strategy','G':'Conclude'}
OPS = list(NAMES)
COMMON = {
    'B': 'Set the latest idea beside a different idea and compare them.',
    'C': 'Ask what is missing or doubtful about the latest idea.',
    'D': 'Bring back the recalled idea and connect it to the latest one.',
    'F': 'Drop the current line completely and approach the goal from a different angle.',
    'G': 'State your answer to the goal.',
}
INSTR = {
    'a': dict(COMMON, A='Go one step further along the current line.',
              E='Step back and say how the thoughts so far bear on the goal.'),
    'b': dict(COMMON, A='Add one new fact, mechanism or example that has not been mentioned yet.',
              E='Step back and name the general principle behind the thoughts so far, in words not used before.'),
}
GOALS = [
    'What do clouds and blood circulation have in common?',
    'Why do cities and trees have branching structures?',
    'How is forgetting useful for a mind?',
    'What links a river delta to a nervous system?',
]
NEUTRAL = ['The table stood by the window.', 'She opened the door and walked in.',
           'A short list was written on the paper.', 'They waited for the train to arrive.',
           'The water was cold in the morning.', 'He counted the coins twice.',
           'Several people talked in the hall.', 'The road turned left near the house.']
CFG = dict(span=5, circ=0.45, new=0.35, still=0.25)
SAME = 0.1       # a move shorter than this counts as "the same thing" (said and computed alike)
STATE_WORDS = dict(still='standing still', circ='circling', prog='progressing')

def menu(layout, wording='b'):
    return '\n'.join(f'{"ABCDEFG"[i]} {NAMES[k]}: {INSTR[wording][k]}' for i,k in enumerate(layout))

def context(goal, window, exhausted=(), readout=None):
    """window: list of (index, text). Returns the user message."""
    parts = [f'You are exploring a question one thought at a time.\nGOAL: {goal}']
    parts.append('RECENT THOUGHTS (newest last):\n'+('\n'.join(f'{i}. {t}' for i,t in window) or '(none yet)'))
    if exhausted:
        parts.append('ROUTES ALREADY GIVEN UP: '+'; '.join(exhausted))
    if readout:
        parts.append(readout)
    return '\n\n'.join(parts)

def readout_line(vest, flipped=False):
    c,n,state = vest['circ'],vest['new'],vest['state']
    if flipped:
        c,n = 1-c,1-n
        state = dict(still='prog',circ='prog',prog='circ')[state]
    return f'MENTAL VESTIBULE: {STATE_WORDS[state]}; circulation {c:.2f}, new ground {n:.2f}.'

class Mind:
    def __init__(self, model, tok, seed=0, wording='b'):
        self.model,self.tok,self.seed,self.wording = model,tok,seed,wording
        n = len(model.model.layers)
        self.layer = 2*n//3
        self.ctx_layers = sorted({min(x,n-1) for x in (9,15,18,24)})
        self.letters = {l:tok.encode(' '+l,add_special_tokens=False)[0] for l in 'ABCDEFG'}
        self.base = torch.stack([self.raw(s) for s in NEUTRAL]).mean(0)
        goal = 'Describe an ordinary scene.'
        ctx = [self.ctx_raw(self.write_prompt(context(goal,[]),'A',''),s) for s in NEUTRAL]
        self.cbase = {l:torch.stack([c[l] for c in ctx]).mean(0) for l in self.ctx_layers}

    def chat(self, user, start=''):
        return self.tok.apply_chat_template([dict(role='user',content=user)],add_generation_prompt=True,
                                            enable_thinking=False,tokenize=False)+start

    def write_prompt(self, user, op, extra):
        return self.chat(user+f'\n\nOPERATION CHOSEN: {NAMES[op]}. {INSTR[self.wording][op]} {extra}\n'
                         'Write the next thought in one sentence.')

    @torch.inference_mode()
    def op_probs(self, user, layout):
        """Probability of each operation, keyed by operation. Letters follow `layout`."""
        text = self.chat(user+'\n\nOPERATIONS:\n'+menu(layout,self.wording)+'\n\nChoose one letter.','Operation:')
        ids = self.tok.encode(text,add_special_tokens=False)
        logits = self.model(torch.tensor([ids],device=self.model.device),use_cache=False).logits[0,-1].float()
        p = torch.softmax(logits[[self.letters[l] for l in 'ABCDEFG']],0).cpu()
        return {k:float(p[i]) for i,k in enumerate(layout)}

    @torch.inference_mode()
    def ctx_raw(self, prompt, thought):
        ids = self.tok.encode(prompt,add_special_tokens=False)
        t = self.tok.encode(thought,add_special_tokens=False) or [0]
        hs = self.model.model(torch.tensor([ids+t],device=self.model.device),
                              output_hidden_states=True).hidden_states
        return {l:hs[l][0,len(ids):].float().mean(0) for l in self.ctx_layers}

    @torch.inference_mode()
    def write(self, user, op, extra='', words=80, seed=None):
        """One sentence, plus the model's own states while it wrote it (with the goal and window in context)."""
        prompt = self.write_prompt(user,op,extra)
        ids = self.tok.encode(prompt,add_special_tokens=False)
        if seed is None:
            seed,self.seed = self.seed,self.seed+1
        torch.manual_seed(seed)
        x = torch.tensor([ids],device=self.model.device)
        out = self.model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=words,do_sample=True,
                                  temperature=0.7,top_p=0.9,pad_token_id=0)
        text = self.tok.decode(out[0,len(ids):].tolist(),skip_special_tokens=True).strip()
        text = text.split('\n')[0].strip() or '...'
        text = first_sentence(text)
        raw = self.ctx_raw(prompt,text)
        return text,{l:torch.nn.functional.normalize(raw[l]-self.cbase[l],dim=0) for l in raw}

    @torch.inference_mode()
    def raw(self, text):
        ids = self.tok.encode(text,add_special_tokens=False) or [0]
        h = self.model.model(torch.tensor([ids],device=self.model.device),
                             output_hidden_states=True).hidden_states[self.layer][0].float()
        return (h[1:] if len(ids)>1 else h).mean(0)

    def embed(self, text):
        return torch.nn.functional.normalize(self.raw(text)-self.base,dim=0)

def vestibule(Z, zg, window, cfg=CFG):
    """Z: unit vectors of all thoughts so far. window: how many of them are still in the prompt."""
    goal = float(Z[-1]@zg) if Z else 0.0
    if len(Z) < 3:
        return dict(circ=0.0,new=1.0,goal=goal,alarm=False,state='prog',travel=0.0,disp=0.0)
    rec = Z[-cfg['span']:]
    travel = sum(float((rec[i]-rec[i-1]).norm()) for i in range(1,len(rec)))
    disp = float((rec[-1]-rec[0]).norm())
    still = travel < cfg['still']
    circ = 0.0 if still else 1-disp/travel
    gone = Z[:-window] if len(Z) > window else []
    new = 1-max(float(Z[-1]@g) for g in gone) if gone else 1.0
    state = 'still' if still else ('circ' if circ >= cfg['circ'] else 'prog')
    return dict(circ=circ,new=new,goal=goal,alarm=bool(state != 'prog' and new < cfg['new']),
                state=state,travel=travel,disp=disp)

def first_sentence(text):
    """Keep the first complete sentence; a cut-off tail (no closing punctuation) is dropped if a sentence precedes it."""
    for i,ch in enumerate(text):
        if ch in '.!?' and (i+1 == len(text) or text[i+1] == ' '):
            return text[:i+1]
    return text

def words(text):
    return {w.strip('.,;:!?"()').lower() for w in text.split() if len(w) > 3}

def repeats(text, previous):
    a = words(text)
    return any(text[:60] == p[:60] or (a and len(a&words(p))/len(a|words(p)) > 0.8) for p in previous)

class Run:
    """One exploration. step() advances it; prestate/choose/propose are pure so a state can be rewound."""
    def __init__(self, mind, goal, cond, steps=16, window=4, seed=0, cfg=CFG, min_steps=8, fixed_menu=False):
        self.m,self.goal,self.cond,self.steps,self.window = mind,goal,cond,steps,window
        self.seed,self.cfg,self.min_steps,self.fixed = seed,cfg,min_steps,fixed_menu
        self.rng = random.Random(seed)
        mind.seed = seed*1000
        self.zg = mind.embed(goal)
        self.thoughts,self.Z,self.C,self.log,self.exhausted = [],[],[],[],[]
        self.t,self.prev_op = 0,None
        first,c = mind.write(context(goal,[]),'A','This is the first thought.')
        self._add(first,c,dict(t=0,op='-',probs=None,window=[],exhausted=[],recalled=None,rejected=[],pre=None))

    def _add(self, thought, c, entry):
        self.thoughts.append(thought); self.Z.append(self.m.embed(thought)); self.C.append(c)
        i = len(self.Z)-1
        entry.update(thought=thought,vest=vestibule(self.Z,self.zg,self.window,self.cfg),
                     said_move=float((self.Z[i]-self.Z[i-1]).norm()) if i else 0.0,
                     ctx_move={l:(float((c[l]-self.C[i-1][l]).norm()) if i else 0.0) for l in c},
                     ctx_new={l:(1-max(float(c[l]@self.C[j][l]) for j in range(i)) if i else 1.0) for l in c})
        self.log.append(entry)

    def prestate(self):
        """Everything the model sees BEFORE it chooses."""
        vest = self.log[-1]['vest']
        n = len(self.thoughts)
        shown = [(i,self.thoughts[i]) for i in range(max(0,n-self.window),n)]
        readout = readout_line(vest) if self.cond == 'told' else None
        return dict(shown=shown,exhausted=list(self.exhausted),vest=vest,readout=readout,t=self.t+1)

    def layout(self, t):
        if self.fixed:
            return list(OPS)
        return random.Random(f'{self.seed}-{t}').sample(OPS,len(OPS))

    def choose(self, pre):
        layout = self.layout(pre['t'])
        probs = self.m.op_probs(context(self.goal,pre['shown'],pre['exhausted'],pre['readout']),layout)
        cand = list(OPS)
        if pre['t'] < self.min_steps:
            cand.remove('G')
        if self.cond == 'nostick' and self.prev_op in cand and len(cand) > 1:
            cand.remove(self.prev_op)
        if pre['t'] >= self.steps:
            op = 'G'
        elif self.cond == 'random':
            op = self.rng.choice([k for k in cand if k != 'G'])
        else:
            op = max(cand,key=probs.get)
        if self.cond == 'auto' and pre['vest']['alarm'] and op != 'G':
            op = 'F'
        return op,probs,layout

    def propose(self, op, pre, seed=None, redraw=False):
        """Write the next thought for `op` from the pre-state. Changes nothing in the run."""
        shown,ex,extra,recalled = pre['shown'],pre['exhausted'],'',None
        if op == 'D' and len(self.thoughts) > self.window:
            old = range(len(self.thoughts)-self.window)
            recalled = max(old,key=lambda i: float(self.Z[i]@self.zg))
            shown = [(recalled,self.thoughts[recalled])]+shown
            extra = f'Recalled idea is number {recalled}.'
        if op == 'F':
            ex = (ex+[' '.join(self.thoughts[-1].split()[:8])+'...'])[-3:]
        user = context(self.goal,shown,ex,pre['readout'])
        thought,c = self.m.write(user,op,extra,seed=seed)
        rejected = []
        while redraw and len(rejected) < 3 and repeats(thought,[t for _,t in pre['shown']]):
            rejected.append(thought)
            thought,c = self.m.write(user,op,extra,seed=(self.seed*7919+self.t*101 if seed is None else seed)+17*len(rejected)+1000003)
        return dict(thought=thought,c=c,recalled=recalled,exhausted=ex,window=[i for i,_ in shown],rejected=rejected)

    def step(self):
        pre = self.prestate()
        op,probs,layout = self.choose(pre)
        prop = self.propose(op,pre,redraw=self.cond == 'fresh')
        self.t += 1; self.prev_op = op; self.exhausted = prop['exhausted']
        self._add(prop['thought'],prop['c'],dict(t=self.t,op=op,probs=probs,layout=layout,
            window=prop['window'],exhausted=list(prop['exhausted']),recalled=prop['recalled'],
            rejected=prop['rejected'],pre=dict(shown=pre['shown'],exhausted=pre['exhausted'],vest=pre['vest'])))
        return op

    def result(self):
        X = torch.stack(self.Z)
        X = X-X.mean(0)
        xy = X@torch.linalg.svd(X,full_matrices=False).Vh[:2].T if len(self.Z) > 2 else torch.zeros(len(self.Z),2)
        return dict(goal=self.goal,cond=self.cond,seed=self.seed,steps=self.log,xy=xy.tolist())

def episode(mind, goal, cond, steps=16, window=4, seed=0, cfg=CFG, min_steps=8, fixed_menu=False):
    run = Run(mind,goal,cond,steps,window,seed,cfg,min_steps,fixed_menu)
    while run.t < steps and run.step() != 'G':
        pass
    return run.result()

def summarize(episodes, window=4):
    out = {}
    for cond in dict.fromkeys(e['cond'] for e in episodes):
        rows = []
        for e in (x for x in episodes if x['cond'] == cond):
            s = e['steps'][1:]
            body = [x for x in e['steps'] if x['t'] >= window and x['op'] != 'G']
            alarm = [x for x in s if x['pre']['vest']['alarm']]
            rows.append(dict(
                n=len(s), new=mean(x['vest']['new'] for x in body) if body else float('nan'),
                goal=mean(x['vest']['goal'] for x in body) if body else float('nan'),
                stuck=mean(x['vest']['alarm'] for x in body) if body else float('nan'),
                escape=mean(not x['vest']['alarm'] for x in alarm) if alarm else float('nan'),
                F=mean(x['op'] == 'F' for x in s) if s else 0, E=mean(x['op'] == 'E' for x in s) if s else 0))
        def avg(k):
            v = [r[k] for r in rows if r[k] == r[k]]
            return mean(v) if v else float('nan')
        out[cond] = {k:avg(k) for k in ('n','new','goal','stuck','escape','F','E')}
        out[cond]['episodes'] = len(rows)
    return out

def report(stats):
    lines = ['new = new ground after warm-up; goal = closeness to the goal; stuck = share of thoughts in the alarm state',
             'escape = share of alarm steps whose thought left the alarm state; F, E = share of steps choosing Change strategy / Zoom out',
             'arms: blind, told, random are unassisted; auto, nostick and fresh are assisted controls','',
             f"{'arm':8} {'eps':>4} {'len':>5} {'new':>6} {'goal':>6} {'stuck':>6} {'escape':>7} {'F':>5} {'E':>5}"]
    for c,v in stats.items():
        lines.append(f"{c:8} {v['episodes']:4d} {v['n']:5.1f} {v['new']:6.3f} {v['goal']:6.3f} {v['stuck']:6.3f} "
                     f"{v['escape']:7.2f} {v['F']:5.2f} {v['E']:5.2f}")
    return '\n'.join(lines)

def ctx_table(episodes):
    """Spoken words against the computed state. Repeating = moved less than SAME since the last thought."""
    layers = sorted({int(l) for e in episodes for s in e['steps'][1:] for l in s['ctx_move']})
    lines = ['spoken (the sentence) against computed (hidden states with the goal and window in context)',
             f'repeating = moved less than {SAME} since the previous thought; the threshold is a guess, medians below','']
    steps = [s for e in episodes for s in e['steps'][1:]]
    for l in layers:
        k = str(l) if str(l) in steps[0]['ctx_move'] else l
        a = sum(s['said_move'] < SAME and s['ctx_move'][k] < SAME for s in steps)
        b = sum(s['said_move'] < SAME and s['ctx_move'][k] >= SAME for s in steps)
        c = sum(s['said_move'] >= SAME and s['ctx_move'][k] < SAME for s in steps)
        d = sum(s['said_move'] >= SAME and s['ctx_move'][k] >= SAME for s in steps)
        med = sorted(s['ctx_move'][k] for s in steps)[len(steps)//2]
        lines.append(f'block {l:2d}: repeating+repeating {a:4d} | words repeat, inside moves {b:4d} | '
                     f'words change, inside repeats {c:4d} | both change {d:4d}   (median inside move {med:.2f})')
    lines.append(f"median spoken move {sorted(s['said_move'] for s in steps)[len(steps)//2]:.2f}")
    return '\n'.join(lines)

def load(args):
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
            attn_implementation='sdpa').to(args.device).eval().requires_grad_(False)
    return model,tok

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--min-steps',type=int,default=8)
    p.add_argument('--window',type=int,default=4)
    p.add_argument('--goals',type=int,choices=range(1,5),default=4)
    p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--wording',choices=sorted(INSTR),default='b')
    p.add_argument('--fixed-menu',action='store_true',help='keep letters in A-G order (v1 behaviour)')
    p.add_argument('--conds',nargs='+',default=['blind','told','random','auto','nostick','fresh'])
    args = p.parse_args()
    print('Loading',args.model,args.device,flush=True)
    model,tok = load(args)
    mind = Mind(model,tok,wording=args.wording)
    out = Path('runs')/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(vars(args),cfg=CFG,torch=torch.__version__,
        transformers=transformers.__version__),indent=2))
    episodes = []
    for goal in GOALS[:args.goals]:
        for seed in range(args.seeds):
            for cond in args.conds:
                e = episode(mind,goal,cond,args.steps,args.window,seed,CFG,args.min_steps,args.fixed_menu)
                episodes.append(e)
                (out/'trace.json').write_text(json.dumps(episodes))
                print(f"{cond:7} seed {seed} {goal[:34]:34} ops {''.join(x['op'] for x in e['steps'])}",flush=True)
    text = report(summarize(episodes,args.window))+'\n\n'+ctx_table(episodes)
    print(text)
    (out/'report.txt').write_text(text+'\n',encoding='utf-8')
    try:
        from view import write_view
        write_view(episodes,out/'view.html')
    except Exception as err:
        print('viewer not written:',err)
    print('\nSaved to',out,'- open view.html in a browser')

if __name__=='__main__':
    main()
