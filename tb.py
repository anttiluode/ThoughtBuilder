"""ThoughtBuilder: a frozen model develops an idea by choosing operations in thought space.

Three things persist at three speeds:
  GOAL      pinned in every prompt, never leaves
  WINDOW    the last few thoughts as text; older ones drop out of the prompt
  VESTIBULE the model's own hidden states for every thought, kept as vectors, never as text

Each step the model picks ONE operation by scoring a single letter (no generated reasoning),
then writes one sentence. The vestibule measures, from the hidden states of the thoughts:
  travel L = sum |z_i - z_(i-1)|, displacement D = |z_n - z_0|, circulation C = 1 - D/L
  new ground N = 1 - max cosine to any thought that has already left the window
An alarm is C high AND N low: moving a lot, going nowhere. Alarm is a candidate, not proof.

Conditions (same goals, same seeds):
  blind   sees the window only
  told    also gets the vestibule reading as a line of text
  auto    software overrides the choice with Change strategy whenever the alarm is on
  random  operations drawn at random
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch, transformers

DEFAULT = 'Qwen/Qwen3-1.7B'
OPS = {
    'A': ('Continue', 'Go one step further along the current line.'),
    'B': ('Compare', 'Set the latest idea beside a different idea and compare them.'),
    'C': ('Question', 'Ask what is missing or doubtful about the latest idea.'),
    'D': ('Recall', 'Bring back the recalled idea and connect it to the latest one.'),
    'E': ('Zoom out', 'Step back and say how the thoughts so far bear on the goal.'),
    'F': ('Change strategy', 'Drop the current line completely and approach the goal from a different angle.'),
    'G': ('Conclude', 'State your answer to the goal.'),
}
LEAVE = 'EF'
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

def menu():
    return '\n'.join(f'{k} {v[0]}: {v[1]}' for k,v in OPS.items())

def context(goal, window, exhausted=(), readout=None):
    """window: list of (index, text). Returns the user message."""
    parts = [f'You are exploring a question one thought at a time.\nGOAL: {goal}']
    parts.append('RECENT THOUGHTS (newest last):\n'+('\n'.join(f'{i}. {t}' for i,t in window) or '(none yet)'))
    if exhausted:
        parts.append('ROUTES ALREADY GIVEN UP: '+'; '.join(exhausted))
    if readout:
        parts.append(readout)
    return '\n\n'.join(parts)

def readout_line(c, n, cfg, flipped=False):
    if flipped:
        c,n = 1-c,1-n
    return (f"MENTAL VESTIBULE: circulation {c:.2f} ({'high' if c>=cfg['circ'] else 'low'}), "
            f"new ground {n:.2f} ({'low' if n<cfg['new'] else 'high'}).")

class Mind:
    def __init__(self, model, tok, seed=0):
        self.model,self.tok = model,tok
        self.layer = 2*len(model.model.layers)//3
        self.ops = {k:tok.encode(' '+k,add_special_tokens=False)[0] for k in OPS}
        self.base = None
        self.seed = seed
        self.base = torch.stack([self.raw(s) for s in NEUTRAL]).mean(0)

    def chat(self, user, start=''):
        text = self.tok.apply_chat_template([dict(role='user',content=user)],add_generation_prompt=True,
                                            enable_thinking=False,tokenize=False)
        return text+start

    @torch.inference_mode()
    def op_probs(self, user):
        ids = self.tok.encode(self.chat(user+'\n\nOPERATIONS:\n'+menu()+'\n\nChoose one letter.','Operation:'),
                              add_special_tokens=False)
        logits = self.model(torch.tensor([ids],device=self.model.device),use_cache=False).logits[0,-1].float()
        return torch.softmax(logits[list(self.ops.values())],0).cpu()

    @torch.inference_mode()
    def write(self, user, op, extra='', words=40):
        ask = f'\n\nOPERATION CHOSEN: {OPS[op][0]}. {OPS[op][1]} {extra}\nWrite the next thought in one sentence.'
        ids = self.tok.encode(self.chat(user+ask),add_special_tokens=False)
        torch.manual_seed(self.seed)
        x = torch.tensor([ids],device=self.model.device)
        out = self.model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=words,do_sample=True,
                                  temperature=0.7,top_p=0.9,pad_token_id=0)
        text = self.tok.decode(out[0,len(ids):].tolist(),skip_special_tokens=True).strip()
        self.seed += 1
        return (text.split('\n')[0].strip() or '...')

    @torch.inference_mode()
    def raw(self, text):
        ids = self.tok.encode(text,add_special_tokens=False) or [0]
        h = self.model.model(torch.tensor([ids],device=self.model.device),
                             output_hidden_states=True).hidden_states[self.layer][0].float()
        return (h[1:] if len(ids)>1 else h).mean(0)

    def embed(self, text):
        return torch.nn.functional.normalize(self.raw(text)-self.base,dim=0)

def vestibule(Z, zgoal, window, cfg):
    """Z: unit vectors of all thoughts so far. window: how many of them are still in the prompt."""
    n = cfg['span']
    if len(Z) < 3:
        return dict(circ=0.0,new=1.0,goal=float(Z[-1]@zgoal) if Z else 0.0,alarm=False)
    recent = Z[-n:]
    travel = sum(float((recent[i]-recent[i-1]).norm()) for i in range(1,len(recent)))
    disp = float((recent[-1]-recent[0]).norm())
    circ = 1-disp/(travel+1e-6)
    gone = Z[:-window] if len(Z) > window else []
    new = 1-max(float(Z[-1]@g) for g in gone) if gone else 1.0
    return dict(circ=circ,new=new,goal=float(Z[-1]@zgoal),alarm=bool(circ>=cfg['circ'] and new<cfg['new']))

CFG = dict(span=5,circ=0.45,new=0.35)

def episode(mind, goal, cond, steps=16, window=4, seed=0, cfg=CFG):
    rng = random.Random(seed)
    mind.seed = seed*1000
    zg = mind.embed(goal)
    thoughts,Z,log,exhausted = [],[],[],[]
    first = mind.write(context(goal,[]),'A','This is the first thought.')
    thoughts.append(first); Z.append(mind.embed(first))
    log.append(dict(t=0,op='-',probs=None,thought=first,window=[],exhausted=[],
                    vest=vestibule(Z,zg,window,cfg)))
    for t in range(1,steps+1):
        vest = log[-1]['vest']
        shown = [(i,thoughts[i]) for i in range(max(0,len(thoughts)-window),len(thoughts))]
        recalled = None
        readout = readout_line(vest['circ'],vest['new'],cfg) if cond=='told' else None
        user = context(goal,shown,exhausted,readout)
        probs = mind.op_probs(user)
        letters = list(OPS)
        if cond=='random':
            op = rng.choice(letters[:-1])
        else:
            op = letters[int(probs.argmax())]
        if cond=='auto' and vest['alarm']:
            op = 'F'
        if t==steps:
            op = 'G'
        extra = ''
        if op=='D' and len(thoughts)>window:
            old = [i for i in range(len(thoughts)-window)]
            recalled = max(old,key=lambda i: float(Z[i]@zg))
            shown = [(recalled,thoughts[recalled])]+shown
            user = context(goal,shown,exhausted,readout)
            extra = f'Recalled idea is number {recalled}.'
        if op=='F':
            exhausted.append(' '.join(thoughts[-1].split()[:8])+'...')
            exhausted[:] = exhausted[-3:]
            user = context(goal,shown,exhausted,readout)
        thought = mind.write(user,op,extra)
        thoughts.append(thought); Z.append(mind.embed(thought))
        log.append(dict(t=t,op=op,probs=[round(float(p),4) for p in probs],thought=thought,
                        window=[i for i,_ in shown],exhausted=list(exhausted),recalled=recalled,
                        shown_before=[x[1] for x in shown],
                        vest=vestibule(Z,zg,window,cfg),vest_before=vest))
        if op=='G':
            break
    X = torch.stack(Z)
    X = X-X.mean(0)
    xy = (X@torch.linalg.svd(X,full_matrices=False).Vh[:2].T) if len(Z)>2 else torch.zeros(len(Z),2)
    return dict(goal=goal,cond=cond,steps=log,xy=xy.tolist())

def summarize(episodes):
    out = {}
    for cond in dict.fromkeys(e['cond'] for e in episodes):
        es = [e for e in episodes if e['cond']==cond]
        rows = []
        for e in es:
            s = e['steps'][1:]
            alarms = [i for i,x in enumerate(s) if x['vest_before']['alarm']]
            left = sum(s[i]['op'] in LEAVE for i in alarms)
            rows.append(dict(
                new=mean(x['vest']['new'] for x in e['steps']),
                goal=mean(x['vest']['goal'] for x in e['steps']),
                alarms=len(alarms), left=left/len(alarms) if alarms else float('nan'),
                leave_rate=mean(x['op'] in LEAVE for x in s) if s else 0,
                stuck=sum(x['vest']['alarm'] for x in e['steps'])))
        def avg(k):
            v = [r[k] for r in rows if r[k]==r[k]]
            return mean(v) if v else float('nan')
        out[cond] = {k:avg(k) for k in ('new','goal','alarms','left','leave_rate','stuck')}
        out[cond]['n'] = len(es)
    return out

def report(stats):
    lines = ['new ground (higher = fewer repeats) | goal = closeness to the goal, kept high = intention preserved',
             'alarms = steps that began with the loop alarm on | left = share of those where it then zoomed out or changed strategy',
             'stuck = thoughts that ended in the alarm state (lower = less time going round in circles)','',
             f"{'condition':8} {'new':>6} {'goal':>6} {'alarms':>7} {'left':>6} {'stuck':>6} {'leave%':>7}"]
    for c,v in stats.items():
        lines.append(f"{c:8} {v['new']:6.3f} {v['goal']:6.3f} {v['alarms']:7.2f} {v['left']:6.2f} "
                     f"{v['stuck']:6.2f} {v['leave_rate']:7.2f}")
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
    p.add_argument('--window',type=int,default=4)
    p.add_argument('--goals',type=int,choices=range(1,5),default=4)
    p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--conds',nargs='+',default=['blind','told','auto','random'])
    args = p.parse_args()
    print('Loading',args.model,args.device,flush=True)
    model,tok = load(args)
    mind = Mind(model,tok)
    out = Path('runs')/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(vars(args),cfg=CFG,torch=torch.__version__,
        transformers=transformers.__version__),indent=2))
    episodes = []
    for goal in GOALS[:args.goals]:
        for seed in range(args.seeds):
            for cond in args.conds:
                e = episode(mind,goal,cond,args.steps,args.window,seed)
                e['seed'] = seed
                episodes.append(e)
                (out/'trace.json').write_text(json.dumps(episodes))
                ops = ''.join(x['op'] for x in e['steps'])
                print(f'{cond:6} seed {seed} {goal[:38]:38} ops {ops}',flush=True)
    text = report(summarize(episodes))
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
