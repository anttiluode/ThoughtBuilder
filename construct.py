"""Build and test a map of seven unknown signal relays. See CONSTRUCTION.md."""
import argparse, itertools, json, random, threading, time
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

INPUTS = ['Light', 'Heat', 'Tide', 'Flux']
WORLDS = ['Vesper', 'Lyra', 'Orion', 'Mira', 'Solace', 'Altair', 'Elara']
RULES = [(i,j,k) for i,j in itertools.combinations(range(4),2) for k in ('AND','OR','XOR')]
TEST = [4,6,8,9,13,14]
TRAIN = sorted(set(range(1,16))-set(TEST))
ROOT = Path(__file__).resolve().parent

def describe(r):
    i,j,k = RULES[r]
    return f'{INPUTS[i]} {k} {INPUTS[j]}'

def signals(x):
    return ' + '.join(n for i,n in enumerate(INPUTS) if x & 1<<i) or 'None'

def predict(r,x):
    i,j,k = RULES[r]
    a,b = (x>>i)&1, (x>>j)&1
    return {'AND':a&b,'OR':a|b,'XOR':a^b}[k]

def balance(pool,x):
    yes = sum(predict(r,x) for r in pool)
    return min(yes,len(pool)-yes)

def menu(pool,seen,rng):
    # Offer informative tests, spreading slots across unresolved worlds.
    choices = []
    for w,rs in enumerate(pool):
        if len(rs)==1:
            continue
        xs = [x for x in TRAIN if x not in seen[w] and balance(rs,x)]
        rng.shuffle(xs)
        choices.extend((i,w,x) for i,x in enumerate(xs))
    rng.shuffle(choices)
    choices.sort(key=lambda t:t[0])
    out = [(w,x) for _,w,x in choices[:6]]
    rng.shuffle(out)
    return out

class Qwen:
    def __init__(self,args):
        import torch, tb
        self.torch = torch
        args.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model,self.tok = tb.load(args)
        self.ids = []
        for c in 'ABCDEFGHIJKLMNOPQR':
            ids = self.tok.encode(' '+c,add_special_tokens=False)
            if len(ids)!=1:
                raise ValueError('Need single-token spaced letters')
            self.ids.append(ids[0])
        assert len(set(self.ids))==18

    def choose(self,question,options):
        if len(options)==1:
            return 0
        prompt = ('Each relay lights under one fixed rule about two active signals. AND means both, '
                  'OR means either or both, XOR means exactly one. Unlisted signals are off.\n'
                  +question+'\n'+'\n'.join(f'{chr(65+i)}. {s}' for i,s in enumerate(options))
                  +'\nChoose one letter.')
        text = self.tok.apply_chat_template([dict(role='user',content=prompt)],
                add_generation_prompt=True,enable_thinking=False,tokenize=False)+'Answer:'
        x = self.torch.tensor([self.tok.encode(text,add_special_tokens=False)],device=self.model.device)
        with self.torch.inference_mode():
            logits = self.model(x,use_cache=False).logits[0,-1]
            return int(logits[self.ids[:len(options)]].argmax())

def run(seed,policy,budget,brain=None,emit=None):
    rng = random.Random(seed)
    truth = rng.sample(range(18),7)
    guesses = [rng.randrange(18) for _ in WORLDS]
    pool = [list(range(18)) for _ in WORLDS]
    seen = [{} for _ in WORLDS]
    events = []
    data = dict(version=1,seed=seed,policy=policy,budget=budget,worlds=WORLDS,inputs=INPUTS,
                rules=[describe(r) for r in range(18)],test=TEST,events=events,done=False)
    def snapshot(**extra):
        # Only the evaluator sees test labels. Even the scores are withheld from the policy.
        hits = sum(predict(g,x)==predict(t,x) for g,t in zip(guesses,truth) for x in TEST)
        events.append(dict(hits=hits,guesses=guesses[:],left=list(map(len,pool)),**extra))
        if emit:
            emit(data)
    snapshot()
    for step in range(budget):
        options = menu(pool,seen,rng)
        if not options:
            break
        if policy=='qwen':
            notes=[]
            for w in sorted(set(w for w,x in options)):
                evidence = '; '.join(f'{signals(x)}: {y}' for x,y in seen[w].items()) or 'none'
                notes.append(f'{WORLDS[w]}: {evidence}. Current guess: {describe(guesses[w])}. '
                             f'{len(pool[w])} possibilities.')
            pick=brain.choose('Discover all seven rules with few tests. 1 = lit, 0 = dark.\n'
                +'\n'.join(notes)+'\nWhich test would most reduce uncertainty?',
                [f'{WORLDS[w]} with {signals(x)}' for w,x in options])
        elif policy=='split':
            pick=max(range(len(options)),key=lambda i:balance(pool[options[i][0]],options[i][1]))
        else:
            pick=rng.randrange(len(options))
        w,x=options[pick]
        old=guesses[w]
        forecast=predict(old,x)
        y=predict(truth[w],x)
        seen[w][x]=y
        pool[w]=[r for r in pool[w] if predict(r,x)==y]
        candidates=pool[w][:]
        rng.shuffle(candidates)
        if policy=='qwen':
            notes='; '.join(f'{signals(a)}: {b}' for a,b in seen[w].items())
            idx=brain.choose(f'{WORLDS[w]} observations (1 = lit): {notes}. Previous guess: '
                f'{describe(old)}. Which surviving rule should predict future signals?',
                [describe(r) for r in candidates])
            guesses[w]=candidates[idx]
        elif old not in candidates:
            guesses[w]=candidates[0]
        snapshot(w=w,x=x,signals=signals(x),forecast=forecast,actual=y,old=old,
                 choices=options,pick=pick,candidates=candidates)
    data.update(done=True,truth=truth)
    if emit:
        emit(data)
    return data

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',choices=['qwen','random','split'],default='qwen')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=42)
    p.add_argument('--model',default='Qwen/Qwen3-1.7B')
    p.add_argument('--device')
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    if a.steps<1:
        p.error('steps must be positive')
    folder=ROOT/'runs'/time.strftime('%Y%m%d-%H%M%S-construction')
    folder.mkdir(parents=True)
    live=ROOT/'construction-live.json'
    if a.live:
        class Handler(SimpleHTTPRequestHandler):
            def __init__(self,*args,**kw):
                super().__init__(*args,directory=str(ROOT),**kw)
            def log_message(self,*args): pass
        server=ThreadingHTTPServer(('127.0.0.1',8019),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
    def emit(d):
        if a.live:
            save(live,d)
        if not d['done']:
            e=d['events'][-1]
            print(len(d['events'])-1,'tests |',e['hits'],'/ 42 |',e['left'].count(1),'identified')
            if a.live and len(d['events'])==1:
                print('http://127.0.0.1:8019/?live')
            if a.live:
                time.sleep(1)
    brain=Qwen(a) if a.policy=='qwen' else None
    for policy in dict.fromkeys([a.policy,'random','split']):
        d=run(a.seed,policy,a.steps,brain,emit if policy==a.policy else None)
        d['model']=a.model if policy=='qwen' else None
        save(folder/(policy+'.json'),d)
        es=d['events']
        print(policy,'final',es[-1]['hits'],'/ 42; mean correct over budget',
              round((sum(e['hits'] for e in es[1:])+(a.steps+1-len(es))*es[-1]['hits'])/a.steps,2))
    print(folder)
    if a.live:
        try: input('Press Enter to stop the viewer.')
        except EOFError: pass

if __name__=='__main__':
    main()
