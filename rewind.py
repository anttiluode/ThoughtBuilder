"""Rewind: what do the operations actually DO from a stuck state?

Run unassisted (blind) episodes. At the first alarm (after warm-up) freeze the state, then from that exact
state try every operation A-F, K samples each, and measure the real consequence of the thought it writes:
  escape   the vestibule no longer raises the alarm with that thought appended
  new      new ground against ALL earlier thoughts (not only those outside the window)
  fresh    share of its words not in the window
  goal     closeness to the goal (cosine)
The model's own choice at that state (best of A-F, shuffled menu) is compared with the average operation.

Pre-registered (states are the unit; 95% bootstrap over states):
  an operation escapes     its escape rate minus the mean of the other operations > 0, CI above 0
  the model's pick helps   picked-operation escape minus all-operation mean > 0, CI above 0
  the intention is kept    the operation's goal closeness is within 0.1 of the all-operation mean
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch
import tb

OPS6 = list('ABCDEF')

def echoes_goal(thought, goal):
    """The thought is the goal question again (restating the goal is not a new idea)."""
    t = thought.strip().rstrip('?.').lower()
    return t == goal.rstrip('?.').lower() or goal.lower()[:40] in thought.lower()


def branch(run, k=3):
    """From the run's current state, K samples per operation. Changes nothing in the run."""
    pre = run.prestate()
    zs = run.Z
    out = {}
    for op in OPS6:
        res = []
        for j in range(k):
            prop = run.propose(op,pre,seed=run.seed*7919+run.t*101+j+ord(op)*13)
            z = run.m.embed(prop['thought'])
            vest = tb.vestibule(zs+[z],run.zg,run.window,run.cfg)
            shown = tb.words(' '.join(t for _,t in pre['shown']))
            w = tb.words(prop['thought'])
            res.append(dict(thought=prop['thought'],escape=not vest['alarm'],state=vest['state'],
                            new=1-max(float(z@g) for g in zs),fresh=len(w-shown)/len(w) if w else 0.0,
                            goal=float(z@run.zg)))
        out[op] = res
    probs = run.m.op_probs(tb.context(run.goal,pre['shown'],pre['exhausted'],None),run.layout(pre['t']))
    pick = max(OPS6,key=lambda o: probs[o])
    return dict(t=run.t,pick=pick,probs=probs,ops=out,goal=run.goal,seed=run.seed,
                window=[t for _,t in pre['shown']])

def collect(mind, goals, seeds, steps=16, window=4, k=3, min_steps=8):
    states = []
    for goal in goals:
        for seed in range(seeds):
            run = tb.Run(mind,goal,'blind',steps,window,seed,min_steps=min_steps)
            while run.t < steps:
                if run.t >= window and run.log[-1]['vest']['alarm']:
                    states.append(branch(run,k))
                    break
                if run.step() == 'G':
                    break
            print(f'{goal[:36]:36} seed {seed}: {"state at step "+str(states[-1]["t"]) if states and states[-1]["goal"]==goal and states[-1]["seed"]==seed else "never stuck"}',flush=True)
    return states

def ci(xs, rng, boots=2000):
    if not xs:
        return float('nan'),float('nan'),float('nan')
    bs = sorted(mean(rng.choice(xs) for _ in xs) for _ in range(boots))
    return mean(xs),bs[int(.025*boots)],bs[int(.975*boots)-1]

def table(states, seed=0):
    rng = random.Random(seed)
    if not states:
        return 'no stuck states were reached; nothing to rewind'
    rate = lambda s,op,key: mean(float(r[key]) for r in s['ops'][op])
    allmean = lambda s,key: mean(rate(s,o,key) for o in OPS6)
    lines = [f'{len(states)} stuck states, {len(states[0]["ops"]["A"])} samples per operation per state','',
             f"{'operation':16} {'escape':>7} {'vs others':>10} {'95% CI':>17} {'new':>6} {'fresh':>6} {'goal':>6} {'goal vs all':>12}"]
    for op in OPS6:
        esc = [rate(s,op,'escape') for s in states]
        oth = [rate(s,op,'escape')-mean(rate(s,o,'escape') for o in OPS6 if o != op) for s in states]
        m,lo,hi = ci(oth,rng)
        gd = [rate(s,op,'goal')-allmean(s,'goal') for s in states]
        verdict = 'ESCAPES' if lo > 0 else ''
        lines.append(f"{op+' '+tb.NAMES[op]:16} {mean(esc):7.2f} {m:+10.2f} [{lo:+.2f},{hi:+.2f}] "
                     f"{mean(rate(s,op,'new') for s in states):6.2f} {mean(rate(s,op,'fresh') for s in states):6.2f} "
                     f"{mean(rate(s,op,'goal') for s in states):6.2f} {mean(gd):+12.3f} {verdict}"
                     f"{'' if abs(mean(gd))<=0.1 else ' (intention drifts)'}")
    lines += ['','same comparison with thoughts that merely restate the goal left out (states with every sample echoing are skipped):']
    for op in OPS6:
        d = []
        def clean(s,o):
            v = [float(r['escape']) for r in s['ops'][o] if not echoes_goal(r['thought'],s['goal'])]
            return mean(v) if v else None
        for s in states:
            a = clean(s,op); oth = [x for x in (clean(s,o) for o in OPS6 if o != op) if x is not None]
            if a is not None and oth:
                d.append(a-mean(oth))
        n_echo = sum(echoes_goal(r['thought'],s['goal']) for s in states for r in s['ops'][op])
        m,lo,hi = ci(d,rng)
        lines.append(f"{op+' '+tb.NAMES[op]:16} echoes the goal {n_echo:3d}/{sum(len(s['ops'][op]) for s in states)}   "
                     f"escape vs others {m:+.2f} [{lo:+.2f},{hi:+.2f}]  states {len(d)}")
    pick = [(rate(s,s['pick'],'escape')-allmean(s,'escape')) for s in states]
    m,lo,hi = ci(pick,rng)
    n = {o:sum(s['pick']==o for s in states) for o in OPS6}
    lines += ['',f"model's picks: {', '.join(f'{tb.NAMES[o]} {c}' for o,c in n.items() if c)}",
              f"model's pick minus average operation (escape): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> "
              f"{'the model picks helpful operations' if lo > 0 else 'no evidence that its pick is informed'}"]
    return '\n'.join(lines)

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model',default=tb.DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--goals',type=int,choices=range(1,5),default=4)
    p.add_argument('--seeds',type=int,default=6)
    p.add_argument('--samples',type=int,default=3)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--window',type=int,default=4)
    p.add_argument('--wording',choices=sorted(tb.INSTR),default='b')
    a = p.parse_args()
    model,tok = tb.load(a)
    mind = tb.Mind(model,tok,wording=a.wording)
    out = Path('runs')/(time.strftime('%Y%m%d-%H%M%S')+'-rewind')
    out.mkdir(parents=True)
    states = collect(mind,tb.GOALS[:a.goals],a.seeds,a.steps,a.window,a.samples)
    (out/'states.json').write_text(json.dumps(states))
    text = table(states)
    print(text)
    (out/'rewind.txt').write_text(text+'\n',encoding='utf-8')
    print('Saved to',out)

if __name__=='__main__':
    main()
