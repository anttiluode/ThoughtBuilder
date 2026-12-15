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

def is_artifact(thought):
    t = thought.strip().upper().lstrip('*# ')
    return t.startswith('OPERATION CHOSEN') or t.startswith('NEXT THOUGHT:') and len(t) < 20

def exact_echo(thought, goal):
    return thought.strip().rstrip('?.').lower() == goal.rstrip('?.').lower()

def valid(thought, goal, window):
    """A thought counts only if it is not the goal question verbatim, not a copy of a sentence already in the
    window, and not a bare format line."""
    t = thought.strip()
    return not (exact_echo(t,goal) or t in [w.strip() for w in window] or is_artifact(t))

def real_escape(r, state):
    """The vestibule cleared AND the thought is a thought (see valid)."""
    return bool(r['escape']) and valid(r['thought'],state['goal'],state['window'])

def echoes_goal(thought, goal):
    """Loose test (starts like the goal question). Kept for comparison; it also catches real answers that begin with the question."""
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
    """Main score: real escape (vestibule cleared AND a valid thought: not the goal verbatim, not a copy of a
    window sentence, not a bare format line). A rejected thought counts as a failure, not as missing data."""
    rng = random.Random(seed)
    if not states:
        return 'no stuck states were reached; nothing to rewind'
    rate = lambda s,op,key: mean(float(r[key]) for r in s['ops'][op])
    real = lambda s,op: mean(float(real_escape(r,s)) for r in s['ops'][op])
    vrate = lambda s,op: mean(float(valid(r['thought'],s['goal'],s['window'])) for r in s['ops'][op])
    allmean = lambda s,key: mean(rate(s,o,key) for o in OPS6)
    lines = [f'{len(states)} stuck states, {len(states[0]["ops"]["A"])} samples per operation per state',
             'real = alarm cleared by a valid thought; raw = alarm cleared (as v2 first reported); valid = share of thoughts that are valid','',
             f"{'operation':16} {'raw':>5} {'real':>6} {'valid':>6} {'real vs others':>15} {'95% CI':>15} {'new':>6} {'goal vs all':>12}"]
    for op in OPS6:
        oth = [real(s,op)-mean(real(s,o) for o in OPS6 if o != op) for s in states]
        m,lo,hi = ci(oth,rng)
        gd = [rate(s,op,'goal')-allmean(s,'goal') for s in states]
        lines.append(f"{op+' '+tb.NAMES[op]:16} {mean(rate(s,op,'escape') for s in states):5.2f} {mean(real(s,op) for s in states):6.2f} "
                     f"{mean(vrate(s,op) for s in states):6.2f} {m:+15.2f} [{lo:+.2f},{hi:+.2f}] "
                     f"{mean(rate(s,op,'new') for s in states):6.2f} {mean(gd):+12.3f}"
                     f"{' ESCAPES' if lo > 0 else ''}{' (drifts from the goal)' if mean(gd) < -0.1 else ''}")
    pick = [(real(s,s['pick'])-mean(real(s,o) for o in OPS6)) for s in states]
    m,lo,hi = ci(pick,rng)
    n = {o:sum(s['pick']==o for s in states) for o in OPS6}
    lines += ['',f"model's picks: {', '.join(f'{tb.NAMES[o]} {c}' for o,c in n.items() if c)}",
              f"model's pick minus average operation (real escape): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> "
              f"{'the model picks helpful operations' if lo > 0 else 'its pick is WORSE than the average operation' if hi < 0 else 'no evidence that its pick is informed'}"]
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
