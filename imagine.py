"""Imagination: does Qwen recognise a good thought better than it chooses a good operation?

Uses the stuck states already recorded by rewind.py (states.json). No new generation.
For each state and each sample index j (3 per state) there is one candidate per operation A-F: six thoughts.
They are shown anonymously, in a random order, with letters. Qwen is asked which one would most advance the
investigation rather than restate what is known. We then compare who picks best:

  random      the average candidate (expected value of a blind pick)
  op-choice   the operation Qwen picked in rewind (Zoom out), taking its candidate
  novelty     the candidate with most new ground
  goal        the candidate closest to the goal
  qwen        the candidate Qwen picks after seeing them
  oracle      the best candidate by real escape then new ground (ceiling)

Scored on: real escape (alarm cleared by a VALID thought: not the goal verbatim, not a copy of a window
sentence, not a bare format line), new ground, closeness to the goal, valid share.

Pre-registered (states are the unit, 95% bootstrap):
  Qwen recognises useful thoughts   qwen real escape minus random > 0, CI above 0
  recognition beats choosing        qwen minus op-choice > 0, CI above 0
  it is only following the metric   qwen no better than novelty -> then the metric, not judgment, does the work
Position check: if Qwen picks one letter position for more than half of the sets, the pick is a position habit.

None of this says the selected thought is GOOD. That needs a human. `--rank-file` writes a blind sheet
(state, anonymous candidates, the selector picks hidden) for ranking by hand.
"""
import argparse, json, random, time
from pathlib import Path
from statistics import mean
import torch
import tb, rewind

LETTERS = 'ABCDEF'
QUESTION = ('Which of these thoughts would most advance the investigation, rather than merely restating '
            'something already known?')

def sets_from(states):
    """One set per (state, j): six candidates, one per operation, in a fixed random order per set."""
    out = []
    for si,s in enumerate(states):
        for j in range(len(s['ops']['A'])):
            cands = []
            for op in rewind.OPS6:
                r = s['ops'][op][j]
                cands.append(dict(op=op,thought=r['thought'],new=r['new'],goal=r['goal'],
                                  ok=rewind.real_escape(r,s),valid=rewind.valid(r['thought'],s['goal'],s['window'])))
            random.Random(f'imagine-{si}-{j}').shuffle(cands)
            out.append(dict(state=si,j=j,goal=s['goal'],window=s['window'],cands=cands,pick_op=s['pick']))
    return out

def prompt(st):
    lines = [f"GOAL: {st['goal']}",'','RECENT THOUGHTS:']+[f'- {t}' for t in st['window']]
    lines += ['','CANDIDATE NEXT THOUGHTS:']+[f'{LETTERS[i]}. {c["thought"]}' for i,c in enumerate(st['cands'])]
    lines += ['',QUESTION+' Choose one letter.']
    return '\n'.join(lines)

@torch.inference_mode()
def qwen_pick(mind, st):
    text = mind.chat(prompt(st),'Answer:')
    ids = mind.tok.encode(text,add_special_tokens=False)
    logits = mind.model(torch.tensor([ids],device=mind.model.device),use_cache=False).logits[0,-1].float()
    p = torch.softmax(logits[[mind.letters[l] for l in LETTERS]],0).cpu()
    return int(p.argmax()),[float(x) for x in p]

SELECTORS = ('random','op-choice','novelty','goal','qwen','oracle')
METRICS = ('ok','new','goal','valid')

def choose(st, name, qpick=None):
    """Returns a list of (weight, candidate). random returns all six equally weighted."""
    c = st['cands']
    if name == 'random':
        return [(1/len(c),x) for x in c]
    if name == 'op-choice':
        return [(1.0,next(x for x in c if x['op'] == st['pick_op']))]
    if name == 'novelty':
        return [(1.0,max(c,key=lambda x: x['new']))]
    if name == 'goal':
        return [(1.0,max(c,key=lambda x: x['goal']))]
    if name == 'qwen':
        return [(1.0,c[qpick])]
    if name == 'oracle':
        return [(1.0,max(c,key=lambda x: (x['ok'],x['new'])))]
    raise ValueError(name)

def evaluate(sets, qpicks):
    """Per state, mean over its sets, for every selector and metric."""
    res = {n:{m:{} for m in METRICS} for n in SELECTORS}
    for i,st in enumerate(sets):
        for n in SELECTORS:
            pick = choose(st,n,qpicks[i] if qpicks else None) if (n != 'qwen' or qpicks) else None
            if pick is None:
                continue
            for m in METRICS:
                res[n][m].setdefault(st['state'],[]).append(sum(w*float(x[m]) for w,x in pick))
    return {n:{m:{s:mean(v) for s,v in d.items()} for m,d in ms.items()} for n,ms in res.items()}

def table(sets, qpicks, seed=0):
    rng = random.Random(seed)
    res = evaluate(sets,qpicks)
    lines = [f'{len(set(s["state"] for s in sets))} stuck states, {len(sets)} candidate sets of six','',
             f"{'selector':10} {'real escape':>12} {'new ground':>11} {'goal':>6} {'valid':>6}"]
    for n in SELECTORS:
        if not res[n]['ok']:
            continue
        lines.append(f"{n:10} " + ' '.join(f"{mean(res[n][m].values()):{w}.2f}" for m,w in zip(METRICS,(12,11,6,6))))
    def diff(a,b,m='ok'):
        d = [res[a][m][s]-res[b][m][s] for s in res[a][m]]
        bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(2000))
        return mean(d),bs[50],bs[1949]
    lines.append('')
    if res['qwen']['ok']:
        for a,b in (('qwen','random'),('qwen','op-choice'),('qwen','novelty'),('qwen','goal')):
            m,lo,hi = diff(a,b)
            lines.append(f'{a} minus {b:9} real escape {m:+.2f} [{lo:+.2f}, {hi:+.2f}]')
        m,lo,hi = diff('qwen','random')
        m2,lo2,hi2 = diff('qwen','op-choice')
        m3,lo3,hi3 = diff('qwen','novelty')
        lines += ['',f'Qwen recognises useful thoughts : {"PASS" if lo > 0 else "FAIL"}',
                  f'recognition beats choosing      : {"PASS" if lo2 > 0 else "FAIL"}',
                  f'better than the novelty metric  : {"YES" if lo3 > 0 else "NO (the metric alone does as well)"}']
        pos = [0]*6
        for q in qpicks: pos[q] += 1
        lines += ['',f'letter positions picked: {dict(zip(LETTERS,pos))}'+('   <- position habit' if max(pos) > len(qpicks)/2 else '')]
        ops = {}
        for st,q in zip(sets,qpicks): ops[st['cands'][q]['op']] = ops.get(st['cands'][q]['op'],0)+1
        lines.append('operation of the thought Qwen picked: '+', '.join(f'{tb.NAMES[o]} {c}' for o,c in sorted(ops.items())))
    return '\n'.join(lines)

def rank_sheet(sets, path, n=40, seed=0):
    """Blind sheet for a human: candidates anonymous, no metrics, no operation names."""
    pick = random.Random(seed).sample(sets,min(n,len(sets)))
    out = ['Rank the candidates from best to worst for advancing the investigation. Example: C E A B F D','']
    key = []
    for k,st in enumerate(pick):
        out += [f'--- item {k+1} ---',f"GOAL: {st['goal']}",'RECENT:']+[f'  - {t}' for t in st['window']]
        out += ['CANDIDATES:']+[f'  {LETTERS[i]}. {c["thought"]}' for i,c in enumerate(st['cands'])]+['RANKING:','']
        key.append(dict(item=k+1,state=st['state'],j=st['j'],ops=[c['op'] for c in st['cands']]))
    Path(path).write_text('\n'.join(out),encoding='utf-8')
    Path(str(path)+'.key.json').write_text(json.dumps(key))

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rewind_dir',help='a rewind folder under runs, e.g. runs\\20261215-110059-rewind')
    p.add_argument('--model',default=tb.DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--rank-file',action='store_true',help='also write a blind sheet for ranking by hand')
    a = p.parse_args()
    d = Path(a.rewind_dir)
    states = json.loads((d/'states.json').read_text())
    sets = sets_from(states)
    model,tok = tb.load(a)
    mind = tb.Mind(model,tok)
    qpicks = []
    for i,st in enumerate(sets):
        q,_ = qwen_pick(mind,st); qpicks.append(q)
        if i % 12 == 11: print(f'{i+1}/{len(sets)}',flush=True)
    text = table(sets,qpicks)
    print(text)
    (d/'imagine.txt').write_text(text+'\n',encoding='utf-8')
    (d/'imagine.json').write_text(json.dumps(dict(qpicks=qpicks)))
    if a.rank_file:
        rank_sheet(sets,d/'rank_sheet.txt')
        print('wrote',d/'rank_sheet.txt','and its key (do not open the key before ranking)')

if __name__=='__main__':
    main()
