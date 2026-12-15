"""Sense-vs-text probe (v2). Does the model's wish to change strategy follow the TEXT of the vestibule
reading, or the SENSE of the state it describes?

For every step of a saved run we rebuild the prompt from what existed BEFORE the choice (step['pre']),
vary the history and the reading, and score the model's probability of Change strategy (F) with the
menu letters shuffled (4 layouts, averaged). Zoom out (E) is reported separately and never counts as leaving.

    history  full  the window as it was shown
             cut   only the latest thought
    reading  none  / true (what the vestibule said) / flipped (the opposite state and numbers)

Paired by episode: only episodes that contain both alarm steps and calm steps; per episode
gap = mean log P(F) at alarm steps - mean at calm steps; mean over episodes, bootstrap over episodes.

Pre-registered:
  follows the text   full/none gap > 0 (CI above 0) and cut/none gap < half of it
  follows the sense  cut/true gap > 0 (CI above 0) and cut/true - cut/flipped > 0.5 nats
"""
import json, math, random, sys
from pathlib import Path
from statistics import mean
import torch
import tb

LAYOUTS = 4

def variants():
    return [(h,r) for h in ('full','cut') for r in ('none','true','flipped')]

def rebuild(goal, step, hist, reading):
    pre = step['pre']
    shown = [tuple(x) for x in pre['shown']]
    if hist == 'cut':
        shown = shown[-1:]
    line = None if reading == 'none' else tb.readout_line(pre['vest'],flipped=reading == 'flipped')
    return tb.context(goal,shown,[] if hist == 'cut' else pre['exhausted'],line)

def run(mind, episodes, layouts=LAYOUTS, progress=False):
    rows = []
    for ei,e in enumerate(episodes):
        for s in e['steps'][1:]:
            if s['pre'] is None:
                continue
            row = dict(ep=ei,cond=e['cond'],t=s['t'],alarm=bool(s['pre']['vest']['alarm']))
            for h,r in variants():
                user = rebuild(e['goal'],s,h,r)
                lf,le = [],[]
                for k in range(layouts):
                    layout = random.Random(f'probe-{ei}-{s["t"]}-{k}').sample(tb.OPS,len(tb.OPS))
                    p = mind.op_probs(user,layout)
                    lf.append(math.log(max(p['F'],1e-9))); le.append(math.log(max(p['E'],1e-9)))
                row[f'{h}/{r}'] = mean(lf); row[f'E {h}/{r}'] = mean(le)
            rows.append(row)
        if progress:
            print(f'episode {ei+1}/{len(episodes)}',flush=True)
    return rows

def paired(rows, key, rng=None, boots=2000):
    """Per-episode alarm-minus-calm gap, only episodes with both. Returns (mean, lo, hi, n)."""
    by = {}
    for r in rows:
        by.setdefault(r['ep'],{True:[],False:[]})[r['alarm']].append(r[key])
    gaps = [mean(v[True])-mean(v[False]) for v in by.values() if v[True] and v[False]]
    if not gaps:
        return float('nan'),float('nan'),float('nan'),0
    rng = rng or random.Random(0)
    bs = sorted(mean(rng.choice(gaps) for _ in gaps) for _ in range(boots))
    return mean(gaps),bs[int(.025*boots)],bs[int(.975*boots)-1],len(gaps)

def diff(rows, a, b, rng=None, boots=2000):
    """Paired CI for gap(a)-gap(b): bootstrap over the same episodes."""
    by = {}
    for r in rows:
        by.setdefault(r['ep'],{True:[],False:[]})[r['alarm']].append((r[a],r[b]))
    gaps = [mean(x[0]-x[1] for x in v[True])-mean(x[0]-x[1] for x in v[False])
            for v in by.values() if v[True] and v[False]]
    if not gaps:
        return float('nan'),float('nan'),float('nan')
    rng = rng or random.Random(1)
    bs = sorted(mean(rng.choice(gaps) for _ in gaps) for _ in range(boots))
    return mean(gaps),bs[int(.025*boots)],bs[int(.975*boots)-1]

def table(rows):
    out = ['gap = mean log P(op) at alarm steps minus calm steps, paired within episodes (nats); 95% CI over episodes','']
    g = {}
    for pre in ('', 'E '):
        for h,r in variants():
            m,lo,hi,n = paired(rows,f'{pre}{h}/{r}')
            g[pre+f'{h}/{r}'] = (m,lo,hi,n)
            out.append(f"{'Zoom out (E)' if pre else 'Change strategy (F)':20} {h:4}/{r:7} gap {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  episodes {n}")
        out.append('')
    full,cut = g['full/none'],g['cut/none']
    text = full[1] > 0 and cut[0] < 0.5*full[0]
    ct,cf = g['cut/true'],g['cut/flipped']
    d = diff(rows,'cut/true','cut/flipped')
    sense = ct[1] > 0 and d[0] > 0.5
    out.append(f'follows the text  : {"PASS" if text else "FAIL"}   (full/none {full[0]:+.3f} [{full[1]:+.3f}, {full[2]:+.3f}], cut/none {cut[0]:+.3f})')
    out.append(f'follows the sense : {"PASS" if sense else "FAIL"}   (cut/true {ct[0]:+.3f} [{ct[1]:+.3f}, {ct[2]:+.3f}], cut/true - cut/flipped {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}])')
    return '\n'.join(out)

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir',help='a folder under runs, e.g. runs\\20261215-081352')
    p.add_argument('--model',default=tb.DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--conds',nargs='+',default=['blind','told'])
    a = p.parse_args()
    d = Path(a.run_dir)
    cfg = json.loads((d/'config.json').read_text())
    if 'min_steps' not in cfg:
        sys.exit('This run was made by ThoughtBuilder v1 (no pre-choice state stored). Make a new run with tb.py.')
    eps = [e for e in json.loads((d/'trace.json').read_text()) if e['cond'] in a.conds]
    model,tok = tb.load(a)
    mind = tb.Mind(model,tok,wording=cfg.get('wording','b'))
    rows = run(mind,eps,progress=True)
    (d/'probe.json').write_text(json.dumps(rows))
    text = table(rows)
    print(text)
    (d/'probe.txt').write_text(text+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
