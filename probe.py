"""Is the zoom-out a reaction to the vestibule, or to reading its own repeated words?

No generation. For every step recorded in a run, the operation scores are recomputed with the
prompt rebuilt three ways for the history and three ways for the reading:
  history  full   the window as it was
           cut    only the newest thought (repeated text gone, goal kept, given-up routes dropped)
  reading  none   no vestibule line
           true   the real reading
           flipped  the reading inverted (loop shown as fine, fine shown as loop)
Measured: P(leave) = P(Zoom out) + P(Change strategy), averaged separately over alarm steps and
calm steps (alarm = the vestibule's own flag at that moment).

Fixed before any run:
  follows the text      full: leave(alarm) - leave(calm) is positive AND it shrinks by more than half under cut
  follows the sense     under cut: leave(alarm) beats leave(calm) with true reading, AND flipped reverses the gap
  neither               gaps near zero in every cell: the model does not leave a loop on its own
Steps are averaged within each (goal, seed, condition) episode before comparing; with few
episodes treat gaps as descriptive.
"""
import argparse, json
from pathlib import Path
from statistics import mean
import torch
from tb import CFG, LEAVE, OPS, Mind, context, readout_line, load

def variants():
    return [(h,r) for h in ('full','cut') for r in ('none','true','flipped')]

def rebuild(goal, step, history, reading):
    shown = step['shown_before']
    idx = step['window']
    vest = step['vest_before']
    if history=='cut':
        shown,idx,ex = shown[-1:],idx[-1:],[]
    else:
        ex = step['exhausted']
    window = list(zip(idx,shown))
    line = None if reading=='none' else readout_line(vest['circ'],vest['new'],CFG,reading=='flipped')
    return context(goal,window,ex,line)

def leave(mind, user):
    p = mind.op_probs(user)
    keys = list(OPS)
    return float(sum(p[keys.index(k)] for k in LEAVE))

def run(mind, episodes):
    rows = []
    for e in episodes:
        for step in e['steps'][1:]:
            if step['op']=='D' and step.get('recalled') is None:
                continue
            row = dict(goal=e['goal'],cond=e['cond'],seed=e.get('seed',0),t=step['t'],
                       alarm=bool(step['vest_before']['alarm']))
            for h,r in variants():
                row[f'{h}/{r}'] = leave(mind,rebuild(e['goal'],step,h,r))
            rows.append(row)
    return rows

def table(rows):
    keys = [f'{h}/{r}' for h,r in variants()]
    lines = ['P(leave) = P(Zoom out) + P(Change strategy). gap = alarm steps minus calm steps.','',
             f"{'':12}"+''.join(f'{k:>14}' for k in keys)]
    groups = {}
    for r in rows:
        groups.setdefault((r['goal'],r['cond'],r['seed']),[]).append(r)
    def by(flag):
        out = {}
        for k in keys:
            xs = [mean(r[k] for r in g if r['alarm']==flag) for g in groups.values()
                  if any(r['alarm']==flag for r in g)]
            out[k] = (mean(xs),len(xs)) if xs else (float('nan'),0)
        return out
    a,c = by(True),by(False)
    lines.append(f"{'alarm steps':12}"+''.join(f'{a[k][0]:14.3f}' for k in keys)+f"   episodes {a[keys[0]][1]}")
    lines.append(f"{'calm steps':12}"+''.join(f'{c[k][0]:14.3f}' for k in keys)+f"   episodes {c[keys[0]][1]}")
    gap = {k:a[k][0]-c[k][0] for k in keys}
    lines.append(f"{'gap':12}"+''.join(f'{gap[k]:14.3f}' for k in keys))
    n_alarm = sum(r['alarm'] for r in rows)
    lines += ['',f'steps: {len(rows)} ({n_alarm} on alarm)']
    full,cut = gap['full/none'],gap['cut/none']
    text = full>0 and cut<0.5*full
    sense = gap['cut/true']>0 and gap['cut/flipped']<0
    lines.append('follows the text:  '+('yes' if text else 'no'))
    lines.append('follows the sense: '+('yes' if sense else 'no'))
    return '\n'.join(lines)

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run',type=Path,help='a runs/<time> folder holding trace.json')
    p.add_argument('--model',default=None)
    p.add_argument('--device',default=None)
    args = p.parse_args()
    cfg = json.loads((args.run/'config.json').read_text())
    args.model = args.model or cfg['model']
    args.device = args.device or cfg['device']
    episodes = json.loads((args.run/'trace.json').read_text())
    model,tok = load(args)
    rows = run(Mind(model,tok),episodes)
    text = table(rows)
    print(text)
    (args.run/'probe.json').write_text(json.dumps(rows))
    (args.run/'probe.txt').write_text(text+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
