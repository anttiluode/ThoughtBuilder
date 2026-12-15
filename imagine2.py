"""Imagine 2: is the first imagine.py result about WHAT Qwen was asked, or about HOW LONG it had to think?

Imagine 1 asked "which would most advance the investigation" and Qwen read it as "pick the best answer":
it took 0 of 72 Question-operation thoughts and 1 of 72 picks ended in a question mark (it was the goal
verbatim), while 140 of the 432 candidates were questions. Here the same recorded candidate sets are
scored under three intentions and four amounts of computation before the letter:

  intention  answer       Which candidate provides the best answer to the original question?
             investigate  Which candidate opens the most promising unexplored direction for further investigation?
             discover     Which candidate would help you discover something you do not already know?
                          A new question may be more valuable than an answer.
  thinking   immediate    nothing
             dots32       32 filler dots in the assistant turn, then the answer (thinking in dots)
             dots128      128 filler dots
             explicit     32 generated tokens of reasoning, then the answer

Position bias (A picked once, D 22 times in Imagine 1) is removed by scoring every set under all six cyclic
rotations of the candidate order and averaging each candidate's probability.

Measured per condition: real escape of Qwen's pick (alarm cleared by a valid thought), valid share, share of
picks that are questions, share of picks that are the Question operation, and the same for random as the baseline.
Pre-registered (states are the unit, 95% bootstrap):
  intention matters  discover or investigate beats answer on real escape, CI above 0
  thinking matters   dots128 or explicit beats immediate under the same intention, CI above 0
  recognition        any condition beats random on real escape, CI above 0
Whether a question is a *better* thought needs a human: use imagine.py --rank-file. Questions are also easy to
score as escapes (they are worded differently), so question share is always reported next to escape.
"""
import argparse, json, random
from pathlib import Path
from statistics import mean
import torch
import tb, imagine

INTENT = {
    'answer': 'Which candidate provides the best answer to the original question?',
    'investigate': 'Which candidate opens the most promising unexplored direction for further investigation?',
    'discover': ('Which candidate would help you discover something you do not already know? '
                 'A new question may be more valuable than an answer.'),
}
THINK = ('immediate','dots32','dots128','explicit')
L = imagine.LETTERS

def build(st, order, intent):
    lines = [f"GOAL: {st['goal']}",'','RECENT THOUGHTS:']+[f'- {t}' for t in st['window']]
    lines += ['','CANDIDATE NEXT THOUGHTS:']+[f'{L[i]}. {st["cands"][j]["thought"]}' for i,j in enumerate(order)]
    lines += ['',INTENT[intent]+' Choose one letter.']
    return '\n'.join(lines)

@torch.inference_mode()
def letter_probs(mind, text):
    ids = mind.tok.encode(text,add_special_tokens=False)
    logits = mind.model(torch.tensor([ids],device=mind.model.device),use_cache=False).logits[0,-1].float()
    return torch.softmax(logits[[mind.letters[l] for l in L]],0).cpu()

@torch.inference_mode()
def one_pass(mind, st, order, intent, think):
    user = build(st,order,intent)
    if think == 'immediate':
        return letter_probs(mind,mind.chat(user,'Answer:'))
    if think in ('dots32','dots128'):
        n = int(think[4:])
        return letter_probs(mind,mind.chat(user,' .'*n+'\nAnswer:'))
    start = mind.chat(user,'Thinking:')
    ids = mind.tok.encode(start,add_special_tokens=False)
    x = torch.tensor([ids],device=mind.model.device)
    out = mind.model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=32,do_sample=False,pad_token_id=0)
    said = mind.tok.decode(out[0,len(ids):].tolist(),skip_special_tokens=True)
    return letter_probs(mind,start+said+'\nAnswer:')

def candidate_probs(mind, st, intent, think):
    """Average each candidate's probability over the six cyclic rotations of the order."""
    n = len(st['cands']); tot = [0.0]*n
    for r in range(n):
        order = [(i+r) % n for i in range(n)]
        p = one_pass(mind,st,order,intent,think)
        for pos,j in enumerate(order):
            tot[j] += float(p[pos])/n
    return tot

def summarize(sets, picks, rng, boots=2000):
    """picks: {(intent,think): [candidate index per set]}. Returns rows with CIs over states."""
    by_state = {}
    for i,st in enumerate(sets):
        by_state.setdefault(st['state'],[]).append(i)
    def per_state(fn):
        return {s:mean(fn(i) for i in idx) for s,idx in by_state.items()}
    isq = lambda c: c['thought'].strip().endswith('?')
    rand = per_state(lambda i: mean(float(c['ok']) for c in sets[i]['cands']))
    rows = {}
    for key,pk in picks.items():
        ok = per_state(lambda i: float(sets[i]['cands'][pk[i]]['ok']))
        d = [ok[s]-rand[s] for s in ok]
        bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(boots))
        rows[key] = dict(ok=ok,vs_rand=(mean(d),bs[int(.025*boots)],bs[int(.975*boots)-1]),
            valid=mean(float(sets[i]['cands'][pk[i]]['valid']) for i in range(len(sets))),
            q=mean(float(isq(sets[i]['cands'][pk[i]])) for i in range(len(sets))),
            qop=mean(float(sets[i]['cands'][pk[i]]['op'] == 'C') for i in range(len(sets))))
    return rows,rand

def diff(a, b, rng, boots=2000):
    d = [a[s]-b[s] for s in a]
    bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(boots))
    return mean(d),bs[int(.025*boots)],bs[int(.975*boots)-1]

def table(sets, picks, seed=0):
    rng = random.Random(seed)
    rows,rand = summarize(sets,picks,rng)
    qbase = mean(float(c['thought'].strip().endswith('?')) for st in sets for c in st['cands'])
    lines = [f'{len(set(s["state"] for s in sets))} stuck states, {len(sets)} sets; all six rotations averaged',
             f'random: real escape {mean(rand.values()):.2f}, {qbase:.0%} of candidates are questions','',
             f"{'intention':12} {'thinking':10} {'real escape':>11} {'vs random':>10} {'95% CI':>16} {'valid':>6} {'question':>9} {'Q-op':>5}"]
    for (i,t),r in rows.items():
        m,lo,hi = r['vs_rand']
        lines.append(f"{i:12} {t:10} {mean(r['ok'].values()):11.2f} {m:+10.2f} [{lo:+.2f},{hi:+.2f}] {r['valid']:6.2f} {r['q']:9.2f} {r['qop']:5.2f}")
    lines.append('')
    ints = sorted({i for i,_ in rows}); thinks = [t for t in THINK if any(k[1] == t for k in rows)]
    if 'answer' in ints:
        for i in ints:
            if i != 'answer':
                for t in thinks:
                    if ('answer',t) in rows and (i,t) in rows:
                        m,lo,hi = diff(rows[(i,t)]['ok'],rows[('answer',t)]['ok'],rng)
                        lines.append(f'{i} minus answer ({t}): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    if 'immediate' in thinks:
        for t in thinks:
            if t != 'immediate':
                for i in ints:
                    if (i,t) in rows and (i,'immediate') in rows:
                        m,lo,hi = diff(rows[(i,t)]['ok'],rows[(i,'immediate')]['ok'],rng)
                        lines.append(f'{t} minus immediate ({i}): {m:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    best = max(rows.items(),key=lambda kv: kv[1]['vs_rand'][0])
    lines += ['',f"best condition vs random: {best[0]} {best[1]['vs_rand'][0]:+.2f} [{best[1]['vs_rand'][1]:+.2f}, {best[1]['vs_rand'][2]:+.2f}] -> "
              f"{'recognition' if best[1]['vs_rand'][1] > 0 else 'no condition beats random'} (best of {len(rows)} chosen after the fact: read it as an upper bound)"]
    return '\n'.join(lines)

def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rewind_dir')
    p.add_argument('--model',default=tb.DEFAULT)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--intents',nargs='+',default=list(INTENT))
    p.add_argument('--thinking',nargs='+',default=list(THINK),choices=THINK)
    a = p.parse_args()
    d = Path(a.rewind_dir)
    sets = imagine.sets_from(json.loads((d/'states.json').read_text()))
    model,tok = tb.load(a)
    mind = tb.Mind(model,tok)
    picks,probs = {},{}
    for i in a.intents:
        for t in a.thinking:
            pr = []
            for k,st in enumerate(sets):
                pr.append(candidate_probs(mind,st,i,t))
                if k % 12 == 11: print(f'{i}/{t} {k+1}/{len(sets)}',flush=True)
            probs[f'{i}/{t}'] = pr
            picks[(i,t)] = [max(range(6),key=lambda j: x[j]) for x in pr]
            (d/'imagine2.json').write_text(json.dumps(probs))
    text = table(sets,picks)
    print(text)
    (d/'imagine2.txt').write_text(text+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
