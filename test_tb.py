import json, tempfile, unittest
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import tb, probe, rewind, imagine, imagine2
from view import write_view

class TinyTok:
    def encode(self, s, **kw):
        if s.startswith(' ') and len(s)==2 and s[1].isalpha():
            return [150+ord(s[1])%90]
        return [3+b%200 for b in s.encode()]
    def decode(self, x, **kw): return bytes(max(32,min(126,i%128)) for i in x).decode()
    def apply_chat_template(self, turns, **kw): return '<u>'+turns[0]['content']+'</u><a>'

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2); torch.set_num_threads(2)
        cls.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=48,
            num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=4096)).eval().requires_grad_(False)
        cls.mind = tb.Mind(cls.model,TinyTok())
        cls.eps = []
        for cond in ('blind','told','auto','random','nostick','fresh'):
            cls.eps.append(tb.episode(cls.mind,tb.GOALS[0],cond,steps=9,window=3,min_steps=4))

    def test_vestibule_states(self):
        e = torch.eye(4); goal = e[0]
        cfg = dict(tb.CFG,span=5)
        still = tb.vestibule([e[0]]*5,goal,2,cfg)
        self.assertEqual(still['state'],'still'); self.assertEqual(still['circ'],0.0)
        self.assertTrue(still['alarm'])                                  # identical repeats are stillness, and stuck
        loop = tb.vestibule([e[0],e[1],e[0],e[1],e[0]],goal,2,cfg)
        self.assertEqual(loop['state'],'circ'); self.assertAlmostEqual(loop['circ'],1.0,places=4); self.assertTrue(loop['alarm'])
        e5 = torch.eye(5)
        v = tb.vestibule([e5[0]*(0.1*i) + e5[1] for i in range(5)],e5[0],2,cfg)   # a straight walk
        self.assertEqual(v['state'],'prog'); self.assertFalse(v['alarm'])
        flipped = tb.readout_line(loop,flipped=True)
        self.assertIn('progressing',flipped)
        self.assertIn('circling',tb.readout_line(loop))

    def test_menu_letters_follow_layout(self):
        layout = ['G','F','E','D','C','B','A']
        text = tb.menu(layout)
        self.assertTrue(text.startswith('A Conclude'))
        self.assertIn('G Continue',text)
        p = self.mind.op_probs('x',layout)
        self.assertEqual(set(p),set(tb.OPS)); self.assertAlmostEqual(sum(p.values()),1.0,places=4)
        # the same op gets the same probability only if the letter assignment is the same: keyed by op, not letter
        run = tb.Run(self.mind,'g','blind',steps=9,window=3,seed=5)
        self.assertNotEqual(run.layout(1),run.layout(2))
        self.assertEqual(tb.Run(self.mind,'g','blind',seed=5).layout(3),run.layout(3))
        self.assertEqual(tb.Run(self.mind,'g','blind',seed=5,fixed_menu=True).layout(2),list(tb.OPS))

    def test_min_steps_blocks_conclude_everywhere(self):
        for e in self.eps:
            for s in e['steps'][1:]:
                if s['t'] < 4:
                    self.assertNotEqual(s['op'],'G',e['cond'])
            self.assertEqual(e['steps'][-1]['op'],'G')
            self.assertGreaterEqual(len(e['steps'])-1,4)

    def test_first_sentence_and_redraw_seeds(self):
        self.assertEqual(tb.first_sentence('One idea. Another cut off in'),'One idea.')
        self.assertEqual(tb.first_sentence('No end here'),'No end here')
        self.assertEqual(tb.first_sentence('Value 3.5 is fine. Next'),'Value 3.5 is fine.')
        seen = []
        orig = self.mind.write
        self.mind.write = lambda user,op,extra='',words=80,seed=None: (seen.append(seed),orig(user,op,extra,words,seed))[1]
        try:
            for goal in tb.GOALS[:2]:
                run = tb.Run(self.mind,goal,'fresh',steps=9,window=3,seed=3,min_steps=4)
                pre = run.prestate()
                run.propose('E',pre,redraw=True)
        finally:
            self.mind.write = orig
        redraws = [x for x in seen if x is not None and x >= 1000003]
        self.assertEqual(len(redraws),len(set(redraws)))

    def test_arms(self):
        by = {e['cond']:e for e in self.eps}
        for before,after in zip(by['auto']['steps'],by['auto']['steps'][1:]):
            if before['vest']['alarm'] and after['op'] != 'G':
                self.assertEqual(after['op'],'F')
        ops = [s['op'] for s in by['nostick']['steps'][1:]]
        for a,b in zip(ops,ops[1:]):
            self.assertNotEqual(a,b)
        for s in by['fresh']['steps'][1:]:
            self.assertIn('rejected',s)
            self.assertLessEqual(len(s['rejected']),3)

    def test_context_states_are_scalars_per_layer(self):
        s = self.eps[0]['steps'][2]
        self.assertTrue(s['ctx_move'] and set(s['ctx_move']) == set(s['ctx_new']))
        self.assertTrue(all(isinstance(v,float) for v in s['ctx_move'].values()))
        self.assertIsInstance(s['said_move'],float)
        json.dumps(self.eps)                                              # nothing tensor-valued leaks into the trace
        self.assertIn('block',tb.ctx_table(json.loads(json.dumps(self.eps))))

    def test_prestate_excludes_the_choice(self):
        run = tb.Run(self.mind,tb.GOALS[1],'blind',steps=9,window=3,seed=1,min_steps=4)
        run.step(); run.step()
        pre = run.prestate()
        n = len(run.thoughts)
        self.assertEqual([i for i,_ in pre['shown']],list(range(n-3,n)))
        before = (list(run.thoughts),run.t,list(run.exhausted))
        run.propose('F',pre); run.propose('D',pre)                        # proposals change nothing
        self.assertEqual(before,(list(run.thoughts),run.t,list(run.exhausted)))
        run.step()
        stored = run.log[-1]['pre']
        self.assertEqual([i for i,_ in stored['shown']],[i for i,_ in pre['shown']])
        self.assertNotIn(run.thoughts[-1],[t for _,t in stored['shown']])

    def test_window_drops_old_text_but_keeps_goal(self):
        self.assertIn('GOALTEXT',tb.context('GOALTEXT',[(5,'x')],[],None))
        for s in self.eps[0]['steps'][1:]:
            self.assertLessEqual(len([i for i in s['window'] if i != s['recalled']]),3)

    def test_summary_and_view(self):
        stats = tb.summarize(self.eps,window=3)
        self.assertEqual(set(stats),{e['cond'] for e in self.eps})
        self.assertIn('escape',tb.report(stats))
        with tempfile.TemporaryDirectory() as d:
            write_view(self.eps,Path(d)/'v.html')
            self.assertIn(tb.GOALS[0],(Path(d)/'v.html').read_text())

    def test_probe_rebuild_equals_prompt_used(self):
        e = next(e for e in self.eps if e['cond'] == 'told')
        for s in e['steps'][1:]:
            pre = s['pre']
            seen = tb.context(e['goal'],[tuple(x) for x in pre['shown']],pre['exhausted'],tb.readout_line(pre['vest']))
            self.assertEqual(probe.rebuild(e['goal'],s,'full','true'),seen)
            self.assertNotEqual(probe.rebuild(e['goal'],s,'full','flipped'),seen)
        rows = probe.run(self.mind,[e],layouts=2)
        self.assertEqual(len(rows),len(e['steps'])-1)
        self.assertIn('follows the sense',probe.table(rows))

    def test_probe_pairing_and_ci(self):
        rows = [dict(ep=i//4,alarm=i%2==0,**{k:(1.0 if i%2==0 else 0.0) for k in ('full/none','cut/none','cut/true','cut/flipped')})
                for i in range(12)]
        m,lo,hi,n = probe.paired(rows,'full/none')
        self.assertEqual(n,3); self.assertAlmostEqual(m,1.0); self.assertGreater(lo,0.9)
        lone = rows+[dict(ep=9,alarm=True,**{k:5.0 for k in ('full/none',)})]   # no calm step: not paired, ignored
        self.assertEqual(probe.paired(lone,'full/none')[3],3)

    def test_rewind(self):
        run = tb.Run(self.mind,tb.GOALS[2],'blind',steps=9,window=3,seed=2,min_steps=4)
        run.step(); run.step()
        before = (len(run.thoughts),run.t)
        b = rewind.branch(run,k=2)
        self.assertEqual(before,(len(run.thoughts),run.t))
        self.assertEqual(set(b['ops']),set('ABCDEF'))
        self.assertTrue(all(len(v) == 2 for v in b['ops'].values()))
        self.assertIn(b['pick'],'ABCDEF')
        text = rewind.table([b,b])
        self.assertIn('model\'s pick',text)
        self.assertIn('no stuck states',rewind.table([]))
        self.assertIn('real',text)
        self.assertTrue(rewind.echoes_goal('What links a river delta to a nervous system?','What links a river delta to a nervous system?'))
        g = 'What links a river delta to a nervous system?'
        self.assertTrue(rewind.valid(g+' Hierarchy.' if False else 'What links a river delta to a nervous system is hierarchical flow.',g,[]))
        self.assertFalse(rewind.valid(g,g,[]))
        self.assertFalse(rewind.valid('Old sentence.',g,['Old sentence.']))
        self.assertFalse(rewind.valid('OPERATION CHOSEN: Zoom out.',g,[]))
        self.assertFalse(rewind.echoes_goal('Deltas branch.','What links a river delta to a nervous system?'))

    def test_imagine(self):
        run = tb.Run(self.mind,tb.GOALS[2],'blind',steps=9,window=3,seed=2,min_steps=4)
        run.step(); run.step()
        states = [json.loads(json.dumps(rewind.branch(run,k=2)))]
        sets = imagine.sets_from(states)
        self.assertEqual(len(sets),2)
        for st in sets:
            self.assertEqual(sorted(c['op'] for c in st['cands']),list('ABCDEF'))
            self.assertNotIn('Change strategy',imagine.prompt(st))        # operation names never reach the selector
            self.assertIn('A. ',imagine.prompt(st))
        self.assertEqual(sets,imagine.sets_from(states))                  # deterministic order
        q = [imagine.qwen_pick(self.mind,st)[0] for st in sets]
        self.assertTrue(all(0 <= x < 6 for x in q))
        text = imagine.table(sets,q)
        self.assertIn('Qwen recognises useful thoughts',text)
        with tempfile.TemporaryDirectory() as d:
            imagine.rank_sheet(sets,Path(d)/'r.txt',n=2)
            sheet = (Path(d)/'r.txt').read_text()
            self.assertNotIn('escape',sheet.lower()); self.assertNotIn('Zoom out',sheet)

    def test_imagine2(self):
        import random
        run = tb.Run(self.mind,tb.GOALS[2],'blind',steps=9,window=3,seed=2,min_steps=4)
        run.step(); run.step()
        sets = imagine.sets_from([json.loads(json.dumps(rewind.branch(run,k=2)))])
        st = sets[0]
        for i in imagine2.INTENT:
            self.assertIn(imagine2.INTENT[i],imagine2.build(st,list(range(6)),i))
        picks = {}
        for think in imagine2.THINK:
            pr = imagine2.candidate_probs(self.mind,st,'discover',think)
            self.assertAlmostEqual(sum(pr),1.0,places=3)
            picks[('discover',think)] = [max(range(6),key=lambda j: pr[j])]*len(sets)
        # position bias is removed: the average over rotations is invariant to the stored order
        shuffled = dict(st,cands=st['cands'][::-1])
        a = imagine2.candidate_probs(self.mind,st,'answer','immediate')
        b = imagine2.candidate_probs(self.mind,shuffled,'answer','immediate')
        for x,y in zip(a,b[::-1]):
            self.assertAlmostEqual(x,y,places=3)
        for i in ('answer','investigate'):
            picks[(i,'immediate')] = [0]*len(sets)
        self.assertIn('best condition vs random',imagine2.table(sets,picks))

if __name__=='__main__':
    unittest.main()
