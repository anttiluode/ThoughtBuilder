import json, tempfile, unittest
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import tb, discover, fitprobe
from test_tb import TinyTok

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3); torch.set_num_threads(2)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=48,num_hidden_layers=3,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096)).eval().requires_grad_(False)
        cls.mind = tb.Mind(model,TinyTok())

    def test_formula_parser_is_safe(self):
        f = discover.formula_fn('a*a+b*b')
        self.assertEqual(f(3,4),25)
        self.assertEqual(discover.formula_fn('max(a,b)+2*min(a,b)')(3,5),11)
        self.assertEqual(discover.formula_fn('(a+b)%5')(4,3),2)
        self.assertIsNone(discover.formula_fn('(a+b)//0')(1,1))
        for bad in ('__import__("os").system("x")','open("f")','a.real','a if b else 1','lambda: 1','a**9','a/b','[1]','"x"','a;b','abs(a=1)','1'*70,'', 'c+1'):
            self.assertIsNone(discover.formula_fn(bad),bad)
        self.assertEqual(discover.extract_formula('f(a,b) = a*b+1.'),'a*b+1')
        self.assertEqual(discover.extract_formula('**f(a, b) = 2*a**'),'2*a')
        self.assertEqual(discover.extract_formula('f(a,b) = a + 2*b because b doubles the effect'),'a + 2*b')
        self.assertEqual(discover.extract_formula('f(a,b) = (a+b)%5, which fits the data'),'(a+b)%5')
        self.assertEqual(discover.extract_formula('f(a,b) = a*b + a. This works.'),'a*b + a')
        self.assertEqual(discover.extract_formula('f(a,b) = max(a, b) + 2*min(a, b)'),'max(a, b) + 2*min(a, b)')
        self.assertEqual(discover.extract_formula('f(a,b) = a - b'),'a - b')
        self.assertEqual(discover.extract_formula('f(a,b) = a * (b + 1)'),'a * (b + 1)')
        self.assertEqual(discover.extract_formula('f(a,b) = a + b (the sum)'),'a + b')
        self.assertEqual(discover.extract_pair('a=3, b=7'),(3,7))
        self.assertIsNone(discover.extract_pair('try some numbers'))

    def test_world_and_accuracy(self):
        for i,r in enumerate(discover.RULES):
            t,res = discover.make_world(i,0)
            self.assertEqual(len(set(res)),20)
            self.assertEqual(discover.accuracy(discover.formula_fn(r),t,res),1.0)
            self.assertEqual(discover.accuracy(None,t,res),0.0)
        t,res = discover.make_world(1,0)
        self.assertLess(discover.accuracy(discover.formula_fn('a+b'),t,res),0.5)
        self.assertEqual(discover.make_world(3,1)[1],discover.make_world(3,1)[1])
        self.assertNotEqual(discover.make_world(3,1)[1],discover.make_world(3,2)[1])

    def test_episode_arms_and_leaks(self):
        eps = [discover.Episode(self.mind,1,arm,0,steps=6,window=3).run() for arm in ('qwen','told','random','cycle')]
        for e in eps:
            self.assertEqual(len(e['steps']),6)
            for s in e['steps']:
                self.assertIn(s['op'],discover.ORDER)
                self.assertTrue(0.0 <= s['acc'] <= 1.0)
        ep = discover.Episode(self.mind,0,'qwen',0,steps=3,window=3)
        ep.step()
        self.assertNotIn(discover.RULES[0],ep.context())                 # the hidden rule never reaches a prompt
        for pair in ep.reserved:
            self.assertNotIn(pair,ep.obs)                                 # reserved pairs cannot be learned
        cyc = eps[3]
        for before,after in zip(cyc['steps'],cyc['steps'][1:]):
            wrong = before['formula'] is not None and before['wrong']
            self.assertEqual(after['op'],'S' if before['formula'] is None else ('R' if wrong else 'T'))
        self.assertEqual(cyc['steps'][0]['op'],'S')               # it must write a formula first, not test forever
        self.assertEqual(sorted(eps[0]['steps'][0]['layout']),sorted(discover.ORDER))
        self.assertNotEqual(ep.layout(1),ep.layout(2))

    def test_test_channel_always_produces_an_observation(self):
        ep = discover.Episode(self.mind,2,'random',1,steps=40,window=3)
        seen = []
        for _ in range(40):
            pair = ep.choose_pair(None)
            self.assertIsNotNone(pair)
            self.assertNotIn(pair,ep.reserved); self.assertNotIn(pair,ep.obs)
            ep.obs[pair] = ep.truth(*pair); seen.append(pair)
        self.assertEqual(len(set(seen)),40)
        ep = discover.Episode(self.mind,2,'cycle',0,steps=8,window=3)
        ep.formula,ep.fn = 'a*a-b',discover.formula_fn('a*a-b')      # a correct formula: nothing to revise, so it tests
        ep2 = ep.run()
        tests = [s for s in ep2['steps'] if s['op'] == 'T']
        self.assertTrue(tests and all(s['valid'] for s in tests))
        self.assertEqual(max(s['n_obs'] for s in ep2['steps']),len(tests))

    def test_formula_reply_starts_in_the_formula_slot(self):
        ep = discover.Episode(self.mind,1,'random',0,steps=2,window=3)
        for op in 'RS':
            text = ep.write(op,None)
            self.assertTrue(text.startswith('f(a,b) ='))
            self.assertNotIn('\n',text)
        self.assertEqual(discover.extract_formula('f(a,b) = a*b'),'a*b')

    def test_prediction_is_recorded_next_to_the_observation(self):
        ep = discover.Episode(self.mind,1,'random',0,steps=2,window=3)
        ep.formula,ep.fn = 'a+b',discover.formula_fn('a+b')
        pair = ep.choose_pair(None)
        ep.said[pair] = ep.fn(*pair); ep.obs[pair] = ep.truth(*pair)
        self.assertIn('your formula then said',ep.context())

    def test_predictive_and_protected_arms(self):
        for arm in ('predictive','protected'):
            ep = discover.Episode(self.mind,6,arm,0,steps=6,window=3)
            ep.obs = {(1,2):2,(1,3):3,(2,3):6}
            ep.adopt('a*b',discover.formula_fn('a*b'))
            self.assertIn('fits 3 of 3',ep.context())
            ep.adopt('a+b',discover.formula_fn('a+b'))               # a worse formula is written later
            if arm == 'predictive':
                self.assertEqual(ep.formula,'a+b')                     # it overwrites the belief
                self.assertIn('fits 0 of 3',ep.context())
            else:
                self.assertEqual(ep.formula,'a*b')                     # protected: the belief is kept
                ctx = ep.context()
                self.assertIn('ESTABLISHED FORMULA',ctx); self.assertIn('LAST TRIED: f(a,b) = a+b',ctx)
                self.assertIn('fits 0 of 3',ctx)
                ep.obs[(3,3)] = 9                                       # evidence arrives: a*b still fits
                ep.rebest(); self.assertEqual(ep.formula,'a*b')
                ep.obs[(4,4)] = 8                                       # now a+b fits that one, a*b does not; ranking recomputed
                ep.rebest(); self.assertEqual(ep.fit(ep.fn),max(ep.fit(f) for _,f in ep.tried))
            self.assertNotIn(discover.RULES[6],ep.context())
        e = discover.Episode(self.mind,1,'protected',0,steps=5,window=3).run()
        self.assertEqual(len(e['steps']),5)
        plain = discover.Episode(self.mind,1,'qwen',0,steps=1,window=3)
        plain.obs = {(1,2):2}; plain.adopt('a*b',discover.formula_fn('a*b'))
        self.assertNotIn('fits',plain.context())                       # the original arms do not get fit information

    def test_knowledge_table(self):
        mk = lambda arm,accs: dict(arm=arm,rule_index=0,seed=0,steps=[dict(acc=a) for a in accs])
        text = discover.knowledge([mk('x',[0,1.0,0.1]),mk('x',[0,0,0]),mk('y',[0,1.0,1.0])])
        self.assertIn('lost it',text)
        row = [l for l in text.split('\n') if l.startswith('x ')][0].split()
        self.assertEqual(row[5],'1'); self.assertEqual(row[6],'1')     # one solve, lost
        row = [l for l in text.split('\n') if l.startswith('y ')][0].split()
        self.assertEqual(row[6],'0')

    def test_fitprobe_plumbing(self):
        rows = fitprobe.dataset(tables=2)
        self.assertEqual(len(rows),12*2*len(fitprobe.FORMULAS))
        for r in rows:
            fn = discover.formula_fn(r['formula'])
            self.assertEqual(r['fits'],int(all(fn(a,b) == y for (a,b),y in r['obs'])))
        self.assertTrue(any(r['fits'] for r in rows) and any(not r['fits'] for r in rows))
        for f in discover.RULES:                                  # every rule formula appears under fitting AND contradicting evidence
            self.assertEqual({r['fits'] for r in rows if r['formula'] == f},{0,1},f)
        self.assertNotIn('rule',fitprobe.build_prompt(rows[0]['obs'],'a+b').lower().replace('rules',''))
        sub = rows[:60]
        feats,beh = fitprobe.measure(self.mind,sub,[1,2])
        self.assertEqual(feats[1].shape[0],60); self.assertEqual(len(beh),60)
        self.assertAlmostEqual(fitprobe.auc([1,2,3,4],[0,0,1,1]),1.0)
        self.assertAlmostEqual(fitprobe.auc([1,1,1,1],[0,0,1,1]),0.5)
        # a probe on a planted signal must find it, and report no signal on noise
        torch.manual_seed(0)
        X = torch.randn(len(rows),16); y = [r['fits'] for r in rows]
        Xs = X.clone(); Xs[:,0] += torch.tensor(y,dtype=torch.float32)*3
        text = fitprobe.analyse(rows,{1:Xs},[0.0]*len(rows))
        self.assertIn('PRESENT',text)
        self.assertIn('NOT SHOWN',fitprobe.analyse(rows,{1:X},[0.0]*len(rows)))

    def test_scripted_solver_reaches_full_accuracy(self):
        """Plumbing check with no model: feed the right formula through the same path."""
        ep = discover.Episode(self.mind,4,'random',0,steps=1)
        ep.formula,ep.fn = 'abs(a-b)',discover.formula_fn('abs(a-b)')
        self.assertEqual(discover.accuracy(ep.fn,ep.truth,ep.reserved),1.0)
        ep.obs[(1,2)] = ep.truth(1,2)
        self.assertEqual(discover.mismatches(ep.fn,ep.obs),[])
        ep.fn = discover.formula_fn('a+b')
        self.assertEqual(len(discover.mismatches(ep.fn,{(1,5):6,(2,2):0})),1)

    def test_report_calibration_and_view(self):
        eps = [discover.Episode(self.mind,r,arm,s,steps=6,window=3).run()
               for r in (0,1) for s in (0,1) for arm in ('qwen','told','random','cycle')]
        text = discover.report(eps)
        self.assertIn('calibration',text); self.assertIn('qwen',text)
        fake = [dict(steps=[dict(acc=x,vest=dict(alarm=al)) for x,al in zip(accs,alms)])
                for accs,alms in (([0,0,0,0,0,0,0],[1,1,1,0,0,0,0]),([0,0,.5,.5,1,1,1],[0,0,0,1,0,0,0]),([0,.5,.5,.5,.5,.5,.5],[1,0,1,0,0,0,0]))]
        self.assertIn('calibration',discover.calibration(fake))
        with tempfile.TemporaryDirectory() as d:
            discover.write_view(eps,Path(d)/'v.html')
            self.assertIn('Discover',(Path(d)/'v.html').read_text())

if __name__=='__main__':
    unittest.main()
