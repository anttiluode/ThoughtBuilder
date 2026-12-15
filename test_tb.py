import json, tempfile, unittest
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import tb, probe
from view import write_view

class TinyTok:
    def encode(self, s, **kw):
        if s.startswith(' ') and len(s)==2 and s[1].isalpha():
            return [150+ord(s[1])%90]
        return [3+b%200 for b in s.encode()]
    def decode(self, x, **kw): return bytes(max(32,min(126,i%128)) for i in x).decode()
    def apply_chat_template(self, turns, **kw): return '<u>'+turns[0]['content']+'</u><a>'

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2); torch.set_num_threads(2)
        self.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256,hidden_size=32,intermediate_size=48,
            num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=4096)).eval().requires_grad_(False)
        self.mind = tb.Mind(self.model,TinyTok())

    def test_vestibule_circulation(self):
        e = torch.eye(4)
        goal = e[0]
        line = [e[0],e[1],e[2],e[3],e[2]]                # keeps travelling, ends partly back
        self.assertGreater(tb.vestibule(line,goal,2,dict(tb.CFG,span=5))['circ'],0.2)
        loop = [e[0],e[1],e[0],e[1],e[0]]                # round and round
        v = tb.vestibule(loop,goal,2,dict(tb.CFG,span=5))
        self.assertAlmostEqual(v['circ'],1.0,places=4)
        self.assertAlmostEqual(v['new'],0.0,places=4)
        self.assertTrue(v['alarm'])
        straight = [e[0],e[1],e[2],e[3],torch.nn.functional.normalize(torch.ones(4),dim=0)]
        self.assertFalse(tb.vestibule(straight,goal,2,tb.CFG)['alarm'])

    def test_window_drops_old_text_but_keeps_goal(self):
        ep = tb.episode(self.mind,'GOALTEXT','blind',steps=8,window=3)
        for s in ep['steps'][1:]:
            self.assertLessEqual(len([i for i in s['window'] if i!=s.get('recalled')]),3)
        users = tb.context('GOALTEXT',[(5,'x')],[], None)
        self.assertIn('GOALTEXT',users)

    def test_conditions_and_summary(self):
        self.episodes()

    def episodes(self):
        eps = []
        for cond in ('blind','told','auto','random'):
            e = tb.episode(self.mind,tb.GOALS[0],cond,steps=7,window=3)
            e['seed'] = 0
            eps.append(e)
            self.assertEqual(e['steps'][-1]['op'],'G')
            self.assertEqual(len(e['xy']),len(e['steps']))
        auto = eps[2]
        for before,after in zip(auto['steps'],auto['steps'][1:]):
            if before['vest']['alarm'] and after['op']!='G':
                self.assertEqual(after['op'],'F')
        stats = tb.summarize(eps)
        self.assertEqual(set(stats),{'blind','told','auto','random'})
        self.assertIn('condition',tb.report(stats))
        with tempfile.TemporaryDirectory() as d:
            write_view(eps,Path(d)/'v.html')
            html = (Path(d)/'v.html').read_text()
            self.assertIn(tb.GOALS[0],html)
        return eps

    def test_probe(self):
        eps = self.episodes()
        rows = probe.run(self.mind,eps)
        self.assertTrue(rows)
        for r in rows:
            for h,rd in probe.variants():
                self.assertTrue(0<=r[f'{h}/{rd}']<=1)
        # the rebuilt full/true prompt must equal what the model saw (same vestibule line)
        e = next(e for e in eps if e['cond']=='told')
        s = e['steps'][1]
        seen = tb.context(e['goal'],list(zip(s['window'],s['shown_before'])),s['exhausted'],
                          tb.readout_line(s['vest_before']['circ'],s['vest_before']['new'],tb.CFG))
        self.assertEqual(probe.rebuild(e['goal'],s,'full','true'),seen)
        text = probe.table(rows)
        self.assertIn('follows the sense',text)

if __name__=='__main__':
    unittest.main()
