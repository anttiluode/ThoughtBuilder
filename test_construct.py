import unittest
import construct as c

class Construction(unittest.TestCase):
    def test_design(self):
        self.assertFalse(set(c.TEST)&set(c.TRAIN))
        self.assertEqual(len(c.TEST),6)
        self.assertEqual(len({tuple(c.predict(r,x) for x in c.TRAIN) for r in range(18)}),18)

    def test_trials(self):
        class First:
            def choose(self,prompt,options):
                assert options and 'hits' not in prompt
                return 0
        for seed in range(25):
            baseline=c.run(seed,'random',63)
            for policy in ('qwen','split','random'):
                d=c.run(seed,policy,63,First())
                self.assertEqual(d['truth'],baseline['truth'])
                es=d['events']
                self.assertEqual(es[0],baseline['events'][0])
                self.assertEqual(es[-1]['guesses'],d['truth'])
                self.assertEqual(es[-1]['hits'],42)
                for before,e in zip(es,es[1:]):
                    w=e['w']
                    self.assertIn(e['x'],c.TRAIN)
                    self.assertEqual(e['forecast'],c.predict(before['guesses'][w],e['x']))
                    self.assertEqual(e['actual'],c.predict(d['truth'][w],e['x']))
                    self.assertLess(e['left'][w],before['left'][w])
                    self.assertIn(d['truth'][w],e['candidates'])

    def test_replay(self):
        self.assertEqual(c.run(5,'split',12),c.run(5,'split',12))
        self.assertEqual(len(c.run(5,'random',12)['events']),13)

if __name__=='__main__':
    unittest.main()
