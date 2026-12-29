import unittest
from quant_lab.mre.online_fusion import online_pool

class TestOnlineFusion(unittest.TestCase):
    def test_delayed_label(self):
        r = online_pool([(1,3,[.9,.1],1),(2,2,[.9,.1],1),(3,4,[.9,.1],1)])
        self.assertEqual(r[1]["weights"], [.5,.5])
        self.assertGreater(r[2]["weights"][0], .5)
    def test_future_label_invariance(self):
        a = [(1,5,[.9,.1],1),(2,6,[.9,.1],0)]
        b = [(1,5,[.9,.1],0),(2,6,[.9,.1],1)]
        self.assertEqual(online_pool(a), online_pool(b))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            online_pool([(1,2,[float("nan")],1)])
    def test_normalization(self):
        r = online_pool([(1,1,[.8,.2],1),(2,2,[.8,.2],1)])
        self.assertAlmostEqual(sum(r[1]["weights"]),1)
        self.assertEqual(r[1]["formal_weight"],0)

    def test_regime_reversal(self):
        rows = [(i,i,[.9,.1],int(i<20)) for i in range(40)]
        self.assertGreater(online_pool(rows, half_life=3)[-1]["weights"][1], .9)
        self.assertLess(online_pool(rows)[-1]["weights"][1], .5)
    def test_availability_order(self):
        import math
        rows = [(1,4,[.9,.1],1),(2,3,[.9,.1],0),(5,5,[.9,.1],0)]
        r = online_pool(rows, eta=1, half_life=1)
        self.assertAlmostEqual(r[-1]["weights"][0], 1/(1+math.exp(-.4)))
    def test_invalid_half_life(self):
        with self.assertRaises(ValueError):
            online_pool([], half_life=0)
