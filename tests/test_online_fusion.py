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
