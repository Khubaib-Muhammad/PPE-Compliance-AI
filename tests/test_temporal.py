import unittest
from src.violations.temporal import episodes
def obs(f,h="non_compliant",v="compliant",inside=True,tid=1):
    return dict(frame=f,track_id=tid,inside_zone=inside,helmet_status=h,vest_status=v)
class TestTemporal(unittest.TestCase):
    def test_threshold(self):
        e=episodes([obs(i) for i in range(11)],10,1,1)[0]
        self.assertTrue(e["triggered"]);self.assertEqual(e["trigger_frame"],10)
    def test_short(self):self.assertFalse(episodes([obs(i) for i in range(10)],10,1,1)[0]["triggered"])
    def test_gap(self):self.assertEqual(len(episodes([obs(0),obs(2)],10,1,1)),2)
    def test_unknown(self):self.assertEqual(len(episodes([obs(0),obs(1,h="unknown"),obs(2)],10,1,1)),2)
    def test_outside(self):self.assertEqual(episodes([obs(0,inside=False)],10,1,1),[])
    def test_items(self):self.assertEqual(len(episodes([obs(0,v="non_compliant")],10,1,1)),2)
    def test_stride(self):self.assertTrue(episodes([obs(f) for f in [0,2,4]],4,2,1)[0]["triggered"])
    def test_duplicate(self):
        with self.assertRaises(ValueError):episodes([obs(0),obs(0)],10,1,1)
