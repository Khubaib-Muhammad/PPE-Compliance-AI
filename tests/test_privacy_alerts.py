import unittest
from src.privacy.alerts import aliases,public_alert
class TestPrivacy(unittest.TestCase):
    def test_alias(self):self.assertEqual(aliases([7,3,7]),{3:"W001",7:"W002"})
    def test_invalid(self):
        with self.assertRaises(ValueError):aliases([-1])
    def test_minimal(self):
        a=public_alert(dict(alert_id=1,track_id=99,missing_item="helmet",trigger_sec=2.,start_sec=1.,image="private.jpg"),aliases([99]),"demo")
        self.assertEqual(a["worker_alias"],"W001");self.assertNotIn("track_id",a);self.assertNotIn("image",a)
        self.assertEqual(a["elapsed_evidence_sec"],1.)
