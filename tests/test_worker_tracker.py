import unittest
from src.tracking.worker_tracker import parse_tracks,continuity
class TestWorkerTracking(unittest.TestCase):
    def test_empty(self):self.assertEqual(parse_tracks([],0),{})
    def test_mapping(self):
        self.assertEqual(parse_tracks([[0,0,20,50,7,.9,0,1],[25,0,40,50,8,.8,0,0]],2),{1:7,0:8})
    def test_duplicate(self):
        with self.assertRaises(ValueError):parse_tracks([[0,0,20,50,7,.9,0,0],[25,0,40,50,7,.8,0,1]],2)
    def test_index(self):
        with self.assertRaises(ValueError):parse_tracks([[0,0,20,50,7,.9,0,4]],2)
    def test_wrong_class(self):
        with self.assertRaises(ValueError):parse_tracks([[0,0,20,50,7,.9,1,0]],1)
    def test_gap(self):
        x=continuity([0,2,6,8],2)
        self.assertEqual(x["missing_inside_span"],1)
        self.assertEqual(x["gap_count"],1)
        self.assertAlmostEqual(x["continuity"],.8)
    def test_single(self):self.assertEqual(continuity([8],2)["continuity"],1)
