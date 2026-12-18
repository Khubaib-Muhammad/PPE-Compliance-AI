import unittest
from src.violations.danger_zone import in_polygon
class TestZone(unittest.TestCase):
    def test_inside(self):self.assertTrue(in_polygon((.5,.5),[(0,0),(1,0),(1,1),(0,1)]))
    def test_outside(self):self.assertFalse(in_polygon((1.1,.5),[(0,0),(1,0),(1,1),(0,1)]))
    def test_boundary(self):self.assertTrue(in_polygon((.5,1),[(0,0),(1,0),(1,1),(0,1)]))
    def test_concave(self):self.assertFalse(in_polygon((.75,.75),[(0,0),(1,0),(1,.5),(.5,.5),(.5,1),(0,1)]))
    def test_invalid(self):
        with self.assertRaises(ValueError):in_polygon((0,0),[(0,0),(1,1)])
