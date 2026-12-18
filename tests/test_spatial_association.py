from src.association.spatial import Detection,associate,worker_status,ioa,iou
import unittest

def d(i,c,b):return Detection(i,c,tuple(b))
P=d(0,0,(0,0,100,200))
H=d(1,1,(35,10,65,40))
V=d(2,3,(25,60,75,120))

class TestSpatialAssociation(unittest.TestCase):
    def test_ioa(self):
        assert ioa(H.box,P.box)==1 and iou(H.box,P.box)<.1
    def test_compliant(self):
        ds=[P,H,V];a=associate(ds)
        assert all(x["owner_id"]==0 for x in a)
        assert worker_status(ds,a)[0]["overall_status"]=="compliant"
    def test_missing_unknown(self):
        assert worker_status([P],associate([P]))[0]["overall_status"]=="unknown"
    def test_explicit_negative(self):
        ds=[P,d(1,2,H.box)]
        assert worker_status(ds,associate(ds))[0]["overall_status"]=="non_compliant"
    def test_conflict(self):
        ds=[P,H,d(2,2,H.box)]
        assert worker_status(ds,associate(ds))[0]["helmet_reason"]=="conflicting_evidence"
    def test_ambiguity(self):
        ds=[P,d(3,0,P.box),H]
        a=associate(ds)
        assert a[0]["status"]=="ambiguous" and a[0]["owner_id"] is None
        assert all(x["helmet_status"]=="unknown" for x in worker_status(ds,a))
    def test_anatomical_rejection(self):
        ds=[P,d(1,1,(35,145,65,170))]
        assert associate(ds,"ioa")[0]["status"]=="assigned"
        assert associate(ds,"anatomical")[0]["status"]=="unassigned"
    def test_no_person(self):
        assert associate([H])[0]["status"]=="unassigned"
        assert worker_status([H],associate([H]))==[]
    def test_invalid(self):
        with self.assertRaises(ValueError):d(0,0,(1,1,0,0))
        with self.assertRaises(ValueError):associate([P,P])
    def test_two_workers(self):
        ds=[P,d(3,0,(110,0,210,200)),H,d(4,2,(135,10,165,40)),V]
        a=associate(ds)
        assert [x["owner_id"] for x in a]==[0,3,0]
        assert [x["overall_status"] for x in worker_status(ds,a)]==["compliant","non_compliant"]
