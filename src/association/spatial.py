"""Frame-local worker-to-PPE association."""
from dataclasses import dataclass
from math import isfinite
NAMES=("person","helmet","no_helmet","vest","no_vest")

@dataclass(frozen=True)
class Detection:
    id: int
    class_id: int
    box: tuple
    score: float=1.
    def __post_init__(self):
        if self.class_id not in range(5) or len(self.box)!=4:
            raise ValueError("Invalid class or box")
        x1,y1,x2,y2=self.box
        if not all(isfinite(v) for v in (*self.box,self.score)) or not (x1<x2 and y1<y2 and 0<=self.score<=1):
            raise ValueError("Invalid geometry or score")
    @property
    def center(self):
        x1,y1,x2,y2=self.box
        return ((x1+x2)/2,(y1+y2)/2)

def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a): return (a[2]-a[0])*(a[3]-a[1])
def ioa(ppe,person): return intersection(ppe,person)/area(ppe)
def iou(a,b):
    inter=intersection(a,b)
    return inter/(area(a)+area(b)-inter)

def associate(detections,method="anatomical",min_ioa=.5,margin=.10):
    """Assign at most one person per PPE; geometry scores are not probabilities."""
    if method not in ("ioa","center","anatomical") or not (0<=min_ioa<=1 and 0<=margin<=1):
        raise ValueError("Invalid settings")
    ds=list(detections)
    if len({d.id for d in ds})!=len(ds): raise ValueError("Duplicate frame IDs")
    persons=[d for d in ds if d.class_id==0]
    result=[]
    for item in ds:
        if item.class_id==0: continue
        candidates=[]
        for person in persons:
            overlap=ioa(item.box,person.box)
            x,y=item.center
            x1,y1,x2,y2=person.box
            inside=x1<=x<=x2 and y1<=y<=y2
            if method=="ioa":
                if overlap<min_ioa or overlap==0: continue
                score=overlap
            elif method=="center":
                if not inside: continue
                score=overlap
            else:
                if not inside or overlap<min_ioa: continue
                rx=(x-x1)/(x2-x1);ry=(y-y1)/(y2-y1)
                low,high,target=(0,.42,.13) if item.class_id in (1,2) else (.15,.85,.46)
                if not low<=ry<=high: continue
                distance=min(1.,abs(ry-target)/max(target-low,high-target)+.25*abs(rx-.5))
                score=.75*overlap+.25*(1-distance)
            candidates.append((person.id,score))
        candidates.sort(key=lambda x:(-x[1],x[0]))
        gap=candidates[0][1]-candidates[1][1] if len(candidates)>1 else None
        near=[cid for cid,s in candidates if candidates[0][1]-s<=margin+1e-12]
        if not candidates: status,owner="unassigned",None
        elif len(near)>1: status,owner="ambiguous",None
        else: status,owner="assigned",candidates[0][0]
        result.append(dict(ppe_id=item.id,class_id=item.class_id,owner_id=owner,status=status,
                           candidate_count=len(candidates),candidate_ids=[cid for cid,_ in candidates],
                           near_ids=near,best_score=candidates[0][1] if candidates else None,score_gap=gap))
    return result

def worker_status(detections,associations):
    """Missing/conflicting/ambiguous evidence is unknown, not automatically a violation."""
    output=[]
    for d in detections:
        if d.class_id!=0: continue
        record={"person_id":d.id}
        assigned={a["class_id"] for a in associations if a["owner_id"]==d.id and a["status"]=="assigned"}
        for key,pos,neg in (("helmet",1,2),("vest",3,4)):
            uncertain=any(a["status"]=="ambiguous" and d.id in a["near_ids"] and a["class_id"] in (pos,neg) for a in associations)
            if uncertain: status,reason="unknown","ambiguous_evidence"
            elif pos in assigned and neg in assigned: status,reason="unknown","conflicting_evidence"
            elif neg in assigned: status,reason="non_compliant","explicit_missing"
            elif pos in assigned: status,reason="compliant","explicit_present"
            else: status,reason="unknown","no_assigned_evidence"
            record[key+"_status"]=status;record[key+"_reason"]=reason
        states=[record["helmet_status"],record["vest_status"]]
        record["overall_status"]="non_compliant" if "non_compliant" in states else "compliant" if all(s=="compliant" for s in states) else "unknown"
        output.append(record)
    return output
