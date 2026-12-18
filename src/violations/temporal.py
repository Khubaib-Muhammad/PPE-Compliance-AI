"""Continuous explicit missing-PPE episodes in a demonstration zone."""
from collections import defaultdict
from math import isfinite

def episodes(observations, fps, stride, threshold_sec):
    """One episode per track/item. Unknown, outside, compliant or gaps break continuity."""
    if not isfinite(fps) or fps<=0 or stride<1 or threshold_sec<=0:raise ValueError("Invalid timing")
    series=defaultdict(list);seen=set()
    for r in observations:
        tid=int(r["track_id"]);frame=int(r["frame"])
        if tid<=0 or frame<0 or (tid,frame) in seen:raise ValueError("Invalid or duplicate track observation")
        seen.add((tid,frame))
        if r["inside_zone"]:
            for item in ("helmet","vest"):
                if r[item+"_status"]=="non_compliant":series[(tid,item)].append(frame)
    result=[]
    for (tid,item),frames in sorted(series.items()):
        frames.sort();runs=[];run=[]
        for f in frames:
            if run and f-run[-1]!=stride:runs.append(run);run=[]
            run.append(f)
        if run:runs.append(run)
        for run in runs:
            trigger=next((f for f in run if (f-run[0])/fps+1e-9>=threshold_sec),None)
            result.append(dict(track_id=tid,missing_item=item,start_frame=run[0],last_frame=run[-1],
                               start_sec=run[0]/fps,last_sec=run[-1]/fps,observations=len(run),
                               elapsed_evidence_sec=(run[-1]-run[0])/fps,triggered=trigger is not None,
                               trigger_frame=trigger,trigger_sec=trigger/fps if trigger is not None else None))
    return sorted(result,key=lambda r:(r["start_frame"],r["track_id"],r["missing_item"]))
