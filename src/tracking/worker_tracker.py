"""Person-only ByteTrack adapter and track continuity diagnostics."""
import inspect
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def parse_tracks(rows,n):
    """Map detector indices to positive persistent tracker IDs."""
    rows=np.asarray(rows)
    if not rows.size:return {}
    if rows.ndim!=2 or rows.shape[1]!=8:
        raise ValueError(f"Unexpected tracker output shape {rows.shape}")
    if not np.isfinite(rows).all():raise ValueError("Nonfinite tracker result")
    mapping={}
    for row in rows:
        i,t=int(row[-1]),int(row[4])
        if row[-1]!=i or row[4]!=t or row[6]!=0 or not 0<=i<n or t<=0:
            raise ValueError("Invalid person index, class or track ID")
        if i in mapping or t in mapping.values():raise ValueError("Duplicate tracker assignment")
        mapping[i]=t
    return mapping

class WorkerTracker:
    def __init__(self,effective_fps):
        import ultralytics,yaml
        from ultralytics.trackers.byte_tracker import BYTETracker
        path=Path(ultralytics.__file__).resolve().parent/"cfg/trackers/bytetrack.yaml"
        self.config=yaml.safe_load(path.read_text(encoding="utf-8"))
        self.config.update(track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,
                           track_buffer=max(1,round(effective_fps)))
        params=inspect.signature(BYTETracker).parameters
        kwargs={"frame_rate":round(effective_fps)} if "frame_rate" in params else {}
        # Older constructors scale the buffer by frame_rate/30. Preserve approximately one second.
        if kwargs:self.config["track_buffer"]=30
        self.tracker=BYTETracker(SimpleNamespace(**self.config),**kwargs)
    def update(self,person_boxes,frame):
        rows=self.tracker.update(person_boxes,frame)
        return parse_tracks(rows,len(person_boxes))

def continuity(frame_indices,stride):
    values=sorted(set(int(v) for v in frame_indices))
    if not values:return dict(observations=0,span_sampled_frames=0,missing_inside_span=0,gap_count=0,longest_gap_sampled_frames=0,continuity=None)
    gaps=[(b-a)//stride-1 for a,b in zip(values[:-1],values[1:])]
    assert all((b-a)%stride==0 for a,b in zip(values[:-1],values[1:]))
    span=(values[-1]-values[0])//stride+1
    missing=span-len(values)
    return dict(observations=len(values),span_sampled_frames=span,missing_inside_span=missing,
                gap_count=sum(g>0 for g in gaps),longest_gap_sampled_frames=max(gaps,default=0),
                continuity=len(values)/span)
