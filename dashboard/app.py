"""PPE-Compliance-AI interactive local and cloud dashboard.
Place in dashboard/app.py and run python -m streamlit run dashboard/app.py.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import cv2
import streamlit as st

ROOT = next((p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
             if (p / "results/optimization/selected_model.json").is_file()), None)
st.set_page_config(page_title="PPE Compliance AI", layout="wide", initial_sidebar_state="expanded")
if ROOT is None:
    st.error("Place this file inside the PPE-Compliance-AI project (dashboard/app.py). Run notebook 18 first.")
    st.stop()
def setting(name, default=None):
    value=os.environ.get(name)
    if value is not None:
        return value
    try:
        return st.secrets.get(name,default)
    except Exception:
        # Local setup needs no secrets.toml.
        return default

def flag(name, default=False):
    return str(setting(name,default)).strip().lower() in ("1","true","yes","on")

CLOUD=flag("PPE_CLOUD_MODE",False)
ENABLE_RTDETR=not CLOUD or flag("PPE_ENABLE_RTDETR",False)
CLOUD_MAX_MB=40
CLOUD_MAX_SIDE=960
CLOUD_VIDEO_MAX_MIB=48
CLOUD_WALL_SECONDS=300
RTDETR_WALL_SECONDS=180

# Caps are deliberate resource safeguards, not Streamlit service guarantees.
def sampling_plan(total, stride, limit, cover_clip):
    stride=int(stride)
    if cover_clip and total>0:
        stride=max(stride,math.ceil(total/limit))
    target=min(limit,math.ceil(total/stride)) if total>0 else limit
    return stride,target


class VideoEncoder:
    """Stream rendered RGB frames to a browser-compatible, silent H.264 MP4.
    No per-frame images are accumulated in memory; temporary files are removed.
    """
    def __init__(self, destination, fps):
        self.path=Path(destination)
        self.fps=float(fps)
        self.proc=None
        self.shape=None
        self.error=None

    def append(self, rgb):
        if self.error:
            return
        try:
            if self.proc is None:
                ffmpeg=shutil.which("ffmpeg")
                if not ffmpeg:
                    raise RuntimeError("FFmpeg is not installed")
                h,w=rgb.shape[:2]
                self.shape=rgb.shape
                self.proc=subprocess.Popen([
                    ffmpeg,"-hide_banner","-loglevel","error","-nostdin","-y",
                    "-f","rawvideo","-pixel_format","rgb24","-video_size",f"{w}x{h}",
                    "-framerate",f"{self.fps:.9f}","-i","pipe:0","-an",
                    "-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v","libx264","-preset","ultrafast","-crf","28",
                    "-threads","1","-pix_fmt","yuv420p","-movflags","+faststart",
                    str(self.path)
                ],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if rgb.shape!=self.shape:
                raise ValueError("Rendered frame size changed")
            self.proc.stdin.write(np.ascontiguousarray(rgb,dtype=np.uint8).tobytes())
        except (OSError,ValueError,RuntimeError) as exc:
            self.error=f"Video encoding unavailable ({type(exc).__name__})."
            self.abort()

    def finish(self, max_mib=CLOUD_VIDEO_MAX_MIB):
        if self.error or self.proc is None:
            return None,self.error or "No video frames encoded."
        try:
            self.proc.stdin.close()
            if self.proc.wait(timeout=45)!=0:
                raise RuntimeError("FFmpeg failed")
            if not self.path.is_file() or not self.path.stat().st_size:
                raise RuntimeError("Empty video output")
            if self.path.stat().st_size>max_mib*1024**2:
                return None,f"MP4 exceeds the {max_mib} MiB session limit."
            return self.path.read_bytes(),None
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            return None,f"Video encoding unavailable ({type(exc).__name__})."
        finally:
            self.abort()

    def abort(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            try:
                self.proc.stdin.close()
            except (OSError,ValueError):
                pass
            self.proc.wait()
            self.proc=None

sys.path.insert(0, str(ROOT))
from src.association.spatial import Detection, associate, worker_status
from src.tracking.worker_tracker import WorkerTracker
from src.violations.danger_zone import in_polygon
from src.violations.temporal import episodes
from src.privacy.alerts import public_alert

NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
STATES = ["compliant", "non_compliant", "unknown"]
COLOR = {"compliant": (70, 195, 115), "non_compliant": (60, 75, 245), "unknown": (0, 190, 250)}
ZONE_ROOT = ROOT / "results/violations/danger_zone"
TRACK_ROOT = ROOT / "results/optimization/optimized_tracking"
BASE_ROOT = ROOT / "results/tracking"
OPT_ROOT = ROOT / "results/optimization"
FINAL_ROOT = ROOT / "results/detection/final_evaluation"
ALERT_FIELDS = ["session", "alert_id", "worker_alias", "missing_item", "video_time_sec",
                "elapsed_evidence_sec", "event_type"]
WORKER_FIELDS = ["frame", "video_time_sec", "track_id", "person_frame_id", "x1", "y1", "x2", "y2",
                 "foot_x", "foot_y", "person_score", "helmet_status", "vest_status", "overall_status"]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pct(value):
    return f"{100*float(value):.2f}%"


def clipped(box, w, h):
    a,b,c,d = map(float, box)
    z = (max(0.,a),max(0.,b),min(float(w),c),min(float(h),d))
    return z if all(math.isfinite(x) for x in z) and z[0]<z[2] and z[1]<z[3] else None


CONDITIONS = ["Original", "Low light", "Gaussian blur", "Gaussian noise", "Motion blur", "Combined"]
DISTORTION_SEED = 42


def distortion_parameters(condition, intensity):
    """At 50%, use the earlier nominal stress settings; scale severity continuously."""
    if condition not in CONDITIONS or not 0 <= intensity <= 100:
        raise ValueError("Invalid robustness configuration.")
    scale = intensity / 50.0
    # Odd filter widths; zero intensity is exactly the original image.
    return {
        "brightness": max(0.10, 1.0 - 0.45 * scale),
        "gaussian_kernel": 2 * round(3 * scale) + 1,
        "gaussian_sigma": 2.0 * scale,
        "noise_std": 12.0 * scale,
        "motion_kernel": 2 * round(7 * scale) + 1,
    }


def distort_frame(frame, condition, intensity, frame_index):
    """Apply the selected synthetic stress BEFORE detection, without editing source."""
    if condition == "Original" or intensity == 0:
        return frame
    p = distortion_parameters(condition, intensity)
    out = frame
    if condition in ("Low light", "Combined"):
        out = np.clip(out.astype(np.float32) * p["brightness"], 0, 255).astype(np.uint8)
    if condition in ("Gaussian blur", "Combined") and p["gaussian_kernel"] > 1:
        k = p["gaussian_kernel"]
        out = cv2.GaussianBlur(out, (k,k), p["gaussian_sigma"])
    if condition == "Motion blur" and p["motion_kernel"] > 1:
        k = p["motion_kernel"]
        kernel = np.zeros((k,k), dtype=np.float32)
        kernel[k//2,:] = 1.0/k
        out = cv2.filter2D(out, -1, kernel)
    if condition in ("Gaussian noise", "Combined"):
        # Same source frame index -> same perturbation in repeated/model comparison runs.
        rng = np.random.default_rng(np.random.SeedSequence([DISTORTION_SEED, int(frame_index)]))
        noise = rng.standard_normal(out.shape, dtype=np.float32) * p["noise_std"]
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def detector_options(selection):
    return {
        "YOLO11n optimized (480 px)": {
            "family":"YOLO", "experiment":"E01", "imgsz":int(selection["imgsz"]),
            "model_path":selection["model_path"], "sha256":selection["model_sha256"],
        },
        "YOLO11n baseline (640 px)": {
            "family":"YOLO", "experiment":"E01", "imgsz":640,
            "model_path":"results/detection/E01/best.pt",
        },
        "RT-DETR-L baseline (640 px)": {
            "family":"RTDETR", "experiment":"E02", "imgsz":640,
            "model_path":"results/detection/E02/best.pt",
        },
    }


def checkpoint_path(config):
    """Resolve only the project's trusted checkpoint, and verify its recorded SHA256."""
    path = ROOT / config["model_path"]
    metadata = path.parent / "checkpoint_metadata.json"
    expected = config.get("sha256")
    if expected is None:
        if not metadata.is_file():
            raise FileNotFoundError(f"Missing checkpoint verification metadata: {metadata.name} ({config['experiment']})")
        expected = load(metadata)["best.pt"]["sha256"]
    if not isinstance(expected,str) or len(expected)!=64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
        raise RuntimeError("Invalid recorded checkpoint SHA256.")
    if not path.is_file():
        repo=str(setting("PPE_HF_REPO","")).strip()
        token=setting("PPE_HF_TOKEN","")
        if not repo or not token:
            raise FileNotFoundError("Trained checkpoint unavailable. Restore local best.pt or configure PPE_HF_REPO and PPE_HF_TOKEN in private Streamlit Secrets.")
        from huggingface_hub import hf_hub_download
        filename={"E01":"E01-best.pt","E02":"E02-best.pt"}[config["experiment"]]
        try:
            path=Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="model", token=str(token)))
        except Exception as exc:
            raise RuntimeError(f"Private checkpoint download failed ({type(exc).__name__}). Verify the repository, filename and read token.") from None
    if digest(path).lower() != expected.lower():
        raise RuntimeError(f"Checkpoint SHA256 mismatch for {config['experiment']}; refusing model load.")
    return path,expected


def load_detector(config):
    """Use trained verified five-class weights; no generic COCO fallback."""
    path,expected=checkpoint_path(config)
    from ultralytics import YOLO, RTDETR
    model=RTDETR(str(path)) if config["family"]=="RTDETR" else YOLO(str(path),task="detect")
    if len(model.names)!=5 or [model.names[i] for i in range(5)]!=NAMES:
        raise RuntimeError("This checkpoint does not have the project's five PPE classes.")
    return model,expected


def available_sources():
    sources=[]
    if not CLOUD and all((TRACK_ROOT/f).is_file() for f in ("tracking_summary.json","worker_observations.csv","frame_metrics.csv")):
        sources.append("Saved demonstration")
    if not CLOUD and (ROOT/"assets/videos/construction_test_01.mp4").is_file():
        sources.append("Run built-in video live")
    sources.append("Upload a new video")
    return sources


def add_aliases(mapping, track_ids):
    for tid in track_ids:
        tid=int(tid)
        if tid not in mapping:
            mapping[tid]=f"W{len(mapping)+1:03d}"


def live_evidence(current, idx, fps, stride, threshold, ongoing):
    """Match the offline episode rule without waiting for future frames."""
    next_state={}; active={}; new_alerts=0
    for r in current.itertuples(index=False):
        if not r.inside_zone:
            continue
        for item in ("helmet","vest"):
            if getattr(r,item+"_status")!="non_compliant":
                continue
            tid=int(r.track_id);key=(tid,item)
            start,last,triggered=ongoing.get(key,(idx,idx-stride,False))
            if idx-last!=stride:
                start,triggered=idx,False
            if not triggered and (idx-start)/fps+1e-9>=threshold:
                triggered=True;new_alerts+=1
            if triggered:
                active.setdefault((idx,tid),[]).append(item)
            next_state[key]=(start,idx,triggered)
    return next_state,active,new_alerts


def display_status(slot,current,idx,fps,active,alerts,mapping):
    counts=current.overall_status.value_counts()
    slot.markdown(
        f"**Video time:** {idx/fps:.2f} s  ·  **Tracked workers:** {len(current)}  ·  "
        f"**Track IDs so far:** {len(mapping)}  \n"
        f"🟢 Compliant: {counts.get('compliant',0)}  ·  "
        f"🔴 Non-compliant: {counts.get('non_compliant',0)}  ·  "
        f"🟠 Unknown: {counts.get('unknown',0)}  \n"
        f"**Inside zone:** {int(current.inside_zone.sum())}  ·  "
        f"**Active potential alerts:** {sum((idx,int(t)) in active for t in current.track_id)}  ·  "
        f"**Alerts triggered so far:** {alerts}"
    )


def monitor_state(workers, frames, zone, w, h, fps, stride, threshold, session):
    """The same rules as notebooks 15–17, applied to this run's tracked observations."""
    d = workers.copy()
    d = d[d.track_id.notna()].copy()
    d["track_id"] = d.track_id.astype(int)
    if d.duplicated(["frame","track_id"]).any():
        raise ValueError("Duplicate track observation")
    d["inside_zone"] = [in_polygon((x/w,y/h),zone) for x,y in zip(d.foot_x,d.foot_y)]
    mapping={}; add_aliases(mapping,d.sort_values(["frame","track_id"]).track_id)
    e = episodes(d[["track_id","frame","inside_zone","helmet_status","vest_status"]].to_dict("records"),
                 fps,stride,threshold)
    triggered=sorted([r for r in e if r["triggered"]], key=lambda r:(r["trigger_frame"],r["track_id"],r["missing_item"]))
    safe=[];active={}
    for i,r in enumerate(triggered,1):
        safe.append(public_alert({**r,"alert_id":i},mapping,session))
        for f in range(r["trigger_frame"],r["last_frame"]+1,stride):
            active.setdefault((f,r["track_id"]),[]).append(r["missing_item"])
    timeline=frames[["frame","video_time_sec"]].copy().sort_values("frame")
    for key in STATES:
        g=d[d.inside_zone & d.overall_status.eq(key)].groupby("frame").size()
        timeline[key]=timeline.frame.map(g).fillna(0).astype(int)
    timeline["in_zone"]=timeline[STATES].sum(axis=1)
    return d,mapping,e,pd.DataFrame(safe,columns=ALERT_FIELDS),active,timeline


def read_saved():
    s=load(TRACK_ROOT/"tracking_summary.json")
    selection=load(OPT_ROOT/"selected_model.json")
    if s["deployment_candidate"] != selection["candidate"] or s["checkpoint_sha256"] != selection["model_sha256"]:
        raise ValueError("Tracking replay does not match selected deployment checkpoint.")
    workers=pd.read_csv(TRACK_ROOT/"worker_observations.csv")
    frames=pd.read_csv(TRACK_ROOT/"frame_metrics.csv")
    if len(frames)!=s["processed_frames"] or int(workers.track_id.notna().sum())!=s["confirmed_worker_observations"]:
        raise ValueError("Saved tracking outputs are inconsistent.")
    return {"workers":workers,"frames":frames,"width":s["source_resolution"][0],"height":s["source_resolution"][1],
            "fps":s["source_fps"],"stride":s["stride"],"processing_fps":s["pipeline_processing_fps"],
            "label":"Saved PT480 benchmark · 760-frame local clip", "session":"pt480-saved",
            "source_video":ROOT/s["video"],"annotated_video":ROOT/s["annotated_video"],
            "truncated":False}


def run_uploaded(video_path, stride, limit, progress, zone, threshold, preview, status, raw_preview, config, model_label, condition, intensity, cover_clip=False, wall_budget=None):
    """One detector pass per sampled frame; person-only ByteTrack; session-only rendered MP4."""
    import torch
    torch.set_num_threads(2 if CLOUD else 3);cv2.setNumThreads(1)
    model, checkpoint_hash = load_detector(config)
    predict_args = dict(imgsz=int(config["imgsz"]),device="cpu",conf=.10,
                        rect=False,max_det=300,verbose=False,save=False)
    # RT-DETR is an end-to-end detector; do not impose YOLO-specific NMS.
    if config["family"] == "YOLO":
        predict_args.update(iou=.7,agnostic_nms=False)
    cap=cv2.VideoCapture(str(video_path))
    if not cap.isOpened():raise ValueError("Could not decode the video.")
    fps=float(cap.get(cv2.CAP_PROP_FPS));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps<=0 or w<=0 or h<=0:
        cap.release();raise ValueError("Invalid video metadata")
    if CLOUD:
        if w*h>3840*2160 or max(w,h)>4096:
            cap.release()
            raise ValueError("Cloud demo accepts video up to 4K; choose a short 720p or 1080p clip.")
        resize_scale=min(1.0,CLOUD_MAX_SIDE/max(w,h))
        w,h=max(1,round(w*resize_scale)),max(1,round(h*resize_scale))
    stride,target=sampling_plan(n,stride,limit,cover_clip)
    tracker=WorkerTracker(fps/stride)
    workers=[];frames=[];frame_idx=0;processed=0;start=time.perf_counter();truncated=False
    mapping={};ongoing={};alert_count=0
    live_run={"width":w,"height":h,"fps":fps,"source_video":None,
              "model_label":model_label,"condition":condition,"intensity":intensity}
    preview_at=0.0
    stop_reason=None
    mp4=None;encoding_error=None
    temp_dir=tempfile.TemporaryDirectory(prefix="ppe_render_")
    encoder=VideoEncoder(Path(temp_dir.name)/"annotated.mp4",fps/stride)
    progress.progress(0,text=f"Processing {target} sampled frames (stride {stride})...")
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            idx=frame_idx;frame_idx+=1
            if idx%stride:continue
            if processed>=limit:
                truncated=True;stop_reason="frame limit";break
            if CLOUD and processed and wall_budget is not None and time.perf_counter()-start>=wall_budget:
                truncated=True;stop_reason="processing-time budget";break
            if CLOUD and (frame.shape[1],frame.shape[0])!=(w,h):
                frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
            frame=distort_frame(frame,condition,intensity,idx)
            res=model.predict(frame,**predict_args)[0]
            boxes=res.boxes.cpu().numpy()
            persons=boxes[boxes.cls==0]
            ids=tracker.update(persons,frame)
            ds=[]
            for i,(box,score) in enumerate(zip(persons.xyxy,persons.conf)):
                b=clipped(box,w,h)
                if b is not None and (i in ids or float(score)>=.25):
                    ds.append(Detection(ids.get(i,-(i+1)),0,b,float(score)))
            for i,(box,c,s) in enumerate(zip(boxes.xyxy,boxes.cls,boxes.conf)):
                b=clipped(box,w,h);cid=int(c)
                if b is not None and cid!=0 and float(s)>=.25:
                    ds.append(Detection(-(len(persons)+i+1),cid,b,float(s)))
            a=associate(ds,"anatomical",.5,.10);by_id={d.id:d for d in ds}
            first_row=len(workers)
            for s in worker_status(ds,a):
                d=by_id[s["person_id"]];x1,y1,x2,y2=d.box
                workers.append(dict(frame=idx,video_time_sec=idx/fps,track_id=d.id if d.id>0 else None,
                    person_frame_id=d.id,x1=x1,y1=y1,x2=x2,y2=y2,foot_x=(x1+x2)/2,foot_y=y2,
                    person_score=d.score,helmet_status=s["helmet_status"],vest_status=s["vest_status"],
                    overall_status=s["overall_status"]))
            frames.append({"frame":idx,"video_time_sec":idx/fps})
            processed+=1
            current=pd.DataFrame(workers[first_row:],columns=WORKER_FIELDS)
            current=current[current.track_id.notna()].copy()
            current["track_id"]=current.track_id.astype(int)
            current["inside_zone"]=[in_polygon((x/w,y/h),zone) for x,y in zip(current.foot_x,current.foot_y)]
            add_aliases(mapping,sorted(current.track_id))
            ongoing,live_active,new_alerts=live_evidence(current,idx,fps,stride,threshold,ongoing)
            alert_count+=new_alerts
            rendered=render_frame(live_run,current,mapping,zone,live_active,idx,
                raw=raw_preview,frame_override=frame if raw_preview else None,
                ppe=ds if raw_preview else None)
            encoder.append(rendered)
            now=time.perf_counter()
            if processed==1 or now-preview_at>=0.35:
                preview.image(rendered,use_container_width=True)
                display_status(status,current,idx,fps,live_active,alert_count,mapping)
                elapsed=max(now-start,.001)
                eta=max(0,target-processed)*elapsed/processed
                progress.progress(min(processed/max(1,target),.99),
                    text=f"Processed {processed}/{target} samples · source frame {idx+1}/{n or '?'} · ETA ~{eta:.0f}s")
                preview_at=now
        if not processed:raise ValueError("No frames were processed.")
        if n>0 and frame_idx<n and not truncated:
            truncated=True;stop_reason="decoder ended before reported frame count"
        elapsed=time.perf_counter()-start
        coverage=min(n,frame_idx) if n>0 else frame_idx
        if truncated:
            coverage=min(coverage,int(frames[-1]["frame"])+stride)
        progress.progress(min(processed/max(1,target),.99),text="Finalizing playable MP4...")
        mp4,encoding_error=encoder.finish()
    finally:
        cap.release()
        encoder.abort()
        temp_dir.cleanup()
    progress.progress(min(processed/max(1,target),1.0) if truncated else 1.0,
        text=f"{'Stopped: '+str(stop_reason) if truncated else 'Finished'} · {processed} sampled frames · {coverage}/{n or '?'} source frames covered")
    return dict(workers=pd.DataFrame(workers,columns=WORKER_FIELDS),frames=pd.DataFrame(frames),
                width=w,height=h,fps=fps,stride=stride,processing_fps=processed/elapsed,
                label=f"{model_label} · {condition} ({intensity}%)",
                model_label=model_label,condition=condition,intensity=intensity,
                checkpoint_sha256=checkpoint_hash,imgsz=int(config["imgsz"]),
                session=f"live-{time.time_ns()}",
                source_video=None,annotated_video=None,truncated=truncated,stop_reason=stop_reason,
                source_frame_count=n,source_frames_covered=coverage,encoded_video=mp4,
                video_contains_source_pixels=bool(raw_preview),encoding_error=encoding_error)


def render_frame(run, d, mapping, zone, active, idx, raw=False, frame_override=None, ppe=None):
    w,h=run["width"],run["height"]
    vw=960;vh=max(240,round(vw*h/w))
    if raw and frame_override is not None:
        img=cv2.resize(frame_override,(vw,vh))
    elif raw and run["source_video"] is not None:
        cap=cv2.VideoCapture(str(run["source_video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
        ok,frame=cap.read();cap.release()
        if not ok:raise ValueError("Unable to read local source frame")
        img=cv2.resize(frame,(vw,vh))
    else:
        img=np.full((vh,vw,3),(31,39,48),np.uint8)
        for x in range(0,vw,80):cv2.line(img,(x,0),(x,vh),(45,54,64),1)
        for y in range(0,vh,80):cv2.line(img,(0,y),(vw,y),(45,54,64),1)
    z=np.rint(np.array(zone)*[vw-1,vh-1]).astype(np.int32)
    overlay=img.copy();cv2.fillPoly(overlay,[z],(0,132,240))
    img=cv2.addWeighted(overlay,.14,img,.86,0)
    cv2.polylines(img,[z],True,(0,160,255),2)
    if ppe is not None:
        for item in ppe:
            if item.class_id == 0:
                continue
            x1,y1,x2,y2=np.rint(np.array(item.box)*[vw/w,vh/h,vw/w,vh/h]).astype(int)
            color=(60,75,245) if item.class_id in (2,4) else (70,195,115)
            cv2.rectangle(img,(x1,y1),(x2,y2),color,1)
            cv2.putText(img,NAMES[item.class_id].replace("_"," "), (max(0,x1),max(12,y1-3)),
                        cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
    for r in d[d.frame==idx].itertuples(index=False):
        x1,y1,x2,y2=np.rint(np.array([r.x1/w,r.y1/h,r.x2/w,r.y2/h])*[vw,vh,vw,vh]).astype(int)
        color=COLOR[r.overall_status];tid=int(r.track_id)
        cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
        cv2.circle(img,((x1+x2)//2,y2),4,(0,160,255) if r.inside_zone else color,-1)
        label=f"{mapping[tid]} | {r.overall_status.replace('_',' ')}"
        if (idx,tid) in active:label+=" | ALERT"
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.47,1)
        x=max(0,min(x1,vw-tw-5));y=max(th+7,min(y1,vh-5))
        cv2.rectangle(img,(x,y-th-4),(x+tw+4,y+base),color,-1)
        cv2.putText(img,label,(x+2,y-2),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,0,0),1,cv2.LINE_AA)
    cv2.rectangle(img,(0,0),(vw,30),(17,26,35),-1)
    cv2.putText(img,("LOCAL VIDEO" if raw else "PIXEL-FREE PRIVACY VIEW")+f"  |  {idx/run['fps']:.2f}s" +
                (f"  |  {run.get('condition','Original')}" if raw else ""),
                (10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)


def replay_clip(run,d,mapping,zone,active,alert_df,options,idx,raw,rate,preview,status,progress):
    """Replay recorded observations in order, without rerunning inference."""
    sequence=[f for f in options if f>=idx]
    rows={int(f):g for f,g in d.groupby("frame",sort=False)}
    empty=d.iloc[:0]
    trigger_frames=sorted(round(t*run["fps"]) for t in alert_df.video_time_sec.astype(float))
    from bisect import bisect_right
    cap=None
    seen={t:mapping[t] for t in set(d.loc[d.frame<idx,"track_id"])}
    try:
        if raw:
            cap=cv2.VideoCapture(str(run["source_video"]))
            if not cap.isOpened():
                raise ValueError("Could not open original local video.")
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
        started=time.perf_counter()
        previous=idx-1
        for n,f in enumerate(sequence):
            frame=None
            if cap is not None:
                for _ in range(f-previous-1):
                    if not cap.grab():raise ValueError("End of video during replay.")
                ok,frame=cap.read()
                if not ok:raise ValueError("Could not read video frame.")
            previous=f
            current=rows.get(f,empty)
            # Fixed session aliases from already recorded tracking observations.
            for tid in current.track_id:seen[int(tid)]=mapping[int(tid)]
            delay=started+(f-idx)/run["fps"]/rate-time.perf_counter()
            if delay>0:time.sleep(delay)
            preview.image(render_frame(run,current,mapping,zone,active,f,raw,frame),
                          use_container_width=True)
            display_status(status,current,f,run["fps"],active,
                           bisect_right(trigger_frames,f),seen)
            if n%10==0 or n==len(sequence)-1:
                progress.progress((n+1)/len(sequence),text=f"Replay: frame {f}")
        progress.progress(1.0,text="Replay complete")
    finally:
        if cap is not None:cap.release()



# ---------------- Project showcase (reads existing artifacts only) ----------------
DATA_RESULTS = ROOT / "results/dataset"
DETECT_RESULTS = ROOT / "results/detection"
VIS = ROOT / "visualizations"
EXPERIMENTS = {
    "E01": "YOLO11n · 640 baseline",
    "E02": "RT-DETR-L · 640 baseline",
    "E03": "YOLO11n · minority oversampling",
    "E04": "YOLO11n · 960 resolution",
}

def artifact_json(path):
    try:
        if Path(path).is_file(): return load(path)
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read {Path(path).name}: {exc}")
    return {}

def artifact_csv(path):
    try:
        if Path(path).is_file():
            df = pd.read_csv(path)
            df.columns = df.columns.str.strip()
            return df
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"Could not read {Path(path).name}: {exc}")
    return pd.DataFrame()

def show_metrics(items):
    items = [(label, value) for label,value in items if value is not None]
    if not items: return
    for offset in range(0, len(items), 4):
        row=items[offset:offset+4]
        for col,(label,value) in zip(st.columns(len(row)),row):
            col.metric(label,value)

def percent(value): return f"{100*float(value):.2f}%" if value is not None else None
def number(value, digits=2): return f"{float(value):,.{digits}f}" if value is not None else None

def show_table(path, title=None, limit=100):
    df=artifact_csv(path)
    if not df.empty:
        if title: st.subheader(title)
        st.dataframe(df.head(limit).round(4),hide_index=True,use_container_width=True)
        if len(df)>limit: st.caption(f"Showing {limit} of {len(df):,} rows.")
    return df

def show_summary(path, label="Recorded summary"):
    d=artifact_json(path)
    if d:
        with st.expander(label): st.json(d)
    return d

def grouped_chart(df, index, cols, title, scale=1, ylabel=None):
    """Use grouped rather than stacked bars for independent quantities."""
    cols=[c for c in cols if c in df.columns]
    if df.empty or index not in df.columns or not cols: return
    import matplotlib.pyplot as plt
    plot=df.set_index(index)[cols].apply(pd.to_numeric,errors="coerce")*scale
    if plot.dropna(how="all").empty: return
    fig,ax=plt.subplots(figsize=(10,4.0))
    plot.plot.bar(ax=ax,color=["#147d92","#e3a23c","#6e8a59","#8170b3","#d05c53"][:len(cols)],width=.78)
    ax.set_title(title,loc="left",fontweight="bold")
    ax.set_xlabel("");ax.set_ylabel(ylabel or "")
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    ax.tick_params(axis="x",rotation=20)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc="best",fontsize=8)
    fig.tight_layout()
    st.pyplot(fig);plt.close(fig)

def figure_gallery(paths, key, heading="Saved visualizations"):
    """Only display charts selected by the tester. Review/example images may contain faces."""
    files=[]
    for p in paths:
        p=Path(p)
        if p.is_file() and p.suffix.lower() in (".png",".jpg",".jpeg"): files.append(p)
        elif p.is_dir():
            files.extend(sorted(x for x in p.glob("*") if x.is_file() and x.suffix.lower() in (".png",".jpg",".jpeg")))
    files=sorted(set(files),key=lambda p:str(p))
    if not files:
        st.caption("No saved figures found in this section. Run the associated notebook to generate them.")
        return
    st.subheader(heading)
    def label(p): return str(p.relative_to(ROOT)).replace("\\","/") if p.is_relative_to(ROOT) else p.name
    chosen=st.selectbox("Select figure",files,format_func=label,key=f"fig_{key}")
    sensitive=any(x in chosen.name.lower() for x in ("review","sample","gallery","batch","example","annotat","prediction","qualitative","cases","trajectories","footpoints"))
    if CLOUD and sensitive:
        st.caption("Private review imagery is unavailable in cloud mode.");return
    if sensitive and not st.checkbox("Display local review image (may include identifiable people)",key=f"privacy_{key}"):
        st.caption("This review image may include original source pixels. Enable only for a local demo.")
        return
    st.image(str(chosen),caption=label(chosen),use_container_width=True)

def overview_page():
    st.header("Project overview")
    st.write("A five-class computer vision pipeline for monitoring helmet and safety-vest compliance, "
             "associating PPE to workers, tracking workers through video and identifying persistent potential violations inside a configured zone.")
    dataset=artifact_json(DATA_RESULTS/"processed_dataset_summary.json")
    final=artifact_json(FINAL_ROOT/"final_evaluation_summary.json")
    t=final.get("test",{}).get("metrics",{})
    opt=artifact_json(TRACK_ROOT/"tracking_summary.json")
    show_metrics([("Dataset images",dataset.get("images")),("Target annotations",dataset.get("target_annotations")),
                  ("Held-out mAP50",percent(t.get("map50"))),("Optimized pipeline FPS",number(opt.get("pipeline_processing_fps")))])
    st.subheader("System architecture")
    st.markdown("**Video / image → YOLO11n or RT-DETR-L → ByteTrack → PPE association → danger-zone check → temporal persistence → privacy-preserving alert**")
    st.caption("Runtime: detect, track people, associate PPE to each track, evaluate zone membership, apply persistence and display alerts.")
    st.subheader("Project workflow")
    stages=[
        ("Data acquisition & audit","Verified image-label integrity, class distributions, bounding boxes and duplicate scenes."),
        ("Dataset preparation","Five classes, group-aware public split, retained negative/background images."),
        ("Model training","YOLO11n and RT-DETR-L baselines; minority-class oversampling; high-resolution YOLO."),
        ("Model selection","Validation-only comparison; object-size diagnostics; frozen CPU deployment candidate."),
        ("Worker monitoring","Anatomical PPE association; ByteTrack IDs; polygon occupancy and persistent violations."),
        ("Optimization & final evaluation","CPU latency and video throughput; held-out detection test; controlled image corruptions."),
    ]
    st.dataframe(pd.DataFrame(stages,columns=["Stage","Work completed"]),hide_index=True,use_container_width=True)
    st.subheader("Demonstration")
    st.write("Select **Live monitoring** in the sidebar to process the built-in clip or upload a new video. "
             "Select a trained detector and environmental distortion to compare behavior without retraining.")
    st.info("Research prototype: no independently annotated video/event ground truth; 10 FPS full-pipeline target was not reached in the recorded benchmark. No safety certification.")

def dataset_page():
    st.header("Dataset & exploratory data analysis")
    audit=artifact_json(DATA_RESULTS/"dataset_summary.json")
    d=artifact_json(DATA_RESULTS/"processed_dataset_summary.json")
    eda=artifact_json(DATA_RESULTS/"eda_overview_summary.json")
    near=artifact_json(DATA_RESULTS/"near_duplicate_summary.json")
    show_metrics([("Raw images",audit.get("total_images")),("Original annotations",audit.get("parsed_annotations")),
                  ("Target annotations",d.get("target_annotations",audit.get("target_annotations"))),("Audit issues",audit.get("total_issues"))])
    st.subheader("Original classes and target classes")
    classes=show_table(DATA_RESULTS/"class_distribution.csv")
    grouped_chart(classes,"class_name",["train","val"],"Original labels by split",ylabel="Bounding boxes")
    if not classes.empty and {"class_name","target_class","total"}<=set(classes.columns):
        selected=classes.target_class.astype(str).str.lower().isin(["true","1"])
        grouped_chart(classes[selected],"class_name",["total"],"Five target classes",ylabel="Bounding boxes")
    st.subheader("Processed dataset")
    splits=pd.DataFrame(list(d.get("split_counts",{}).items()),columns=["Split","Images"])
    grouped_chart(splits,"Split",["Images"],"Images after group-aware splitting",ylabel="Images")
    dist=show_table(DATA_RESULTS/"processed_class_distribution.csv","Processed annotation counts")
    if not dist.empty:
        ix=dist.columns[0]; grouped_chart(dist,ix,NAMES,"Five-class labels in each split",ylabel="Bounding boxes")
    show_metrics([("Background images retained",d.get("background_images")),("Group leakage detected",d.get("group_leakage_count")),
                  ("Exact hash leakage",d.get("exact_hash_leakage_count")),("Mean target boxes/image",number(eda.get("average_target_objects_per_image")))])
    st.subheader("Object sizes and annotation geometry")
    show_metrics([("Median image width",eda.get("median_image_width")),("Median image height",eda.get("median_image_height")),
                  ("Target annotation retention",f"{eda['annotation_retention_percentage']:.2f}%" if "annotation_retention_percentage" in eda else None)])
    sizes=show_table(DATA_RESULTS/"object_size_percentages_640.csv","Object size distribution at 640 px")
    show_table(DATA_RESULTS/"ppe_association_summary.csv","Ground-truth PPE overlap diagnostics")
    st.subheader("Near-duplicate screening")
    show_metrics([("Candidate pairs",near.get("candidate_pairs")),("Same scene",near.get("review_same_scene")),
                  ("Different",near.get("review_different")),("Uncertain",near.get("review_uncertain"))])
    st.caption("Manual candidate review is not proof of scene independence. Filename groups are not verified provenance.")
    show_table(DATA_RESULTS/"near_duplicate_thresholds.csv","Hash distance screening")
    st.subheader("Minority-class intervention")
    osdf=show_table(DATA_RESULTS/"class_imbalance/E03_class_distribution.csv")
    grouped_chart(osdf,"class",["original_instances","oversampled_instances"],"Training labels before and after oversampling",ylabel="Instances / repeated exposures")
    st.caption("Training-only repeats; validation unchanged. Repeated exposures are not new independent images.")
    figure_gallery([VIS/"dataset",VIS/"dataset/class_imbalance"],"dataset")
    show_summary(DATA_RESULTS/"annotation_analysis_summary.json","Annotation analysis details")
    show_summary(DATA_RESULTS/"processed_dataset_summary.json","Preparation details and limitations")

def training_page():
    st.header("Model training experiments")
    st.caption("Recorded Kaggle GPU training logs and validation summaries. No training is started by viewing this page.")
    rows=[]
    for eid,name in EXPERIMENTS.items():
        path=DETECT_RESULTS/eid
        val=artifact_json(path/"validation_summary.json");req=artifact_json(path/"training_requested.json")
        hist=artifact_csv(path/"results.csv")
        bench=artifact_json(path/"gpu_benchmark.json")
        if val or req or not hist.empty:
            rows.append({"Experiment":eid,"Model":name,"Input":req.get("imgsz"),"Requested epochs":req.get("epochs"),
                         "Recorded epochs":len(hist) if not hist.empty else None,"Validation mAP50 (%)":100*val["map50"] if "map50" in val else None,
                         "Validation mAP50–95 (%)":100*val["map50_95"] if "map50_95" in val else None,
                         "GPU mean latency (ms)":bench.get("mean_ms")})
    if rows:
        df=pd.DataFrame(rows);st.dataframe(df.round(2),hide_index=True,use_container_width=True)
        grouped_chart(df,"Experiment",["Validation mAP50 (%)","Validation mAP50–95 (%)"],"Validation results across training experiments",ylabel="%")
    else: st.warning("Extract the E01–E04 training artifacts into results/detection.")
    eid=st.selectbox("Inspect experiment",list(EXPERIMENTS),format_func=lambda e:f"{e} — {EXPERIMENTS[e]}")
    path=DETECT_RESULTS/eid
    log=artifact_csv(path/"results.csv")
    if not log.empty:
        if "epoch" not in log.columns:
            st.warning("Epoch column missing; showing log rows instead.")
            st.dataframe(log,hide_index=True,use_container_width=True)
        else:
            log=log.sort_values("epoch").set_index("epoch")
            groups=[("Training losses",[c for c in log if c.startswith("train/") and "loss" in c]),
                    ("Validation losses",[c for c in log if c.startswith("val/") and "loss" in c]),
                    ("Validation metrics",[c for c in log if c.startswith("metrics/")]),
                    ("Learning rate",[c for c in log if c.startswith("lr/")])]
            for title,cols in groups:
                if cols:
                    st.subheader(title);st.line_chart(log[cols].apply(pd.to_numeric,errors="coerce"))
            with st.expander("Epoch-by-epoch log"):st.dataframe(log.reset_index(),hide_index=True,use_container_width=True)
    else: st.info("Training history is not available for this experiment.")
    show_table(path/"validation_per_class.csv","Best checkpoint — per-class validation")
    req=artifact_json(path/"training_requested.json")
    if req:
        st.subheader("Training hyperparameters")
        keys=["epochs","imgsz","batch","optimizer","lr0","lrf","weight_decay","patience","seed","amp","deterministic"]
        st.dataframe(pd.DataFrame([(k,str(req[k])) for k in keys if k in req],columns=["Parameter","Requested value"]),hide_index=True,use_container_width=True)
    if (path/"args.yaml").is_file():
        with st.expander("Actual training configuration (args.yaml)"):st.code((path/"args.yaml").read_text(encoding="utf-8-sig"),language="yaml")
    figure_gallery([path,path/"validation_plots",VIS/"detection/baseline_comparison",VIS/"detection/final_comparison"],"training")
    show_summary(path/"training_wall_time.json","Training wall time")
    show_summary(path/"gpu_benchmark.json","GPU inference benchmark protocol")
    st.caption("Single seed; architectures, training settings and sample exposure counts differ. GPU latency is not local CPU pipeline speed.")

def evaluation_page():
    st.header("Detector evaluation & model selection")
    final=artifact_json(FINAL_ROOT/"final_evaluation_summary.json")
    test=final.get("test",{});tm=test.get("metrics",{})
    st.subheader("Final held-out test — frozen PT480")
    show_metrics([("Precision",percent(tm.get("precision"))),("Recall",percent(tm.get("recall"))),
                  ("mAP50",percent(tm.get("map50"))),("mAP50–95",percent(tm.get("map50_95")))])
    show_metrics([("Test images",test.get("images")),("Annotations",test.get("instances")),
                  ("Person recall",percent(tm.get("person_recall"))),("No-helmet recall",percent(tm.get("no_helmet_recall")))])
    if tm.get("person_recall_gate_pass") and tm.get("no_helmet_recall_gate_pass"):
        st.success("Held-out detector recall gates passed (person ≥ 90%; no-helmet ≥ 85%).")
    per=show_table(FINAL_ROOT/"heldout_test_per_class.csv","Held-out per-class metrics")
    grouped_chart(per,"class_name",["precision","recall","AP50","AP50_95"],"Held-out performance by class",100,"%")
    st.subheader("Validation-only model comparison")
    comparison=DETECT_RESULTS/"final_comparison"
    allm=show_table(comparison/"overall_validation_metrics.csv")
    grouped_chart(allm,"experiment",["precision","recall","mAP50","mAP50_95"],"E01–E04 validation metrics",100,"%")
    show_table(comparison/"violation_metrics.csv","Missing helmet / vest results")
    show_table(comparison/"efficiency_comparison.csv","Model complexity and training / GPU efficiency")
    show_table(comparison/"validation_recall_gates.csv","Validation selection gates")
    show_summary(comparison/"final_detection_comparison_summary.json","Recorded model-selection rationale")
    st.subheader("Small, medium and large object diagnostics")
    size=show_table(DETECT_RESULTS/"size_stratified/size_stratified_macro.csv")
    if not size.empty and {"experiment","size","AP50_95"}<=set(size.columns):
        p=size.pivot(index="size",columns="experiment",values="AP50_95").reindex(["small","medium","large"]).reset_index()
        grouped_chart(p,"size",[c for c in p.columns if c!="size"],"Size-conditioned macro AP50–95",100,"%")
    st.caption("Common 640 reference areas; custom area-conditioned diagnostic. Small-class support is sparse. Results do not establish statistical superiority.")
    figure_gallery([VIS/"detection/final_comparison",VIS/"detection/size_stratified"],"evaluation")
    show_summary(FINAL_ROOT/"heldout_test_summary.json","Frozen held-out test protocol and limitations")

def tracking_page():
    st.header("PPE association, tracking & safety logic")
    assoc=DETECT_RESULTS/"spatial_association"
    a=artifact_json(assoc/"spatial_association_summary.json")
    m=artifact_json(assoc/"manual_validation/ownership_validation_summary.json")
    st.subheader("Spatial association algorithms")
    show_table(assoc/"association_method_comparison.csv")
    show_metrics([("Matched-worker proxy agreement",percent(a.get("matched_worker_proxy_agreement",{}).get("overall_status"))),
                  ("AI-assisted reviewed rows",m.get("reviewed_rows")),("Review images",m.get("review_images"))])
    show_table(assoc/"manual_validation/ownership_method_comparison.csv","Ownership reference comparison")
    st.caption("IoA, center and anatomical methods tied on the resolved review sample. AI-assisted review of ground-truth boxes is not independent human ground truth.")
    st.subheader("ByteTrack diagnostics")
    tr=artifact_json(BASE_ROOT/"tracking_summary.json"); opt=artifact_json(TRACK_ROOT/"tracking_summary.json")
    rows=[]
    for label,r in [("640 baseline",tr),("480 optimized",opt)]:
        if r: rows.append({"Configuration":label,"Track IDs":r.get("track_ids"),"Processed frames":r.get("processed_frames"),
                           "Coverage (%)":r.get("high_conf_person_tracking_coverage_pct"),"Weighted continuity (%)":r.get("track_continuity_weighted_pct"),
                           "PPE association coverage (%)":r.get("ppe_association_coverage_pct"),"Pipeline FPS":r.get("pipeline_processing_fps")})
    if rows: st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,use_container_width=True)
    st.caption("Track IDs are not verified unique people; continuity and coverage are diagnostics on an unlabelled clip.")
    st.subheader("Danger-zone monitoring")
    z=artifact_json(ROOT/"results/violations/danger_zone/danger_zone_summary.json")
    show_metrics([("In-zone observations",z.get("inside_confirmed_observations")),("Track IDs in zone",z.get("track_ids_observed_inside")),
                  ("Observed entries",z.get("observed_entries")),("Observed exits",z.get("observed_exits"))])
    counts=pd.DataFrame(list(z.get("inside_status_counts",{}).items()),columns=["Status","Observations"])
    grouped_chart(counts,"Status",["Observations"],"In-zone worker-frame states",ylabel="Observations")
    st.subheader("Temporal violations & privacy")
    temporal=artifact_json(ROOT/"results/violations/temporal/temporal_summary.json")
    privacy=artifact_json(ROOT/"results/violations/privacy/privacy_summary.json")
    show_metrics([("Candidate episodes",temporal.get("candidate_episodes")),("Potential alerts",temporal.get("potential_alerts")),
                  ("Persistence (s)",temporal.get("persistence_sec")),("Exported actual alerts",privacy.get("exported_alert_records"))])
    show_table(ROOT/"results/violations/temporal/persistence_sensitivity.csv","Persistence sensitivity")
    if privacy:st.write("Pixel-free schematic output and session-local aliases minimize source imagery; trajectories can still be linkable.")
    st.caption("Illustrative zone; no verified event labels. Zero alerts is not proof of site safety.")
    figure_gallery([VIS/"detection/spatial_association",VIS/"detection/spatial_association/manual_validation",
                    VIS/"tracking",VIS/"tracking/danger_zone",VIS/"tracking/temporal",VIS/"optimization/optimized_tracking"],"tracking")
    show_summary(ROOT/"results/violations/temporal/temporal_summary.json","Temporal rule details")

def optimization_page():
    st.header("CPU optimization & robustness")
    opt=artifact_json(OPT_ROOT/"optimization_summary.json")
    sel=opt.get("selected",{})
    show_metrics([("Deployment candidate",sel.get("candidate")),("Detector FPS",number(sel.get("detector_fps"))),
                  ("Detector speedup",f"{sel['speedup_vs_PT640']:.2f}×" if "speedup_vs_PT640" in sel else None),
                  ("Validation mAP50–95",percent(sel.get("map50_95")))])
    perf=show_table(OPT_ROOT/"cpu_optimization_comparison.csv","CPU detector benchmark")
    grouped_chart(perf,"candidate",["mean_ms","p95_ms"],"Detector inference wall time",ylabel="Milliseconds")
    base=artifact_json(BASE_ROOT/"tracking_summary.json")
    optimized=artifact_json(TRACK_ROOT/"tracking_summary.json")
    if base and optimized:
        speed=pd.DataFrame({"Configuration":["640 baseline","480 optimized"],"Pipeline FPS":[base["pipeline_processing_fps"],optimized["pipeline_processing_fps"]]})
        grouped_chart(speed,"Configuration",["Pipeline FPS"],"Full video pipeline throughput",ylabel="Frames/second")
        if optimized.get("target_10_fps_pass"):st.success("Recorded 10 FPS full-pipeline target met.")
        else:st.warning(f"Recorded optimized pipeline: {optimized['pipeline_processing_fps']:.2f} FPS; target of 10 FPS not met.")
    st.caption("Detector-only speed excludes decoding, tracking, drawing and encoding. ONNX was skipped; no ONNX/OpenVINO speedup claimed.")
    st.subheader("Controlled robustness evaluation")
    rob=artifact_csv(ROOT/"results/robustness/robustness_comparison.csv")
    if rob.empty:
        rob=pd.DataFrame(artifact_json(FINAL_ROOT/"final_evaluation_summary.json").get("robustness",[]))
    if not rob.empty:
        st.dataframe(rob.round(4),hide_index=True,use_container_width=True)
        grouped_chart(rob,"condition",["map50_95","no_helmet_recall"],"Validation robustness",100,"%")
        grouped_chart(rob,"condition",["map50_95_change_pp","no_helmet_recall_change_pp"],"Change vs clean control",ylabel="Percentage points")
    show_table(ROOT/"results/robustness/robustness_per_class.csv","Per-class validation under corruptions")
    st.caption("Darkness, Gaussian blur and Gaussian noise were evaluated on controlled validation images, not independent field footage. Live video distortions are exploratory.")
    figure_gallery([VIS/"optimization",VIS/"optimization/optimized_tracking",VIS/"detection/final_evaluation"],"optimization")
    show_summary(OPT_ROOT/"optimization_summary.json","Optimization protocol and limitations")


# Dashboard style: native accessible controls, restrained blue/teal palette.
st.markdown("""<style>
.block-container{max-width:1450px;padding-top:1.8rem;padding-bottom:3rem}
div[data-testid="stMetric"]{border:1px solid rgba(120,140,155,.25);border-radius:10px;padding:13px 14px}
div[data-testid="stMetricLabel"]{font-size:.9rem}
</style>""",unsafe_allow_html=True)
st.title("PPE Compliance AI")
st.caption("Construction-site monitoring prototype · BS Artificial Intelligence · Computer Vision CCP")
with st.sidebar:
    st.header("Project navigation")
    st.caption("Cloud demo" if CLOUD else "Local demo")
    page=st.radio("Page",["Overview","Dataset & EDA","Training experiments","Detector evaluation",
                          "Tracking & safety","Optimization & robustness","Live monitoring"],
                  label_visibility="collapsed")
    st.divider()

PAGES={"Overview":overview_page,"Dataset & EDA":dataset_page,"Training experiments":training_page,
       "Detector evaluation":evaluation_page,"Tracking & safety":tracking_page,
       "Optimization & robustness":optimization_page}
if page in PAGES:
    PAGES[page]()
    st.stop()

selection=load(OPT_ROOT/"selected_model.json")
final=load(FINAL_ROOT/"final_evaluation_summary.json")
base=load(BASE_ROOT/"tracking_summary.json")
optimized=load(TRACK_ROOT/"tracking_summary.json")

with st.sidebar:
    st.header("Monitoring controls")
    source=st.radio("Video source",available_sources())
    if CLOUD:
        st.caption("Cloud mode: uploaded videos only. The original local footage and tracking records are not published.")
    display_mode=st.radio("Video display",["Video with tracking boxes","Pixel-free privacy view"],index=1 if CLOUD else 0)
    raw_preview=(display_mode=="Video with tracking boxes")
    if raw_preview:st.caption("Source pixels visible, not anonymized. Do not upload or display footage without permission.")
    if source == "Saved demonstration":
        st.caption("Saved replay: YOLO11n optimized, original video. Use a live source to switch detectors or apply distortions.")
    else:
        st.subheader("Detector")
        models=detector_options(selection)
        if not ENABLE_RTDETR:
            models={k:v for k,v in models.items() if v["family"]!="RTDETR"}
            st.caption("RT-DETR-L is disabled by default on free cloud hosting; an administrator can enable it in Secrets.")
        model_label=st.selectbox("Model",list(models),index=0)
        config=models[model_label]
        st.caption(f"{config['experiment']} · {config['imgsz']} px · CPU")
        if config["family"] == "RTDETR":
            st.warning("RT-DETR-L is substantially heavier than YOLO11n. CPU inference may be slow; a larger frame stride helps shorten the demo.")
        st.subheader("Robustness testing")
        condition=st.selectbox("Environmental condition",CONDITIONS)
        intensity=st.slider("Distortion intensity (%)",0,100,50,5,disabled=condition=="Original")
        if condition=="Original":intensity=0
        params=distortion_parameters(condition,intensity)
        if condition in ("Low light","Combined"):
            st.caption(f"Brightness multiplier: {params['brightness']:.2f}")
        if condition in ("Gaussian blur","Combined"):
            st.caption(f"Gaussian blur: {params['gaussian_kernel']}×{params['gaussian_kernel']}, sigma {params['gaussian_sigma']:.1f}")
        if condition in ("Gaussian noise","Combined"):
            st.caption(f"Gaussian noise sigma: {params['noise_std']:.1f}; seed {DISTORTION_SEED}")
        if condition=="Motion blur":
            st.caption(f"Horizontal motion kernel: {params['motion_kernel']} px")
        st.caption("Synthetic distortion is applied to each decoded frame before inference; the source video is unchanged.")
    st.subheader("Illustrative zone")
    zone_top=st.slider("Top boundary",.10,.80,.35,.05)
    zone_bottom=st.slider("Bottom boundary",.85,1.0,.95,.05)
    zone_top_left=st.slider("Top-left x",.0,.45,.20,.05)
    zone_bottom_left=st.slider("Bottom-left x",.0,.45,.05,.05)
    zone=[(zone_top_left,zone_top),(1-zone_top_left,zone_top),
          (1-zone_bottom_left,zone_bottom),(zone_bottom_left,zone_bottom)]
    threshold=st.selectbox("Persistence (seconds)",[.5,1.,2.],index=1)
    st.caption("1.0 s is the primary rule. Other settings are what-if diagnostics; no calibrated physical boundary.")
    st.divider()
    st.caption("Only upload authorized footage. This prototype does not certify worker safety.")

if source=="Saved demonstration":
    try:run=read_saved()
    except Exception as ex:st.error(str(ex));st.stop()
else:
    builtin=source=="Run built-in video live"
    local_path=ROOT/"assets/videos/construction_test_01.mp4"
    authorized=True
    if CLOUD:
        st.sidebar.caption("Uploads are transmitted to the cloud server. Use only short footage you have permission to process remotely.")
        authorized=st.sidebar.checkbox("I have permission to upload and process this video",value=False)
    upload=None if builtin else st.sidebar.file_uploader("Video file",type=["mp4","avi","mov","mkv"],disabled=not authorized)
    available=local_path.is_file() if builtin else upload is not None
    if builtin and not available:
        st.sidebar.error(f"Built-in video missing: {local_path}")
    if CLOUD:
        if upload is not None and upload.size>CLOUD_MAX_MB*1024**2:
            st.sidebar.error(f"Video exceeds the {CLOUD_MAX_MB} MiB cloud demo limit.")
            available=False
        available=available and authorized
    st.sidebar.subheader("Processing mode")
    heavy=config["family"]=="RTDETR"
    mode=st.sidebar.selectbox("Processing mode",["Fast — whole clip (sampled)","Balanced — whole clip (sampled)",
        "Full quality — every frame","Custom"],index=0 if CLOUD else 2)
    if CLOUD:
        max_frames=300 if heavy else 1000
        wall_budget=RTDETR_WALL_SECONDS if heavy else CLOUD_WALL_SECONDS
    else:
        max_frames=5000
        wall_budget=None
    cover_clip=mode.startswith(("Fast","Balanced"))
    if mode.startswith("Fast"):
        stride=10
        limit=min(120,max_frames)
    elif mode.startswith("Balanced"):
        stride=3
        limit=min(300,max_frames)
    elif mode.startswith("Full quality"):
        stride=1
        limit=max_frames
    else:
        stride=st.sidebar.selectbox("Frame stride",[1,2,3,5,10,15,30],index=2 if CLOUD else 0)
        limit=st.sidebar.number_input("Maximum processed frames",min_value=10,max_value=max_frames,
            value=min(120,max_frames),step=10)
        cover_clip=st.sidebar.checkbox("Increase stride to cover whole clip within frame limit",value=True)
    st.sidebar.caption(f"Requested stride: {stride} · up to {limit} inference samples.")
    if cover_clip:
        st.sidebar.caption("Stride may increase automatically for longer videos to cover the clip within the sample cap. Skipped frames are not inferred.")
    if CLOUD:
        st.sidebar.caption(f"Cloud processing budget: ~{wall_budget}s after model initialization; {CLOUD_MAX_SIDE}px input long side. Long/heavy runs may finish only a segment. Hosting resource limits can interrupt the run.")
    if st.sidebar.button("Clear processed video / results"):
        st.session_state.pop("video_run",None)
        st.session_state.pop("video_run_key",None)
    if builtin:
        identity=(str(local_path),local_path.stat().st_size,local_path.stat().st_mtime_ns) if available else None
    else:
        identity=(upload.name,hashlib.sha256(upload.getbuffer()).hexdigest()) if available else None
    run_key=(source,identity,model_label,condition,intensity,int(stride),int(limit),bool(raw_preview),
             bool(cover_clip),tuple(zone),threshold)
    if st.session_state.get("video_run_key")!=run_key:
        st.session_state.pop("video_run",None)
        st.session_state.pop("video_run_key",None)
    if st.sidebar.button("Start live tracking",type="primary",disabled=not available):
        st.session_state.pop("video_run",None)
        st.session_state.pop("video_run_key",None)
        st.subheader("Live tracking")
        st.caption(f"{model_label} · {condition} ({intensity}%) · ByteTrack. "
                   "Live preview refreshes during inference; a native MP4 player is provided after processing. "
                   "Playback speed is based on the original video timeline, not the CPU inference speed.")
        preview=st.empty()
        status=st.empty()
        bar=st.progress(0,text="Initializing model...")
        temp=None
        try:
            if builtin:
                video_path=local_path
            else:
                with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix,delete=False) as file:
                    temp=Path(file.name)
                    file.write(upload.getbuffer())
                video_path=temp
            st.session_state["video_run"]=run_uploaded(video_path,int(stride),int(limit),bar,zone,threshold,
                preview,status,raw_preview,config,model_label,condition,intensity,
                cover_clip=cover_clip,wall_budget=wall_budget)
            st.session_state["video_run_key"]=run_key
            preview.empty()
            status.empty()
        except (ValueError,FileNotFoundError,RuntimeError) as ex:
            st.error(f"Processing failed: {ex}")
        except Exception as ex:
            st.error(f"Processing failed ({type(ex).__name__}). Check the deployment logs." if CLOUD
                     else f"Processing failed: {type(ex).__name__}: {ex}")
        finally:
            if temp:temp.unlink(missing_ok=True)
    if CLOUD and not available:
        st.session_state.pop("video_run",None)
        st.session_state.pop("video_run_key",None)
    run=st.session_state.get("video_run") if available and st.session_state.get("video_run_key")==run_key else None
    if run is None:
        st.info("Choose a video, detector and environmental condition, then click Start live tracking.")
        st.stop()


if run.get("truncated"):
    st.warning(f"Partial run: {run.get('stop_reason') or 'configured limit'}; results cover only the processed segment.")
if run.get("source_frame_count"):
    st.caption(f"Source frames covered: {run['source_frames_covered']}/{run['source_frame_count']} · "
               f"Model-inferred frames: {len(run['frames'])} · actual stride: {run['stride']} · "
               f"sampled playback: {run['fps']/run['stride']:.2f} FPS. Skipped frames have no new detections.")
workers=run["workers"];frames=run["frames"]
d,mapping,ev,alert_df,active,timeline=monitor_state(workers,frames,zone,run["width"],run["height"],
                                                    run["fps"],run["stride"],threshold,run["session"])
inside=d[d.inside_zone]
st.caption(run["label"])
a,b,c,e=st.columns(4)
a.metric("Track IDs",len(mapping))
b.metric("Potential alerts",len(alert_df))
c.metric("In-zone observations",len(inside))
e.metric("Processing FPS",f"{run['processing_fps']:.2f}")
monitor,evaluation,alerts_tab=st.tabs(["Monitoring","Model evaluation","Alerts & privacy"])

with monitor:
    left,right=st.columns([2,1])
    with left:
        options=frames.frame.astype(int).tolist()
        raw=raw_preview and run["source_video"] is not None
        video=run.get("encoded_video")
        if video:
            st.subheader("Processed video")
            if run.get("video_contains_source_pixels"):
                st.warning("This processed video contains source pixels and is not anonymized. Keep it private.")
            else:
                st.caption("Pixel-free schematic video · no original footage or audio.")
            st.video(video,format="video/mp4")
            st.download_button("Download processed MP4",data=video,
                file_name="ppe_annotated.mp4" if run.get("video_contains_source_pixels") else "ppe_privacy.mp4",
                mime="video/mp4",key=f"mp4_{run['session']}")
            st.caption("Playback shows the recorded run; it does not rerun inference. Sampled video contains one rendered image per inferred frame.")
        elif run.get("encoding_error"):
            st.warning(run["encoding_error"]+" Tracking results and schematic replay are still available.")
        if raw_preview and not raw:
            st.caption("Frame inspector below is pixel-free for uploaded video; the MP4 above shows the selected display mode.")
        st.caption("The frame inspector is independent of the native MP4 player's position.")
        idx=st.select_slider("Start replay from frame / inspect a frame",options=options,value=options[0],key=f"frame_{run['session']}")
        speed=st.selectbox("Replay speed",[0.5,1.0,2.0],index=1,format_func=lambda x:f"{x:g}×")
        play=st.button("▶ Play continuous video",type="primary")
        preview=st.empty()
        replay_progress=st.empty()
    with right:
        st.subheader("Frame status")
        status=st.empty()
        table=st.empty()
    try:
        if play:
            replay_clip(run,d,mapping,zone,active,alert_df,options,idx,raw,speed,
                        preview,status,replay_progress)
            idx=options[-1]
        else:
            preview.image(render_frame(run,d,mapping,zone,active,idx,raw),use_container_width=True)
        current=d[d.frame==idx]
        seen_ids=set(d.loc[d.frame<=idx,"track_id"])
        display_status(status,current,idx,run["fps"],active,
            sum(round(t*run["fps"])<=idx for t in alert_df.video_time_sec.astype(float)),
            {t:mapping[t] for t in seen_ids})
        view=current[["track_id","helmet_status","vest_status","overall_status","inside_zone"]].copy()
        view["worker"]=view.track_id.map(mapping)
        table.dataframe(view[["worker","helmet_status","vest_status","overall_status","inside_zone"]],hide_index=True,use_container_width=True)
    except Exception as ex:
        st.error(f"Video preview failed: {ex}")
    st.subheader("In-zone monitoring history")
    st.line_chart(timeline.set_index("video_time_sec")[STATES],color=["#46b875","#eb5757","#efb442"])
    st.caption("Counts are confirmed track-frame observations, not unique people or independently verified violations.")
    if run.get("annotated_video") and run["annotated_video"].is_file():
        st.caption("The original optimized annotated video is available locally in outputs/videos. It includes source pixels.")

with evaluation:
    st.subheader("Frozen deployment candidate — YOLO11n PT480")
    st.caption("These are previously recorded evaluation metrics, not measurements of the current live run or RT-DETR.")
    test=final["test"]["metrics"];q1,q2,q3,q4=st.columns(4)
    q1.metric("Held-out mAP50",pct(test["map50"]))
    q2.metric("Held-out mAP50–95",pct(test["map50_95"]))
    q3.metric("Person recall",pct(test["person_recall"]))
    q4.metric("No-helmet recall",pct(test["no_helmet_recall"]))
    st.caption(f"150 held-out images · 684 annotations · recall targets: person ≥ 90%, no-helmet ≥ 85%. "
               f"Gate results: {'PASS' if test['person_recall_gate_pass'] else 'FAIL'} / "
               f"{'PASS' if test['no_helmet_recall_gate_pass'] else 'FAIL'}.")
    st.subheader("Accuracy / efficiency comparison")
    perf=pd.read_csv(OPT_ROOT/"cpu_optimization_comparison.csv")
    shown=perf[["candidate","map50","map50_95","person_recall","no_helmet_recall","mean_ms","detector_fps","eligible"]].copy()
    for k in ["map50","map50_95","person_recall","no_helmet_recall"]:shown[k]=(100*shown[k]).round(2)
    shown=shown.rename(columns={"map50":"mAP50 (%)","map50_95":"mAP50–95 (%)","person_recall":"Person recall (%)","no_helmet_recall":"No-helmet recall (%)","mean_ms":"Mean ms","detector_fps":"Detector FPS"})
    st.dataframe(shown.round(2),hide_index=True,use_container_width=True)
    speed=pd.DataFrame({"Full video pipeline FPS":[base["pipeline_processing_fps"],optimized["pipeline_processing_fps"]]},index=["640 baseline","480 optimized"])
    st.bar_chart(speed)
    if optimized["target_10_fps_pass"]:st.success("10 FPS full-pipeline target met on the saved clip.")
    else:st.warning(f"Full pipeline reached {optimized['pipeline_processing_fps']:.2f} FPS; 10 FPS target remains unmet.")
    st.subheader("Controlled robustness (validation)")
    rob=pd.DataFrame(final["robustness"])
    rob=rob.set_index("condition")[["map50_95","no_helmet_recall"]]*100
    st.bar_chart(rob,color=["#31859c","#e6b24b"])
    st.caption("Synthetic stress tests; not independent local video accuracy. Blur caused the largest measured mAP50–95 drop.")
    reference=[]
    for exp,name in [("E01","YOLO11n 640"),("E02","RT-DETR-L 640")]:
        path=ROOT/"results/detection"/exp/"validation_summary.json"
        if path.is_file():
            m=load(path)
            reference.append({"Experiment":exp,"Model":name,"Precision (%)":100*m["precision"],
                              "Recall (%)":100*m["recall"],"mAP50 (%)":100*m["map50"],
                              "mAP50–95 (%)":100*m["map50_95"]})
    if reference:
        st.subheader("Recorded baseline validation comparison")
        st.dataframe(pd.DataFrame(reference).round(2),hide_index=True,use_container_width=True)
        st.caption("Clean validation data at 640 px, not live corrupted-video results or held-out RT-DETR test metrics.")
    st.subheader("Evaluation scope")
    st.write("Ownership reference agreement: 54/54 resolved AI-assisted labels on annotated boxes. "
             "No independently labelled tracking or event ground truth. No validated false-alerts-per-hour result.")

with alerts_tab:
    st.subheader("Potential persistent PPE violations")
    st.write(f"**{len(ev)} candidate episodes · {len(alert_df)} triggered alerts** at {threshold:g} seconds.")
    if alert_df.empty:st.info("No continuous in-zone missing-PPE episode met the selected persistence threshold. This is not proof of safety.")
    st.dataframe(alert_df,hide_index=True,use_container_width=True)
    st.download_button("Download privacy-preserving alert CSV",alert_df.to_csv(index=False).encode("utf-8"),
                       file_name="privacy_alerts.csv",mime="text/csv")
    st.caption("Export includes session-local aliases, item and relative time only; no face images, raw track IDs or box coordinates.")
    sample=ROOT/"results/violations/privacy/synthetic_alert_example.json"
    if sample.is_file():
        with st.expander("Synthetic alert format example (not an actual violation)"):
            st.json(load(sample))
    st.warning("Aliases and trajectories are pseudonymous, not guaranteed anonymous. The monitored clip is short and the zone is illustrative.")
