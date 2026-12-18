"""Minimal session-local pseudonymous alert records; no source pixels."""
def aliases(track_ids):
    ids=sorted(set(int(x) for x in track_ids))
    if any(x<=0 for x in ids):raise ValueError("Expected confirmed positive track IDs")
    return {t:f"W{i:03d}" for i,t in enumerate(ids,1)}

def public_alert(row, mapping, session):
    item=row["missing_item"]
    if item not in ("helmet","vest"):raise ValueError("Invalid item")
    return {"session":session,"alert_id":int(row["alert_id"]),
            "worker_alias":mapping[int(row["track_id"])],"missing_item":item,
            "video_time_sec":round(float(row["trigger_sec"]),3),
            "elapsed_evidence_sec":round(float(row["trigger_sec"])-float(row["start_sec"]),3),
            "event_type":"potential_persistent_ppe_violation"}
