"""Bounded observation history, not a world map or proof of hidden objects."""
import math


class ObservationMemory:
    def __init__(self,max_missing_frames=30,max_entries=256):
        if type(max_missing_frames)!=int or max_missing_frames<1 or type(max_entries)!=int or max_entries<1:
            raise ValueError("Invalid memory bounds")
        self.max_missing_frames=max_missing_frames
        self.max_entries=max_entries
        self.frame=-1
        self.records={}
        self.last=None

    def update(self,scene,timestamp):
        t=float(timestamp)
        if not math.isfinite(t) or (self.last is not None and t<=self.last):
            raise ValueError("Non-increasing observation time")
        regions,tracks=scene["regions"],scene["tracks"]
        if len(regions)!=len(tracks):raise ValueError("Region/track mismatch")
        ids=[track["track_id"] for track in tracks]
        if len(set(ids))!=len(ids):raise ValueError("Duplicate track ID")
        self.frame+=1;self.last=t
        visible=set(ids); events=[]
        for region,track in zip(regions,tracks):
            i=track["track_id"];prev=self.records.get(i)
            if prev is None:
                events.append(dict(track_id=i,event="first_observation"))
            elif prev["last_frame"]<self.frame-1:
                events.append(dict(track_id=i,event="track_observed_again",association="tracker_hypothesis"))
            self.records[i]=dict(track_id=i,label=region["label"],last_frame=self.frame,
                                 last_tracking_timestamp=t,last_bbox_px=list(region["bbox_px"]))
        for i,rec in list(self.records.items()):
            gap=self.frame-rec["last_frame"]
            if i not in visible and gap==1:
                events.append(dict(track_id=i,event="not_observed"))
            if gap>self.max_missing_frames:
                del self.records[i]
        if len(self.records)>self.max_entries:
            for i in sorted(self.records,key=lambda k:self.records[k]["last_frame"])[:len(self.records)-self.max_entries]:
                del self.records[i]
        missing=[dict(rec,status="not_observed",missing_frames=self.frame-rec["last_frame"],
                      current_position=None,reason="unknown")
                 for i,rec in sorted(self.records.items()) if i not in visible]
        return dict(scope="session_only",missing=missing,events=events,
                    note="Historical observations only; disappearance does not establish occlusion.")
