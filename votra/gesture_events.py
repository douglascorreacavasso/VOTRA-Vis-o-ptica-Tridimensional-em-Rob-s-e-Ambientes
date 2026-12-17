"""Temporal aggregation of upstream MediaPipe gesture classifications, not identity tracking."""
import math

class GestureEvents:
    def __init__(self, *, min_score=.65,min_samples=3,min_duration_ms=80,max_gap_ms=250):
        if not math.isfinite(min_score) or not 0<min_score<=1 or any(type(v) is not int for v in (min_samples,min_duration_ms,max_gap_ms)) or not 2<=min_samples<=100 or not 0<=min_duration_ms<=10000 or not 1<=max_gap_ms<=10000:
            raise ValueError("Invalid gesture thresholds")
        self.score=min_score;self.samples=min_samples;self.duration=min_duration_ms;self.gap=max_gap_ms
        self._last=None;self._states={}
    def update(self, report):
        if report.get("schema")!="votra.human-perception.v1":raise ValueError("Expected MediaPipe human report")
        t=report["timestamp_ms"]
        if type(t) is not int or t<0 or (self._last is not None and t<=self._last):raise ValueError("Increasing video milliseconds required")
        hands=report["independent_gesture_hands"]
        if len(hands)>4:raise ValueError("Hand budget exceeded")
        def top(rows):
            valid=[]
            for r in rows:
                s=r["raw_score"];label=r["label"]
                if not isinstance(label,str) or not label or isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) or not 0<=s<=1:
                    raise ValueError("Invalid classification")
                valid.append((s,label))
            valid.sort(reverse=True)
            if not valid or valid[0][0]<self.score or (len(valid)>1 and valid[0][0]-valid[1][0]<.1):return None
            return valid[0]
        candidates={"Left":[],"Right":[]}; unresolved=0
        for hand in hands:
            side=top(hand["handedness_candidates"]);gesture=top(hand["gesture_candidates"])
            if side is None or side[1] not in candidates:
                unresolved+=1;continue
            candidates[side[1]].append(gesture)
        # An unresolved hand could be either side, so do not accumulate either.
        states={};observations=[]
        for side,values in candidates.items():
            if unresolved or len(values)!=1 or values[0] is None or values[0][1] in ("None","Unknown"):
                if values or unresolved:observations.append({"handedness_candidate":side,"status":"unresolved"})
                continue
            score,label=values[0];old=self._states.get(side)
            contiguous=old is not None and old["label"]==label and t-old["last_ms"]<=self.gap
            state={"label":label,"start_ms":old["start_ms"] if contiguous else t,
                   "last_ms":t,"samples":old["samples"]+1 if contiguous else 1,
                   "min_raw_score":min(score,old["min_raw_score"]) if contiguous else score}
            states[side]=state
            stable=state["samples"]>=self.samples and t-state["start_ms"]>=self.duration
            observations.append({"handedness_candidate":side,**state,
                                 "status":"repeated_gesture_candidate" if stable else "collecting"})
        self._states=states;self._last=t
        return {"schema":"votra.gesture-events.v1","timestamp_ms":t,"observations":observations,
                "identity_verified":False,"gesture_accuracy_verified":False,"robot_control_authorized":False}
