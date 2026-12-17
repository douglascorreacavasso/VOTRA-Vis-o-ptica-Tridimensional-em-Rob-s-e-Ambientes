"""Real upstream inference smoke test; explicit local assets, no implicit downloads."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from votra.human_perception import MediaPipeHuman
from votra.gesture_events import GestureEvents
from votra.articulation import human_angles
def main():
    p=argparse.ArgumentParser()
    for name in ("holistic","gesture","pose-image","hand-image","out"):p.add_argument("--"+name,required=True)
    a=p.parse_args()
    with MediaPipeHuman(a.holistic,a.gesture,video=False) as m:
        pose=m.observe(np.asarray(Image.open(a.pose_image).convert("RGB")))
        hand=m.observe(np.asarray(Image.open(a.hand_image).convert("RGB")))
    assert len(pose["pose_landmarks"])==33, "No full pose on upstream test image"
    assert any(len(h["image_landmarks"])==21 for h in hand["independent_gesture_hands"]), "No hand detected"
    with MediaPipeHuman(a.holistic,a.gesture,video=True) as m:
        rgb=np.asarray(Image.open(a.pose_image).convert("RGB"))
        first=m.observe(rgb,0); second=m.observe(rgb,40)
        assert len(first["pose_landmarks"])==33 and len(second["pose_landmarks"])==33
    with MediaPipeHuman(a.holistic,a.gesture,video=True) as m:
        image=np.asarray(Image.open(a.hand_image).convert("RGB"))
        events=GestureEvents(min_score=.5)
        for t in (0,40,80):
            observed=m.observe(image,t)
            result=events.update(observed)
        assert any(o["status"]=="repeated_gesture_candidate" and o.get("label")=="Thumb_Up" for o in result["observations"]), result
    angles=human_angles(pose)
    assert any(v is not None for v in angles["angles_deg"]["body"].values()), angles
    Path(a.out).write_text(json.dumps({"pose":pose,"hand":hand,"video_second":second,"gesture_event":result,"articulation":angles},allow_nan=False,indent=2),encoding="utf-8")
if __name__=="__main__":main()
