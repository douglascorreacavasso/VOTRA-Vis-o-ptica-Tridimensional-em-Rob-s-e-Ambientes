import unittest
from types import SimpleNamespace as N
from votra.human_perception import normalize,FINGERS,MediaPipeHuman
import tempfile

def pts(n):return [N(x=.5,y=.4,z=.1,visibility=.9,presence=.8) for _ in range(n)]
def holistic():
    return N(pose_landmarks=pts(33),pose_world_landmarks=pts(33),face_landmarks=pts(478),
             left_hand_landmarks=pts(21),left_hand_world_landmarks=pts(21),
             right_hand_landmarks=pts(21),right_hand_world_landmarks=pts(21))
def gesture():
    return N(hand_landmarks=[pts(21)],hand_world_landmarks=[pts(21)],handedness=[[N(score=.9,category_name="Left")]],
             gestures=[[N(score=.8,category_name="Open_Palm")]])
class HumanTest(unittest.TestCase):
    def test_complete_structure(self):
        r=normalize(holistic(),gesture(),20,[640,480])
        self.assertEqual(len(r["pose_landmarks"]),33)
        self.assertEqual(len(r["face_landmarks"]),478)
        self.assertEqual(sum(len(h["image_landmarks"]) for h in r["holistic_hands"].values()),42)
        self.assertEqual(len(FINGERS),5)
        self.assertEqual(r["independent_gesture_hands"][0]["gesture_candidates"][0]["label"],"Open_Palm")
        self.assertFalse(r["robot_control_authorized"])
    def test_invalid(self):
        h=holistic();h.pose_landmarks=pts(32)
        with self.assertRaises(ValueError):normalize(h,gesture(),0,[1,1])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):MediaPipeHuman(d,d)
