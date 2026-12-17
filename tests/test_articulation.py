import unittest
import numpy as np
from votra.articulation import measure,human_angles,summarize
class ArticulationTest(unittest.TestCase):
    def test_known_angles(self):
        for angle in range(10,171,5):
            r=np.radians(angle)
            a=measure([[1,0,0],[0,0,0],[np.cos(r),np.sin(r),0]],{"hinge":(0,1,2)})
            self.assertAlmostEqual(a["hinge"],angle,places=6)
        self.assertIsNone(measure([[0,0],[0,0],[1,0]],{"joint":(0,1,2)})["joint"])
    def test_motion_gap(self):
        r=summarize([(0,90),(.1,70),(.2,50),(.3,None),(.4,50),(.5,50)])
        self.assertEqual(r["segments"][0]["status"],"articulation_change_candidate")
        self.assertEqual(r["segments"][1]["status"],"insufficient_or_small_change")
        self.assertEqual(r["segments"][0]["net_change_deg"],-40)
        self.assertFalse(r["robot_control_authorized"])
        with self.assertRaises(ValueError):summarize([(0,90),(0,90)])
    def test_visibility(self):
        points=[{"xyz":[float(i),float(i%3),1.],"visibility":1.} for i in range(33)]
        points[13]["visibility"]=.1
        r=human_angles({"schema":"votra.human-perception.v1","timestamp_ms":0,"pose_model_world_landmarks":points,
             "holistic_hands":{"left":{"model_world_landmarks":[]},"right":{"model_world_landmarks":[]}}})
        self.assertIsNone(r["angles_deg"]["body"]["left_elbow"])
        self.assertIsNotNone(r["angles_deg"]["body"]["right_elbow"])
