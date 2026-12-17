import unittest
from votra.gesture_events import GestureEvents
def hand(side="Left",gesture="Thumb_Up",score=.9):
    return {"handedness_candidates":[{"label":side,"raw_score":.95}],
            "gesture_candidates":[{"label":gesture,"raw_score":score}]}
def report(t,*hands):
    return {"schema":"votra.human-perception.v1","timestamp_ms":t,"independent_gesture_hands":list(hands)}
class GestureTest(unittest.TestCase):
    def test_continuous_and_independent(self):
        for i in range(100):
            s=GestureEvents();t=i*1000
            for dt in (0,40,80):
                r=s.update(report(t+dt,hand(),hand("Right","Open_Palm")))
            self.assertTrue(all(o["status"]=="repeated_gesture_candidate" for o in r["observations"]))
            self.assertEqual(r["observations"][0]["samples"],3)
            self.assertFalse(r["robot_control_authorized"])
    def test_loss_and_ambiguity(self):
        s=GestureEvents();s.update(report(0,hand()))
        self.assertEqual(s.update(report(40,hand(),hand()))["observations"][0]["status"],"unresolved")
        self.assertEqual(s.update(report(80,hand()))["observations"][0]["samples"],1)
        self.assertEqual(s.update(report(400,hand()))["observations"][0]["samples"],1)
        self.assertEqual(s.update(report(440))["observations"],[])
        self.assertEqual(s.update(report(480,hand()))["observations"][0]["samples"],1)
    def test_invalid(self):
        s=GestureEvents();s.update(report(0))
        with self.assertRaises(ValueError):s.update(report(0))
        with self.assertRaises(ValueError):s.update(report(40,hand(score=float("nan"))))
