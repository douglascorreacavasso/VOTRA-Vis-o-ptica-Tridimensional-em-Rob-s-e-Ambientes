import unittest
import numpy as np
from votra.pose_graph import optimize

def pose(x,y=0):
    p=np.eye(4);p[:2,3]=[x,y];return p.tolist()

def report(drift=.16):
    truth=np.array([0,.2,.4,.2,0.])
    xs=truth+np.linspace(0,drift,len(truth))
    return dict(trajectory=[dict(frame=i,world_from_camera=pose(x)) for i,x in enumerate(xs)],
                revisit_diagnostics=[dict(status="revisit_candidate",reference_frame=0,frame=4,
                    depth_check_support=.95,alternative_world_from_camera=pose(0.))]),truth

class PoseGraphTests(unittest.TestCase):
    def test_50_loops_reduce_known_translation_error(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                r,truth=report(np.random.default_rng(seed).uniform(.05,.25))
                a=optimize(r)
                self.assertEqual(a["status"],"translation_correction_candidate",a)
                old=np.array([p["world_from_camera"][0][3] for p in r["trajectory"]])
                new=np.array([p["world_from_camera"][0][3] for p in a["trajectory"]])
                self.assertLess(np.mean(abs(new-truth)),np.mean(abs(old-truth))*.25)
                self.assertEqual(new[0],0.)
                self.assertFalse(a["map_corrected"])
                self.assertTrue(a["requires_refusion"])
    def test_reject_large_or_conflicting_loops(self):
        r,_=report(1.5)
        self.assertEqual(optimize(r)["status"],"rejected")
        r,_=report()
        r["revisit_diagnostics"].append(dict(status="revisit_candidate",reference_frame=1,frame=4,
            depth_check_support=.99,alternative_world_from_camera=pose(1.)))
        self.assertEqual(optimize(r)["status"],"rejected")
    def test_no_loop_or_gap(self):
        r,_=report();r["revisit_diagnostics"]=[]
        self.assertEqual(optimize(r)["reason"],"no_eligible_loop")
        r["trajectory"][1]["frame"]=10
        with self.assertRaises(ValueError):optimize(r)

if __name__=="__main__":unittest.main()
