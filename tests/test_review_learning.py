import tempfile,unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ImportError:
    torch=None
from votra.review_learning import ReviewLearner,features,DIM
def rows(prefix):
    out=[]
    for i in range(12):
        y=i%2;v=np.zeros(DIM);v[0]=.9 if y else -.9;v[1]=(i%3)*.05
        out.append({"id":prefix+str(i),"group":prefix+"group"+str(i),"label":y,"features":v.tolist(),"reviewed":True})
    return out
class FeatureTest(unittest.TestCase):
    def test_adapter(self):
        self.assertEqual(len(features({"range_deg":[10,90],"interval_s":[0,1],"samples":5,"net_change_deg":80})),DIM)
@unittest.skipIf(torch is None,"Optional PyTorch")
class LearningTest(unittest.TestCase):
    def test_train_replay_guard_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.sqlite";train=rows("train");hold=rows("hold")
            with ReviewLearner(p) as m:
                self.assertEqual(m.predict(train[0]["features"])["status"],"no_approved_model")
                r=m.train(train,hold)
                self.assertTrue(r["promoted"]);self.assertEqual(r["after"]["balanced_accuracy"],1.)
                r=m.train(train+rows("next"),hold)
                self.assertTrue(r["warm_started"]);self.assertFalse(r["promoted"]);self.assertEqual(r["active_version"],1)
                with self.assertRaises(ValueError):m.train(rows("other"),hold)
                with self.assertRaises(ValueError):m.train(train+rows("next"),rows("newhold"))
                with self.assertRaises(ValueError):m.train(train,train)
                m.rollback(1)
            with ReviewLearner(p) as m:
                self.assertEqual(m.predict(train[1]["features"])["label_candidate"],1)
                self.assertFalse(m.predict(train[1]["features"])["execution_authorized"])
