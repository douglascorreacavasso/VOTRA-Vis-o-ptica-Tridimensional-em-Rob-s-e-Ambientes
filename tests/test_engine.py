import unittest
import numpy as np
from votra.engine import describe_objects, detect_multiscale, Engine
from votra.cena3d import Camera
from votra.ocrota_depth import metric_depth
from votra.ocrota_quality import cross_check

class Stub:
    def predict(self,rgb,threshold=.65):
        return [dict(label="chair",score=.9,xyxy=[8,8,24,24])]

class Tests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((32,32,3),np.uint8)
        self.d=Stub().predict(self.rgb)
        self.cam=Camera(100,100,16,16)
    def test_no_fake_meters(self):
        r=describe_objects(self.rgb,self.d,relative=np.arange(1024).reshape(32,32))["regions"][0]
        self.assertIsNone(r["distance_m"])
        self.assertIsNotNone(r["relative_nearness"])
    def test_metric(self):
        r=describe_objects(self.rgb,self.d,depth=np.full((32,32),2.),camera=self.cam)["regions"][0]
        self.assertEqual(r["distance_m"],2.)
        self.assertEqual(r["center_xyz_m"][2],2.)
    def test_missing_and_mixed_depth(self):
        z=np.full((32,32),np.nan)
        r=describe_objects(self.rgb,self.d,depth=z,camera=self.cam)["regions"][0]
        self.assertIsNone(r["distance_m"])
        z[:,:16]=1.;z[:,16:]=3.
        r=describe_objects(self.rgb,self.d,depth=z,camera=self.cam)["regions"][0]
        self.assertEqual(r["depth_status"],"mixed_depth")
        self.assertIsNone(r["distance_m"])
    def test_no_calibration(self):
        with self.assertRaises(ValueError):
            describe_objects(self.rgb,self.d,depth=np.ones((32,32)))
    def test_tracking(self):
        e=Engine(Stub())
        a,_=e.process(self.rgb,1.)
        b,_=e.process(self.rgb,2.)
        self.assertEqual(a["tracks"][0]["track_id"],b["tracks"][0]["track_id"])
    def test_material_integration_preserves_geometry(self):
        from vision_common.material import MATERIALS
        m=dict(feature_version=1,materials=list(MATERIALS),w=np.zeros((537,32)).tolist(),b=[0]*32,v=np.zeros((32,4)).tolist(),c=[5,0,0,0])
        z=np.full((32,32),2.)
        plain,_=Engine(Stub()).process(self.rgb,1.,depth=z,camera=self.cam)
        rich,_=Engine(Stub(),material_model=m).process(self.rgb,1.,depth=z,camera=self.cam)
        r=rich["regions"][0];p=plain["regions"][0]
        self.assertNotIn("material_appearance",p)
        self.assertEqual(r["material_appearance"]["material_candidate"],"paper")
        self.assertFalse(r["material_appearance"]["composition_verified"])
        self.assertEqual(r["center_xyz_m"],p["center_xyz_m"])
        self.assertEqual(r["distance_m"],p["distance_m"])
    def test_structure_depth_independent_of_shading(self):
        a=np.full((100,120,3),160,np.uint8);a[:,60:]=60
        cam=Camera(180,180,60,50)
        class Wide:
            def predict(self,rgb,threshold=.65):
                return [dict(label="surface",score=.9,xyxy=[10,10,110,90])]
        z=np.full(a.shape[:2],2.,np.float32)
        s,_=Engine(Wide(),structure=True).process(a,1.,depth=z,camera=cam)
        self.assertEqual(s["regions"][0]["surface_structure"]["kind"],"planar_candidate")
        self.assertFalse(any(l["mesh_boundary_candidate"] for l in s["structure"]["lines"]))
        rgb_only,_=Engine(Wide(),structure=True).process(a,1.)
        self.assertEqual(rgb_only["regions"][0]["surface_structure"]["kind"],"unknown")
        self.assertIsNone(rgb_only["regions"][0]["distance_m"])
    def test_stereo_formula_and_crosscheck(self):
        f=np.full((5,8),2.,np.float32)
        r=f.copy();r[2,2]=5
        checked=cross_check(f,r)
        z=metric_depth(checked,100,.1)
        self.assertTrue(np.isnan(z[2,4]))
        self.assertAlmostEqual(float(z[1,5]),5.)
    def test_tiled(self):
        rows=detect_multiscale(Stub(),np.zeros((180,180,3),np.uint8),True)
        self.assertEqual(len(rows),4)

if __name__=="__main__": unittest.main()
