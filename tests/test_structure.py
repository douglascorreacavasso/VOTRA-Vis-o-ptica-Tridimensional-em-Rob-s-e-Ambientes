import unittest
import numpy as np
import cv2
from vision_common.structure import analyze,photometric,contour_shape,depth_surface
from vision_common.structure_memory import record,compare

def scene(seed=1):
    rng=np.random.default_rng(seed)
    rgb=np.full((256,320,3),[170,165,160],np.uint8)
    cv2.rectangle(rgb,(30,30),(130,170),(60,120,180),-1)
    cv2.circle(rgb,(225,125),55,(140,60,90),-1)
    for _ in range(80):
        x,y=rng.integers([8,8],[310,246]);cv2.circle(rgb,(int(x),int(y)),int(rng.integers(1,4)),(90,90,90),-1)
    return rgb
class StructureTests(unittest.TestCase):
    def test_shadow_not_depth(self):
        a=scene();b=a.copy();b[:,160:]=(b[:,160:].astype(float)*.45).astype(np.uint8)
        masks,_,r=photometric(b,a)
        self.assertGreater(masks["lighting_change_candidate"][:,170:].mean(),.85)
        self.assertLess(masks["lighting_change_candidate"][:,:150].mean(),.01)
        self.assertFalse(r["shadow_verified"])
        d,m,_=analyze(b,reference=a)
        self.assertTrue(d["lines"]);self.assertFalse(any(l["mesh_boundary_candidate"] for l in d["lines"]))
        self.assertTrue(d["curves"]);self.assertFalse(any(l["mesh_boundary_candidate"] for l in d["curves"]))
        self.assertEqual(d["surface"]["kind"],"unknown")
        self.assertTrue(any(q['edge_class']=='lighting_boundary_candidate' for q in d['lines']))
    def test_low_signal_and_contours(self):
        a=scene();a[:20]=0
        m,enh,r=photometric(a);self.assertTrue(m["low_signal"][:20].all());self.assertTrue((enh[:20]==0).all())
        t=np.linspace(0,2*np.pi,180);pts=np.column_stack((80+50*np.cos(t),80+50*np.sin(t)))
        self.assertEqual(contour_shape(pts)["kind"],"circular_arc_candidate")
        self.assertEqual(contour_shape(np.column_stack((np.arange(100),np.arange(100)*.5)))["kind"],"straight")
        mask=np.zeros(a.shape[:2],np.uint8);cv2.circle(mask,(160,128),50,1,-1)
        r,_,_=analyze(a,mask=mask)
        self.assertTrue(any(c["kind"]=="circular_arc_candidate" for c in r["contours"]))
    def test_surface_depth(self):
        y,x=np.mgrid[:100,:120];intr=[180,180,60,50]
        plane=2/(1+.08*(x-60)/180)
        self.assertEqual(depth_surface(plane,intr)["kind"],"planar_candidate")
        # Ray-sphere intersection: true curved geometry independent of shading.
        xx=(x-60)/180;yy=(y-50)/180;A=1+xx*xx+yy*yy;B=-6.;C=9-1.5**2
        curved=(-B-np.sqrt(B*B-4*A*C))/(2*A)
        self.assertEqual(depth_surface(curved,intr,noise_m=.003)["kind"],"curved_surface_candidate")
        step=plane.copy();step[:,60:]+=1
        self.assertEqual(depth_surface(step,intr)["kind"],"unknown")
        plane[:80]=np.nan;self.assertEqual(depth_surface(plane,intr)["kind"],"unknown")
    def test_zoom_memory(self):
        a=scene();m=record(a)
        b=cv2.resize(a,None,fx=1.5,fy=1.5);b=np.uint8(b*.75)
        r=compare(m,b);self.assertEqual(r["status"],"registered_2d_structure_candidate",r)
        self.assertAlmostEqual(r["scale_candidate"],1.5,delta=.08)
        self.assertTrue(r["transferred_prior"]["lines_px"])
        self.assertFalse(r["transferred_prior"]["verified_against_current_geometry"])
        self.assertEqual(compare(m,np.zeros_like(a))["status"],"unknown")
    def test_micro_detail_native(self):
        a=np.full((1024,1600,3),150,np.uint8);cv2.line(a,(900,700),(918,700),(60,60,60),2)
        r,_,_=analyze(a)
        self.assertTrue(r["native_scan_complete"])
        self.assertGreater(r["micro_segments_detected"],0)
        self.assertTrue(any(abs(x-909)<25 and abs(y-700)<10 for x,y in r["detail_points_px"]))


class SeparationTests(unittest.TestCase):
    def test_depth_boundary_vs_shadow(self):
        a=np.full((180,240,3),170,np.uint8);a[:,100:]=85
        z=np.full(a.shape[:2],2.,np.float32)
        r,_,_=analyze(a,depth=z,intrinsics=[200,200,120,90])
        self.assertTrue(r["lines"])
        self.assertTrue(any(q["edge_class"]=="appearance_on_locally_consistent_depth" for q in r["lines"]))
        self.assertFalse(any(q["mesh_boundary_candidate"] for q in r["lines"]))
        z[:,100:]=3.
        r,_,_=analyze(a,depth=z,intrinsics=[200,200,120,90])
        self.assertTrue(any(q["mesh_boundary_candidate"] for q in r["lines"]))
    def test_illumination_stress(self):
        a=scene()
        for factor in (.28,.4,.55,.7):
            b=a.copy();b[:,160:]=np.uint8(b[:,160:]*factor)
            m,_,_=photometric(b,a)
            self.assertGreater(m["lighting_change_candidate"][:,180:].mean(),.65)
            self.assertLess(m["lighting_change_candidate"][:,:140].mean(),.01)
    def test_export_contract(self):
        import tempfile,json
        from pathlib import Path
        from vision_common.structure import export
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"export";export(scene(),p)
            r=json.loads((p/"mesh_evidence.json").read_text())
            self.assertFalse(r["geometry_observations"]);self.assertTrue(r["appearance_observations"])
            self.assertFalse(r["automatic_mesh_verified"])
if __name__=="__main__":unittest.main()
