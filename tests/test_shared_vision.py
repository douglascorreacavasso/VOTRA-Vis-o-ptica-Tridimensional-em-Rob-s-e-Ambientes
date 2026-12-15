import unittest
import tempfile
import json
from pathlib import Path
import cv2
import numpy as np
from vision_common import experience,coverage,hires
from vision_common.annotate import annotate
from vision_common.material import MATERIALS,features

def pose(angle):
    a=np.radians(angle);p=np.eye(4);d=np.array([np.cos(a),0,np.sin(a)])
    z=-d;y=np.array([0,1.,0]);x=np.cross(y,z)
    p[:3,:3]=np.column_stack((x,y,z));p[:3,3]=2*d
    return p

class SharedVisionTests(unittest.TestCase):
    def test_coverage_and_gaps(self):
        r=coverage.assess([pose(i+5) for i in range(0,360,10)],[0,0,0])
        self.assertEqual(r["occupied_sectors"],36);self.assertAlmostEqual(r["largest_azimuth_gap_deg"],10)
        self.assertEqual(r["surface_completeness"],"not_established")
        r=coverage.assess([pose(i+5) for i in range(0,180,10)],[0,0,0])
        self.assertEqual(r["occupied_sectors"],18)
        bad=pose(0);bad[:3,:3]=np.eye(3)
        self.assertEqual(coverage.assess([bad],[0,0,0])["excluded_views"],1)
    def test_tile_exact_and_cuda_gate(self):
        a=np.random.default_rng(7).integers(0,256,(139,257,3),dtype=np.uint8);b=np.roll(a,1,axis=1)
        d=np.max(np.abs(a.astype(int)-b.astype(int)),axis=2)
        for tile in (64,128,512):
            r=hires.compare(a,b,tile=tile)
            self.assertEqual(r["changed_pixels"],int((d>=24).sum()))
            np.testing.assert_array_equal(r["max_channel_difference_histogram"],np.bincount(d.ravel(),minlength=256))
    def test_exchange_train_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bundles=[]
            for group,project in enumerate(experience.PROJECTS):
                rows=[]
                for i,material in enumerate(MATERIALS):
                    for j in range(3):
                        a=np.full((32,48,3),[220,220,220],np.uint8)
                        if i==1:a[:]=[20,80,170]
                        if i==2:a[:]=[120,120,120];cv2.line(a,(0,8),(47,8),(250,250,250),4)
                        if i==3:a[:]=[170,30,20]
                        a=np.clip(a.astype(int)+np.random.default_rng(group*100+i*10+j).integers(-4,5,a.shape),0,255).astype(np.uint8)
                        p=root/f"{group}-{i}-{j}.png";cv2.imwrite(str(p),a)
                        rows.append(dict(image=p.name,group=f"session-{group}",material=material,verified=True))
                path=root/f"{group}.json";path.write_text(json.dumps(rows))
                bundles.append(experience.export(path,project))
            b=experience.merge(bundles+[bundles[0]])
            self.assertEqual(len(b["records"]),36)
            m=experience.train(b,["session-2"])
            self.assertGreaterEqual(m["report"]["accuracy"],.9)
            self.assertEqual(m["experience_projects"],sorted(experience.PROJECTS))
            self.assertFalse(m["report"]["deployment_approved"])
            bad=json.loads(json.dumps(bundles[0]));bad["records"][0]["material"]=MATERIALS[(MATERIALS.index(bad["records"][0]["material"])+1)%4]
            with self.assertRaises(ValueError):experience.merge([bundles[0],bad])
    def test_material_annotation(self):
        m=dict(feature_version=1,materials=list(MATERIALS),w=np.zeros((537,32)).tolist(),b=[0]*32,v=np.zeros((32,4)).tolist(),c=[5,0,0,0])
        a=np.zeros((64,64,3),np.uint8);rows=[dict(id=1,bbox_px=[0,0,32,32]),dict(id=2,bbox_px=[32,32,32,32])]
        labels=np.zeros((64,64),int);labels[:32,:32]=1
        annotate(a,rows,m,labels=labels)
        self.assertEqual(rows[0]["material_appearance"]["material_candidate"],"paper")
        self.assertEqual(rows[1]["material_appearance"]["material_candidate"],"unknown")
        self.assertFalse(rows[0]["material_appearance"]["composition_verified"])

if __name__=="__main__":unittest.main()
