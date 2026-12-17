import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from vision_common.surface_reconstruction import mesh,appearance,run
from vision_common.media_mining import digest
class SurfaceTests(unittest.TestCase):
    def test_plane_and_hole(self):
        z=np.full((41,61),2.,np.float32);intr=(100,100,30,20)
        r=mesh(z,intr,stride=4)
        self.assertEqual(len(r["faces"]),2*10*15)
        self.assertTrue(np.allclose(r["normals"],[0,0,-1]))
        self.assertTrue(np.allclose(r["vertices"][:,2],2))
        z[9,9]=np.nan;z[:,31:]=3.
        r=mesh(z,intr,stride=4)
        for tri in r["pixels"][r["faces"]]:
            self.assertFalse(np.all(tri.min(axis=0)<=[9,9]) and np.all(tri.max(axis=0)>=[9,9]))
            self.assertFalse(tri[:,0].min()<31<=tri[:,0].max())
    def test_curve_and_microtexture(self):
        y,x=np.mgrid[:65,:65];z=2+.0001*((x-32)**2+(y-32)**2)
        r=mesh(z,(100,100,32,32),stride=2)
        self.assertGreater(np.std(r["normals"][:,0]),.01)
        rgb=np.repeat(np.uint8(140+45*np.sin(x*np.pi/2))[:,:,None],3,axis=2)
        a=appearance(rgb);b=appearance(np.full_like(rgb,140))
        self.assertGreater(a["detail_rms"].mean(),b["detail_rms"].mean()+.01)
        self.assertGreater(a["orientation_valid"].mean(),.7)
        self.assertFalse(appearance(np.zeros_like(rgb))["valid"].any())
    def test_package_and_shadow_invariance(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=np.full((41,61,3),150,np.uint8);b=a.copy();b[:,30:]=65
            image=p/"a.png";shadow=p/"b.png";Image.fromarray(a).save(image);Image.fromarray(b).save(shadow)
            depth=p/"depth.npy";np.save(depth,np.full((41,61),2.,np.float32))
            first=run(image,p/"rgb")
            self.assertFalse((p/"rgb"/"surface.obj").exists());self.assertFalse(first["physical_roughness_verified"])
            kw=dict(depth=depth,intrinsics=(100,100,30,20))
            r=run(image,p/"a",**kw);run(shadow,p/"b",**kw)
            for key in ("vertices","faces","normals","uv"):
                with np.load(p/"a"/"geometry.npz") as x,np.load(p/"b"/"geometry.npz") as y:self.assertTrue(np.array_equal(x[key],y[key]))
            self.assertEqual(r["asset_sha256"]["surface.obj"],digest(p/"a"/"surface.obj"))
            self.assertEqual(digest(p/"a"/"surface.obj"),digest(p/"b"/"surface.obj"))
            self.assertTrue((p/"a"/"surface.mtl").exists())
            with self.assertRaises(FileExistsError):run(image,p/"a",**kw)
if __name__=="__main__":unittest.main()
