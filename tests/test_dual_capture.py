import unittest
import numpy as np
from votra.dual_capture import DualCapture


class Fake:
    def __init__(self,i):self.i=i;self.closed=False;self.calls=0
    def isOpened(self):return True
    def grab(self):return True
    def retrieve(self):
        self.calls+=1
        return True,np.full((32,48,3),self.i,np.uint8)
    def release(self):self.closed=True


class Tests(unittest.TestCase):
    def test_pair_ok_and_release(self):
        times=iter([1.,1.01]);caps=[]
        def factory(i):
            c=Fake(i);caps.append(c);return c
        d=DualCapture(0,1,factory=factory,clock=lambda:next(times))
        status,im,meta=d.read()
        self.assertEqual(status,"ok")
        self.assertEqual(im.shape,(32,96,3))
        self.assertEqual(im[0,0,0],0);self.assertEqual(im[0,-1,0],1)
        self.assertFalse(meta["hardware_sync"])
        d.release();self.assertTrue(all(c.closed for c in caps))
    def test_pair_reject_no_stale(self):
        times=iter([1.,1.1,2.,2.01])
        d=DualCapture(0,1,factory=Fake,clock=lambda:next(times))
        status,im,_=d.read()
        self.assertEqual(status,"rejected");self.assertIsNone(im)
        self.assertEqual(sum(c.calls for c in d.caps),0)
        status,im,meta=d.read()
        self.assertEqual(status,"ok");self.assertEqual(meta["rejected_pairs"],1)
        d.release()
    def test_duplicate_sources(self):
        with self.assertRaises(ValueError):DualCapture(0,0,factory=Fake)
    def test_open_failure_cleanup(self):
        caps=[]
        def factory(i):
            c=Fake(i);caps.append(c)
            if i==1:c.isOpened=lambda:False
            return c
        with self.assertRaises(OSError):DualCapture(0,1,factory=factory)
        self.assertTrue(all(c.closed for c in caps))
    def test_size_mismatch(self):
        times=iter([1.,1.01])
        d=DualCapture(0,1,factory=Fake,clock=lambda:next(times))
        try:
            d.caps[1].retrieve=lambda:(True,np.zeros((33,48,3),np.uint8))
            with self.assertRaises(ValueError):d.read()
        finally:d.release()
    def test_capture_failure_does_not_reuse(self):
        times=iter([1.,1.01])
        d=DualCapture(0,1,factory=Fake,clock=lambda:next(times))
        try:
            d.caps[1].retrieve=lambda:(False,None)
            self.assertEqual(d.read(),("end",None,None))
            self.assertEqual(d.accepted,0)
        finally:d.release()
