import unittest
import numpy as np
from votra.calibration_assist import CalibrationAssist

class CalibrationAssistTest(unittest.TestCase):
    def test_duplicate_and_diversity(self):
        frame=np.zeros((200,200,3),np.uint8)
        for seed in range(100):
            rng=np.random.default_rng(seed)
            x,y=rng.integers(10,35,2)
            def board(dx):
                return lambda gray,shape:(True,np.array([[x+dx+i*5,y+j*5] for j in range(3) for i in range(3)],np.float32))
            s=CalibrationAssist(3,3,min_sharpness=0)
            self.assertTrue(s.inspect(frame,frame,detector=board(0))["accepted_candidate"])
            self.assertIn("near_duplicate_view",s.inspect(frame,frame,detector=board(0))["reasons"])
            r=s.inspect(frame,frame,detector=board(50))
            self.assertTrue(r["accepted_candidate"])
            self.assertEqual(r["candidate_count"],2)
            self.assertFalse(r["calibration_verified"])
    def test_missing_and_blur(self):
        frame=np.zeros((100,100,3),np.uint8)
        s=CalibrationAssist(3,3)
        r=s.inspect(frame,frame,detector=lambda *a:(False,None))
        self.assertFalse(r["accepted_candidate"])
        self.assertIn("left_low_sharpness",r["reasons"])
        self.assertIn("right_board_not_found",r["reasons"])
        self.assertEqual(r["candidate_count"],0)
    def test_real_checkerboard(self):
        board=np.full((280,320,3),127,np.uint8)
        for y in range(4):
            for x in range(4):
                board[60+y*40:100+y*40,80+x*40:120+x*40]=255 if (x+y)%2 else 0
        s=CalibrationAssist(3,3,min_sharpness=0)
        r=s.inspect(board,board)
        self.assertTrue(r["accepted_candidate"],r["reasons"])
    def test_invalid_resolution(self):
        s=CalibrationAssist(3,3)
        with self.assertRaises(ValueError): s.inspect(np.zeros((40,40,3),np.uint8),np.zeros((50,40,3),np.uint8))
