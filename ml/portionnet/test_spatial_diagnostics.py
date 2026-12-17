import unittest
import numpy as np
from .nutrition5k_spatial_diagnostics import polygon_mask,depth_stats,shift_score,alignment


class SpatialChecks(unittest.TestCase):
    def test_roi_mask_writable_and_intersection(self):
        m=polygon_mask((20,30),[[(2,2),(10,2),(10,10),(2,10)]])
        self.assertTrue(m[5,5]);self.assertFalse(m[15,15]);m &= np.ones_like(m)

    def test_zero_saturation_and_far_depth_kept_separate(self):
        raw=np.array([[0,65535],[3000,15000]],np.uint16)
        s=depth_stats(raw,np.ones((2,2),bool))
        self.assertEqual(s['zero_fraction'],.25);self.assertEqual(s['saturated_fraction'],.25)
        self.assertEqual(s['valid_fraction'],.5);self.assertEqual(s['above_1m_fraction'],.25)
        self.assertAlmostEqual(s['above_1m_depth_sum_share'],1.5/1.8)

    def test_known_translation_sign_and_no_wraparound(self):
        d=np.zeros((30,30),bool);d[5:21,10]=True
        r=np.zeros((30,30),np.float32);r[8:24,12]=1
        self.assertEqual(shift_score(r,d,2,3),1)
        self.assertEqual(shift_score(r,d,0,0),0)

    def test_too_few_edges_unassessable(self):
        x=np.zeros((20,20),bool);x[0,0]=True
        self.assertIsNone(shift_score(x,x))

    def test_flat_image_does_not_produce_false_calibration(self):
        with self.assertRaises(ValueError):alignment(np.zeros((480,640,3),np.uint8),np.ones((480,640),np.uint16)*3000)


if __name__=='__main__':unittest.main()
