import unittest
import numpy as np
from .nutrition5k_depth_controls import descriptor


class DepthControlsChecks(unittest.TestCase):
    def test_holes_do_not_reduce_valid_pixel_mean(self):
        raw=np.full((480,640),2000,np.uint16);raw[:,::2]=0
        original=descriptor(raw);weighted=descriptor(raw,True)
        np.testing.assert_allclose(original[:64],.25,atol=1e-6)
        np.testing.assert_allclose(weighted[:64],.5,atol=1e-6)
        np.testing.assert_array_equal(original[64:],weighted[64:])

    def test_padding_is_invalid_and_preserves_content_aspect(self):
        raw=np.full((480,640),2000,np.uint16);shared=descriptor(raw,True,True).reshape(2,8,8)
        np.testing.assert_array_equal(shared[:,[0,7]],0)
        np.testing.assert_allclose(shared[0,1:7],.5,atol=1e-6)
        np.testing.assert_allclose(shared[1,1:7],1,atol=1e-6)

    def test_empty_and_saturation_stay_finite(self):
        raw=np.full((480,640),65535,np.uint16)
        for weighted in (False,True):
            for shared in (False,True):np.testing.assert_array_equal(descriptor(raw,weighted,shared),0)


if __name__=='__main__':unittest.main()
