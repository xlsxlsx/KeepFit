import unittest

import numpy as np

from .geometry import separate_shape_scale, reconstruct_native


class ScalePreservation(unittest.TestCase):
    def setUp(self):
        self.points=np.random.default_rng(42).normal(size=(1024,3)).astype('float32')

    def test_doubling_preserves_shape_but_not_scale(self):
        shape,scale,_=separate_shape_scale(self.points)
        big_shape,big_scale,_=separate_shape_scale(self.points*2)
        np.testing.assert_array_equal(shape,big_shape)
        np.testing.assert_array_equal(scale*2,big_scale)
        self.assertAlmostEqual(float(np.prod(big_scale[1:])/np.prod(scale[1:])),8,places=5)

    def test_roundtrip_and_input_unchanged(self):
        before=self.points.copy()
        shape,scale,center=separate_shape_scale(self.points)
        np.testing.assert_allclose(reconstruct_native(shape,scale,center),before,atol=3e-7)
        np.testing.assert_array_equal(before,self.points)

    def test_translation_does_not_change_size(self):
        _,a,_=separate_shape_scale(self.points)
        _,b,_=separate_shape_scale(self.points+np.array([3,4,5],dtype='float32'))
        np.testing.assert_allclose(a,b,rtol=1e-6)

    def test_invalid_geometry_rejected(self):
        for bad in (np.zeros((64,3)),np.full((64,3),np.nan),np.zeros((64,2))):
            with self.assertRaises(ValueError): separate_shape_scale(bad)


if __name__=='__main__': unittest.main()
