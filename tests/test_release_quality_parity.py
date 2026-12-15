"""Independent valid Gaussian reference and optional previous OpenCV parity."""
import importlib.util, unittest
import numpy as np
from studio.quality_hub import _valid_gaussian11

class GaussianParity(unittest.TestCase):
    def test_direct_2d_reference(self):
        axis=np.arange(-5,6,dtype=np.float64);k=np.exp(-(axis*axis)/(2*1.5**2));k/=k.sum();kernel=np.outer(k,k)
        for shape in ((11,11,3),(18,23,3),(35,61,3)):
            x=np.random.default_rng(42).random(shape);r=_valid_gaussian11(x)
            expected=np.empty(r.shape)
            for i in range(r.shape[0]):
                for j in range(r.shape[1]):expected[i,j]=np.einsum('ij,ijc->c',kernel,x[i:i+11,j:j+11])
            np.testing.assert_allclose(r,expected,rtol=0,atol=2e-15)
    @unittest.skipUnless(importlib.util.find_spec('cv2'),'previous optional OpenCV backend unavailable')
    def test_previous_opencv_valid_interior(self):
        import cv2
        for shape in ((11,11,3),(18,23,3),(128,96,3),(576,1024,3)):
            x=np.random.default_rng(20261215).random(shape);r=_valid_gaussian11(x)
            expected=cv2.GaussianBlur(x,(11,11),1.5)[5:-5,5:-5,:]
            np.testing.assert_allclose(r,expected,rtol=0,atol=2e-15)
