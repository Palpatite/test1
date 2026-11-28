import unittest
import numpy as np
from tests.pngf_fixture import build_problem, direct_fields
from optimization.pngf_core import precompute, evaluate

class ScalarVerification(unittest.TestCase):
    def test_direct_solution_and_zero_constraint(self):
        A,B,src,obs=build_problem(); G,inc,Gout,out0=precompute(A,B,src,obs)
        for mask in (np.zeros(B.shape[1],int),np.ones(B.shape[1],int),np.arange(B.shape[1])%2):
            _,output=evaluate(G,inc,Gout,out0,mask)
            full=direct_fields(A,B,src,mask)
            np.testing.assert_allclose(output,obs@full,rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose((B.T@full)[mask==1],0,atol=1e-12)

if __name__ == '__main__': unittest.main()
