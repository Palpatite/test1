import unittest
import numpy as np
from tests.pngf_fixture import build_problem, direct_fields
from optimization.pngf_core import precompute
from optimization.pngf_dbs import optimize

class DBSTest(unittest.TestCase):
    def test_search_and_full_direct_validation(self):
        A,B,b,O=build_problem(); G,inc,H,y0=precompute(A,B,b,O)
        target=lambda out: float(abs(out[1,0])**2)
        result=optimize(G,inc,H,y0,np.zeros(B.shape[1],int),[[i] for i in range(B.shape[1])],target,seed=7,max_evaluations=1000)
        self.assertTrue(result['converged'])
        best=[x['best'] for x in result['history']]
        self.assertTrue(all(a>=b for a,b in zip(best,best[1:])))
        self.assertAlmostEqual(result['objective'],target(O@direct_fields(A,B,b,result['mask'])),places=11)
        for i in range(B.shape[1]):
            candidate=result['mask'].copy();candidate[i]^=1
            self.assertGreaterEqual(target(O@direct_fields(A,B,b,candidate))+1e-12,result['objective'])

    def test_shared_group_rejected(self):
        A,B,b,O=build_problem(); G,inc,H,y0=precompute(A,B,b,O)
        with self.assertRaises(ValueError): optimize(G,inc,H,y0,np.zeros(B.shape[1],int),[[0,1],[1,2]],lambda y:0)

if __name__=='__main__': unittest.main()
