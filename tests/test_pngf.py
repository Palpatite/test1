import unittest
import numpy as np
from optimization.pngf_core import precompute, evaluate, system_matrix, update_inverse


class PNGFTest(unittest.TestCase):
    def test_matches_full_constrained_system_and_updates(self):
        rng = np.random.default_rng(42)
        n, k, nport = 14, 6, 2
        A = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n)) + 20*np.eye(n)
        B = np.eye(n, dtype=complex)[:, [0,2,4,6,8,10]]
        excitations = rng.normal(size=(n,nport)) + 1j*rng.normal(size=(n,nport))
        observations = rng.normal(size=(3,n)) + 1j*rng.normal(size=(3,n))
        G, incident, Gout, out0 = precompute(A,B,excitations,observations)
        mask=np.array([1,0,1,0,1,0]); inv=np.linalg.inv(system_matrix(G,mask))
        for new in (mask, np.array([0,0,1,0,1,0]), np.array([0,1,1,1,1,0]), np.zeros(k,dtype=int), np.ones(k,dtype=int)):
            inv=update_inverse(G,mask,new,inv); mask=new
            C=system_matrix(G,mask)
            np.testing.assert_allclose(inv @ C,np.eye(k),atol=1e-12)
            j, y=evaluate(G,incident,Gout,out0,mask)
            active=np.flatnonzero(mask); Bp=B[:,active]
            augmented=np.block([[A,Bp],[Bp.T,np.zeros((len(active),len(active)),complex)]])
            rhs=np.vstack([excitations,np.zeros((len(active),nport),complex)])
            full=np.linalg.solve(augmented,rhs)[:n]
            np.testing.assert_allclose(y,observations@full,rtol=1e-11,atol=1e-12)
            np.testing.assert_allclose(j,inv@(mask[:,None]*incident),rtol=1e-11,atol=1e-12)

    def test_rejects_invalid_mask(self):
        with self.assertRaises(ValueError): system_matrix(np.eye(2), [0,2])

if __name__ == '__main__': unittest.main()
