"""Small scalar problem used only for solver-independent PNGF and DBS tests."""

import numpy as np


def build_problem(nx=12, ny=10, wave_number=0.7, damping=0.08):
    if nx < 10 or ny < 8 or damping <= 0:
        raise ValueError('Grid too small or damping nonpositive')
    n = nx * ny
    # 5-point -Laplacian - k², with a small imaginary loss to regularize modes.
    A = np.zeros((n, n), complex)
    def idx(x, y): return y*nx+x
    for y in range(ny):
        for x in range(nx):
            q = idx(x,y); A[q,q] = 4-wave_number**2 + 1j*damping
            for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                xx,yy=x+dx,y+dy
                if 0 <= xx < nx and 0 <= yy < ny: A[q,idx(xx,yy)] = -1
    design = [idx(x,y) for y in range(3,7) for x in range(4,8)]
    B = np.eye(n, dtype=complex)[:,design]
    sources = np.zeros((n,2),complex); sources[idx(1,ny//2),0]=1; sources[idx(nx-2,ny//2),1]=1
    observe = sources.T.copy()
    return A,B,sources,observe


def direct_fields(A, B, sources, mask):
    # Independent direct solution on free nodes; zero-valued nodes are removed.
    fixed=np.flatnonzero(np.any(B[:, np.asarray(mask,dtype=bool)] != 0,axis=1))
    free=np.setdiff1d(np.arange(A.shape[0]),fixed)
    field=np.zeros_like(sources,dtype=complex)
    field[free,:]=np.linalg.solve(A[np.ix_(free,free)],sources[free,:])
    return field
