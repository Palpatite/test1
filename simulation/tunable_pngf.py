"""Extend the fixed LC Schur table with optional zero-current constraints."""
import hashlib
import json
import numpy as np

from geometry.tunable_lc import ELEMENTS, groups
from simulation.hybrid_pngf import CACHE, Table, filename, load_layout, make_frequency, partition, plan, response

EXTRA = CACHE/'tunable_v1'


def variable_map(layout, base):
    mapping = groups(layout, base)
    currents = np.unique(np.concatenate([v[1] for v in mapping.values()]))
    fixed, variable = partition(layout)
    rows = np.searchsorted(fixed, currents+2)
    np.testing.assert_array_equal(fixed[rows], currents+2)
    ids = {i:len(variable)+np.searchsorted(currents, edges) for i,(_,edges) in mapping.items()}
    return rows, ids


def identity(settings, rows):
    from geometry.tunable_lc import changes
    key = [settings['identity'], 'zero_current_v1', ELEMENTS, list(changes(settings['lc_mm'])), rows.tolist()]
    return hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()


def extend(ff, fd, ref, rows, xp):
    # Lagrange multipliers for variable edges. Use reciprocity (transpose,
    # not complex conjugate) to build the extra Schur rows and port drive.
    rhs = xp.zeros((len(ff), len(rows)), complex)
    rhs[xp.asarray(rows), xp.arange(len(rows))] = 1
    inv = xp.linalg.solve(ff, rhs)
    err = float(xp.max(xp.abs(ff @ inv - rhs)))
    if not np.isfinite(err) or err > 2e-6:
        raise ValueError(f'Bad constraint residual {err}')
    out = xp.empty((2+fd.shape[1]+len(rows), len(rows)), complex)
    out[:2] = np.sqrt(ref)*inv[:2]
    out[2:2+fd.shape[1]] = -fd.T @ inv
    out[2+fd.shape[1]:] = -inv[xp.asarray(rows)]
    return (xp.asnumpy(out) if xp is not np else out), err


class TunableTable(Table):
    def __init__(self, original, extra):
        super().__init__(original)
        self.extra = np.load(extra, mmap_mode='r')
        self.n = len(self.array)-2
        self.observe = np.column_stack((self.observe, self.extra[:2]))
        self.incident = np.vstack((self.incident, -2*self.extra[:2].T))

    def block(self, rows, cols):
        if len(cols) < len(rows):
            return self.block(cols, rows).T
        a, b = rows < self.n, cols < self.n
        if a.all() and b.all():
            return super().block(rows, cols)
        result = np.empty((len(rows), len(cols)), complex)
        result[np.ix_(a,b)] = super().block(rows[a], cols[b])
        result[~a,:] = self.extra[np.ix_(cols+2, rows[~a]-self.n)].T
        result[np.ix_(a,~b)] = self.extra[np.ix_(rows[a]+2, cols[~b]-self.n)]
        return result


def prepare(gpu=False):
    from simulation.hybrid_trial_41x40 import cuda_backend
    xp, handles = cuda_backend() if gpu else (np, [])
    meta = json.loads((CACHE/'manifest.json').read_text())
    settings = meta['model_settings']
    layout, _ = load_layout(CACHE)
    rows, groups_by_id = variable_map(layout, settings['lc_mm'])
    print('Optional currents', len(rows), 'elements', len(groups_by_id), flush=True)
    EXTRA.mkdir(exist_ok=True)
    marker = EXTRA/'terms.json'
    key = identity(settings, rows)
    info = json.loads(marker.read_text()) if marker.exists() else dict(identity=key, residuals={})
    if info['identity'] != key:
        raise ValueError('Incompatible variable LC geometry')
    for f in dict.fromkeys([4.,7.125,8.4,6.625,8.9,8.,3.8,4.2,6.,*plan()]):
        hz = round(f*1e9)
        path = EXTRA/filename(hz)
        if str(hz) in info['residuals'] and path.exists():
            continue
        data, err = make_frequency(CACHE, hz, xp, extension=lambda ff,fd,ref,*_:extend(ff,fd,ref,rows,xp))
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
        with path.with_suffix('.tmp').open('wb') as file:
            np.save(file,data)
        path.with_suffix('.tmp').replace(path)
        info['residuals'][str(hz)] = err
        marker.with_suffix('.tmp').write_text(json.dumps(info,indent=2))
        marker.with_suffix('.tmp').replace(marker)
        print(len(info['residuals']), f, err, flush=True)


def validate(gpu=False):
    from geometry.tunable_lc import variant
    from geometry.stacked_lc_41x40 import clearance
    from simulation.hybrid_check import direct_samples
    from simulation.hybrid_search_model import HybridStore
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    meta = json.loads((CACHE/'manifest.json').read_text())
    s = meta['model_settings']
    store = HybridStore(CACHE, meta['geometry'], s)
    layout = store.layout
    rows, by_id = variable_map(layout, s['lc_mm'])
    parts = groups(layout, s['lc_mm'])
    # Ensure even simultaneous removal of all optional regions preserves
    # the number of metal nets and the grounded contacts.
    active = np.r_[store.start.ravel(), True][layout.owners]
    def nets(on):
        edges = layout.ends[on[layout.ends].all(axis=1)]
        graph = coo_matrix((np.ones(len(edges)), edges.T),shape=(len(on),)*2)
        return connected_components(graph, directed=False)[0] - int((~on).sum())
    count = nets(active)
    for i in ELEMENTS:
        active[parts[i][0]] = False
        if nets(active) != count:
            raise ValueError('Disconnected resonator')
    gap = clearance(layout.rectangles_m[active]*1e6)
    if gap < 3-1e-6:
        raise ValueError('Insufficient winding clearance')
    test = (14,18,24,36,10,75,81,89,97)
    direct = direct_samples(store, variant(s,test), store.start, (4.,7.125,8.4), gpu)
    ids = np.r_[store.ids(store.start), np.unique(np.concatenate([by_id[i] for i in test]))]
    errors = {}
    for f, reference in direct.items():
        name = filename(f*1e9)
        t = TunableTable(CACHE/name, EXTRA/name)
        errors[str(f)] = float(np.max(abs(response(t,ids)-reference)))
    print('Constraint check',errors,flush=True)
    if not all(0 <= x < 2e-6 for x in errors.values()):
        raise ValueError('Variable resonator model does not match direct PEEC')
    report = dict(identity=identity(s,rows), direct_errors=errors, test_elements=test, gap_um=gap)
    (EXTRA/'direct_check.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    prepare(args.gpu)
    validate(args.gpu)
