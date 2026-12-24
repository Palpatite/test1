"""Fixed twin 4 GHz LC structures, variable M1 body and four physical BV vias."""
import hashlib
import json

import numpy as np

from geometry.backside_via import Stadium, _from_rectangles
from geometry.pixel_design import ROOT
from simulation.hybrid_layout_41x40 import PAIR, hybrid, load_inputs
from simulation.multi_bv_pngf import MultiBVNetwork, candidate_layout

CACHE = ROOT/'output/hybrid_pngf_41x40_f19c47cd_v1'
REFERENCE = ROOT/'output/hybrid_4ghz_f19c47cd_20261212/four_bv'
KIND = 'hybrid_4ghz_41x40_v1'


def setup():
    g, old, _, start, _, _ = load_inputs()
    reserved = np.load(PAIR/'reserved_mask.npy').astype(bool)
    body = candidate_layout(g, Stadium(**old['via_dimensions']), old['centres_mm'])
    keep = ~np.r_[reserved.ravel(), False][body.owners]
    # Extract only the two subpixel corner modules, using the direct trial's exact mesh.
    cases, _ = hybrid(g, old, start)
    joined, metal, settings = cases['four_bv']
    count = np.count_nonzero(np.r_[start.ravel(), True][body.owners])
    detail = joined.rectangles_m[count:]*1000
    rect = np.vstack((np.round(body.rectangles_m[keep]*1e6, 8)/1000, detail))
    owners = np.r_[body.owners[keep], np.full(len(detail), -1, int)]
    layout = _from_rectangles(rect, owners, start.shape, g)
    settings = dict(settings, kind=KIND, features=[*settings['features'], 'fixed_lc_pair'],
                    reserved_mask=reserved.astype(int).tolist(), lc_mm=(metal[count:]/1000).tolist(),
                    taps=[[27, 0], [27, 39]], mesh_factor=2)
    digest = hashlib.sha256(json.dumps([settings, g], sort_keys=True).encode())
    for a in (rect, owners, layout.ends, layout.axes, *layout.port_nodes):
        digest.update(a.tobytes())
    settings['identity'] = digest.hexdigest()
    return g, settings, layout, start


def assemble(folder=CACHE):
    g, settings, layout, start = setup()
    folder.mkdir(parents=True, exist_ok=True)
    print('assembling', len(layout.ends), 'currents', len(layout.owners), 'panels', flush=True)
    if (folder/'manifest.json').exists():
        if json.loads((folder/'manifest.json').read_text())['identity'] != settings['identity']:
            raise ValueError('Incompatible hybrid cache')
        return
    network = MultiBVNetwork(layout, g, settings)
    print('writing terms', flush=True)
    for key, value in zip(('e','l','r','cross','via_e','via_l'),
                          (*network.base, network.cross, network.via_e, network.via_l)):
        np.save(folder/f'{key}.npy', value)
    np.savez(folder/'layout.npz', rectangles_m=layout.rectangles_m, owners=layout.owners,
             ends=layout.ends, widths_m=layout.widths_m, axes=layout.axes,
             p1=layout.port_nodes[0], p2=layout.port_nodes[1], mask=start)
    meta = dict(identity=settings['identity'], model_settings=settings, geometry=g,
                formulation=KIND, source='quasi-static PEEC fixed LC pair')
    (folder/'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('ready', flush=True)


def filename(hz):
    return f"schur_{round(hz)}.npy"


class Table:
    def __init__(self, path):
        self.array = np.load(path, mmap_mode='r')
        self.background = self.array[:2, :2]
        self.incident = self.array[2:, :2]
        self.observe = self.array[:2, 2:]

    def block(self, rows, cols):
        if len(cols) < len(rows):
            return self.array[np.ix_(cols+2, rows+2)].T
        return self.array[np.ix_(rows+2, cols+2)]


def load_layout(folder):
    from geometry.mom_layout import Layout
    with np.load(folder/'layout.npz') as a:
        mask = a['mask']
        layout = Layout(a['rectangles_m'], a['owners'], a['ends'], a['widths_m'], a['axes'],
                        (a['p1'], a['p2']), mask.shape)
    return layout, mask


def partition(layout):
    fixed = np.r_[True, True, layout.branches(np.zeros(layout.shape, bool)), np.ones(4, bool)]
    return np.flatnonzero(fixed), np.flatnonzero(~fixed)


def make_frequency(folder, hz, xp, *, extension=None):
    """Eliminate fixed currents once. Only the variable Schur block remains in RAM at search time."""
    meta = json.loads((folder/'manifest.json').read_text())
    g, settings = meta['geometry'], meta['model_settings']
    layout, start = load_layout(folder)
    fixed, variable = partition(layout)
    return reduce_frequency(folder,hz,xp,g,settings,fixed,variable,extension=extension)


def reduce_frequency(folder, hz, xp, g, settings, fixed, variable, *, extension=None, assume_a='sym'):
    """Schur reduction with both ports and all via currents in the fixed block."""
    from simulation.panel_integrals import conductor_impedance
    from simulation.bv_peec import via_impedance
    from scipy.linalg import solve

    ref = g['feed']['reference_impedance_ohm']
    e, l, r, cross, via_e, via_l = (np.load(folder/f'{k}.npy', mmap_mode='r')
                                    for k in ('e','l','r','cross','via_e','via_l'))
    n = len(e)
    jw = 2j*np.pi*hz
    metal = g['metal_layer']
    diag = conductor_impedance(r, hz, metal['conductivity'], metal['thickness']*1e-3)
    via_z = via_impedance(Stadium(**settings['via_dimensions']), g['substrate']['thickness']*1e-3,
                          settings['conductivity_S_m'], hz)
    def block(rows, cols):
        # Rows and columns are ordered ports, in-plane currents, then vias.
        u, v = rows[rows < n], cols[cols < n]
        a, b = len(u), len(v)
        z = np.empty((len(rows), len(cols)), complex)
        for i in range(0, a, 192):
            ids = u[i:i+192]
            part = z[i:i+len(ids), :b]
            part[:] = e[np.ix_(ids, v)] / jw
            j = np.searchsorted(ids, 2)
            k = np.searchsorted(v, 2)
            part[j:, k:] += jw*l[np.ix_(ids[j:]-2, v[k:]-2)]
        if len(rows) > a:
            z[a:, :b] = cross[v].T/jw
        if len(cols) > b:
            z[:a, b:] = cross[u]/jw
        if rows is cols:
            z[np.arange(a), np.arange(a)] += diag[u]
            if a < len(rows):
                z[a:, a:] = via_e/jw+jw*via_l+np.eye(len(via_e))*via_z
        return xp.asarray(z)

    ff = block(fixed, fixed)
    fd = block(fixed, variable)
    if extension is not None:
        return extension(ff, fd, ref, fixed, variable)
    rhs = xp.empty((len(fixed), 2+len(variable)), complex)
    rhs[:, :2] = 0
    rhs[0, 0] = rhs[1, 1] = 2*np.sqrt(ref)
    rhs[:, 2:] = fd
    answer = xp.linalg.solve(ff, rhs) if xp is not np else solve(
        ff, rhs, assume_a=assume_a, overwrite_a=True, overwrite_b=True)
    del rhs, ff
    reduced = block(variable, variable)
    reduced -= fd.T @ answer[:, 2:]
    incident = -fd.T @ answer[:, :2]
    observe = np.sqrt(ref)*answer[:2, 2:]
    background = xp.eye(2)-np.sqrt(ref)*answer[:2, :2]
    array = np.empty((2+len(variable),)*2, complex)
    for view, data in ((array[:2, :2], background), (array[2:, :2], incident),
                       (array[:2, 2:], observe), (array[2:, 2:], reduced)):
        view[:] = data if xp is np else xp.asnumpy(data)
    if not np.isfinite(array).all():
        raise ValueError('Nonfinite Schur table')
    path = folder/filename(hz)
    temp = path.with_suffix('.tmp' if xp is np else '.gpu.tmp')
    with temp.open('wb') as stream:
        np.save(stream, array)
    temp.replace(path)


def response(table, ids):
    from scipy.linalg import solve
    return table.background+table.observe[:, ids]@solve(
        table.block(ids, ids), table.incident[ids], assume_a='sym')


def prepare(folder=CACHE, gpu=False):
    from simulation.hybrid_trial_41x40 import cuda_backend
    assemble(folder)
    xp, handles = cuda_backend() if gpu else (np, [])
    meta = json.loads((folder/'manifest.json').read_text())
    layout, start = load_layout(folder)
    fixed, variable = partition(layout)
    ids = np.flatnonzero(layout.branches(start)[variable-2])
    with np.load(REFERENCE/'samples.npz') as archive:
        np.testing.assert_array_equal(start, archive['body_mask'])
        reference = dict(zip(archive['frequencies_ghz'], archive['scattering']))
    errors = {}
    for f in plan():
        hz = f*1e9
        path = folder/filename(hz)
        if not path.exists():
            make_frequency(folder, hz, xp)
            if gpu:
                xp.get_default_memory_pool().free_all_blocks()
        table = Table(path)
        diff = float(abs(response(table, ids)-reference[f]).max())
        print(f, 'max S error', diff, flush=True)
        if not np.isfinite(diff) or diff > 2e-6:
            raise ValueError('Hybrid PNGF does not match the direct PEEC solution')
        errors[str(f)] = diff
    record = dict(identity=meta['identity'], errors=errors, validated=True)
    (folder/'verification.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


def plan():
    from simulation.branch_trial_41x40 import TARGET
    return tuple(sorted(set((.5, *range(1,21), *TARGET.endpoints, *TARGET.probes[0],
                             3.8, 4.2, 7.44375, 8.08125))))

