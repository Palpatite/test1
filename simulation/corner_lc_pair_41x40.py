"""Even/odd PEEC solution for two mirrored corner resonators on 41x40 SiC."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.csgraph import connected_components

from geometry.backside_via import _from_rectangles
from geometry.compact_idc_41x40 import tile
from geometry.mom_layout import Layout
from geometry.stacked_lc_41x40 import clearance
from simulation.bv_peec import contact_injection
from simulation.corner_lc_twoport_41x40 import build
from simulation.mom_device import MU0, current_strips, potential
from simulation.multi_bv_pngf import MultiBVNetwork, mutual_inductance
from simulation.panel_integrals import inverse_distance


def mirror(rect, span):
    other = rect.copy()
    other[:, :2] = span-rect[:, 1::-1]
    return other


def paired_layout(g, name, fine, drop=700):
    layout, rect, settings, info = build(g, name, fine)
    # Keep the original tap, launch and mesh. Only change the main path.
    branch, feeds = rect[:-5], rect[-5:-1]
    source = layout.rectangles_m*1e6
    panels = source[source[:, 3] > 50.00001]
    if info['placement'] == 'side':
        # Face the two taps outwards to keep them at the end columns.
        span = sum(info['slot_um'][:2])
        branch = mirror(branch, span)
        panels = mirror(panels, span)
        settings['centres_mm'][0][0] = span/1000-settings['centres_mm'][0][0]
        a, b, y = info['input_edge_um']
        info.update(input_edge_um=[span-b, span-a, y], link_um=branch[-1].tolist(),
                    placement='side_tap_outward')
    if not np.allclose(branch[-1, :2], [6000, 6050]):
        raise ValueError('The pair requires taps at opposite ends')
    left = np.vstack([panels, source[source[:, 1] <= 6000.00001]])
    line = [(6000, 6450, -50, 50), (6450, 6550, -drop-50, 50),
            (6550, 7000, -drop-50, -drop+50)] if drop else [(6000, 7000, -50, 50)]
    left = np.vstack([left, *[tile(*r, 50/fine) for r in line]])
    panels = np.vstack([left, mirror(left, 14000.)])/1000
    rect = np.vstack([branch, mirror(branch, 14000.), feeds, line, mirror(np.array(line), 14000)])
    gap = clearance(rect)
    if gap < 3-1e-7 or rect[:, 2].min() < -1025 or rect[:, 3].max() > 1025+1e-7:
        raise ValueError('Invalid folded line')
    full = _from_rectangles(panels, np.full(len(panels), -1), (41, 40), g)
    graph = sparse.coo_matrix((np.ones(len(full.ends)), full.ends.T), shape=(len(panels),)*2)
    count, group = connected_components(graph, directed=False)
    if count != 3 or len(set(group[np.concatenate(full.port_nodes)])) != 1:
        raise ValueError('Invalid signal path or BV short')
    x, y = settings['centres_mm'][0]
    settings.update(centres_mm=[[x, y], [14-x, y]], via_count=2)
    info.update(reserved_pixels=2*info['reserved_pixels'], copies=2, main_drop_um=drop,
                minimum_gap_um=gap)
    return full, rect, settings, info


class MirrorPair:
    """Keep one side plus the centre-crossing currents, including mutual E and L."""
    def __init__(self, full, g, settings):
        n = len(full.owners)//2
        rect = full.rectangles_m[:n]
        np.testing.assert_allclose(mirror(rect, .014), full.rectangles_m[n:], atol=1e-14)
        np.testing.assert_array_equal(np.sort(full.port_nodes[0])+n, np.sort(full.port_nodes[1]))
        internal = np.flatnonzero(np.all(full.ends < n, axis=1))
        cuts = np.flatnonzero((full.ends[:, 0] < n) & (full.ends[:, 1] >= n))
        if not len(cuts) or 2*len(internal)+len(cuts) != len(full.ends):
            raise ValueError('Expected a mirrored geometry with left-to-right centre cuts')
        np.testing.assert_array_equal(full.ends[cuts, 0]+n, full.ends[cuts, 1])
        ids = np.r_[internal, cuts]
        nodes, rev = np.unique(full.ends[ids].ravel(), return_inverse=True)
        np.testing.assert_array_equal(nodes[:n], np.arange(n))
        pad = full.port_nodes[0]
        half = Layout(full.rectangles_m[nodes], full.owners[nodes], rev.reshape(-1, 2),
                      full.widths_m[ids], full.axes[ids], (pad, pad), full.shape)
        self.net = MultiBVNetwork(half, g, dict(settings, centres_mm=settings['centres_mm'][:1], via_count=1))
        self.spec, self.centres = self.net.spec, settings['centres_mm']
        self.ref = g['feed']['reference_impedance_ohm']
        self.k = 2+len(internal)
        self.order = np.r_[0, 2:self.k, -1, self.k:self.k+len(cuts)]
        w = contact_injection(half, self.spec, self.centres[0])[:n]
        widths = rect[pad, 3]-rect[pad, 2]
        drive = np.zeros(n)
        drive[pad] = widths/widths.sum()
        ends = full.ends[internal]
        d = sparse.csc_matrix((np.tile([1., -1.], len(ends)),
                              (ends.ravel(), np.repeat(np.arange(len(ends)), 2))), shape=(n, len(ends)))
        d = sparse.hstack([drive[:, None], d, w[:, None]], format='csc')
        sub, h = g['substrate'], self.net.height
        p = potential(rect, h, sub['relative_permittivity'], sub['loss_tangent_reference'],
                      sources=full.rectangles_m[n:])
        self.e = (d.T @ (d.T @ p).T).T
        del p
        axes = full.axes[internal]
        strips, lengths = current_strips(rect, ends, axes, full.widths_m[internal])
        other = mirror(strips, .014)
        # Reflection reverses the x current direction only.
        self.l = np.zeros((self.k, self.k))
        self.l[-1, -1] = mutual_inductance(self.spec, h, *self.centres)
        target = self.l[1:-1, 1:-1]
        for i in range(0, len(axes), 128):
            sl = slice(i, i+128)
            target[sl] = (MU0/(4*np.pi)*lengths[sl, None]*lengths*(axes[sl, None] == axes)
                          * np.where(axes == 0, -1, 1)
                          * (inverse_distance(strips[sl], other)-inverse_distance(strips[sl], other, 2*h)))

    def solve(self, hz):
        k = self.k
        z = self.net.impedance(hz)[np.ix_(self.order, self.order)]
        jw = 2j*np.pi*hz
        cross = self.e/jw
        cross += jw*self.l
        # Even excitation has zero centre current. The odd normalised basis
        # gives sqrt(2) on couplings from the replicated side to each cut.
        def reflection(block):
            rhs = np.zeros(len(block), complex)
            rhs[0] = 2*self.ref
            return 1-solve(block, rhs, assume_a='sym', overwrite_a=True)[0]

        even = reflection(z[:k, :k]+cross)
        z[:k, :k] -= cross
        del cross
        z[:k, k:] *= np.sqrt(2)
        z[k:, :k] *= np.sqrt(2)
        odd = reflection(z)
        return np.array([[even+odd, even-odd], [even-odd, even+odd]])/2
