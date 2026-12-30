"""Read-only projections of committed PNGF currents for ranking pixel edits."""
import numpy as np
from scipy.ndimage import distance_transform_edt, label

from optimization.filter_target import target_from


def _gaps(mask, topology=None):
    """Classify the shortest metal-bounded blank run through each pixel."""
    labels = np.zeros(mask.shape, np.uint8)
    sides = np.zeros_like(mask, dtype=int)
    if topology is not None:
        components, _ = label(mask)
        for sign, pins in ((1,topology.left),(-1,topology.right)):
            sides[mask & np.isin(components, components.ravel()[list(pins)])] += sign
    for metal, out, side in ((mask, labels, sides), (mask.T, labels.T, sides.T)):
        x = np.arange(metal.shape[1])
        left = np.maximum.accumulate(np.where(metal, x, -1), axis=1)
        right = np.minimum.accumulate(np.where(metal, x, len(x))[:, ::-1], axis=1)[:, ::-1]
        bounded = ~metal & (left >= 0) & (right < len(x))
        if topology is not None:
            a = np.take_along_axis(side, left.clip(0), axis=1)
            b = np.take_along_axis(side, right.clip(max=len(x)-1), axis=1)
            bounded &= a*b == -1
        gap = right - left - 1
        scale = np.select((gap <= 3, gap <= 8), (1, 2), default=3)
        take = bounded & ((out == 0) | (scale < out))
        out[take] = scale[take]
    return labels


def _weights(ghz, target):
    """Trapezoidal sample weights, giving each represented band equal weight."""
    f = np.asarray(ghz)
    weights = np.zeros(len(f))
    for lo,hi in target.pass_intervals:
        ids = np.flatnonzero((f >= lo-1.e-8) & (f <= hi+1.e-8))
        if len(ids) == 1:
            weights[ids] = 1.
        elif len(ids):
            ids = ids[np.argsort(f[ids])]
            half = np.diff(f[ids])/(2*np.ptp(f[ids]))
            weights[ids[:-1]] += half
            weights[ids[1:]] += half
    return weights / (weights.sum() or 1.)


def maps(oracle, ghz, target, visits, *, base=None, topology=None):
    """Map passband mean squared current and two-drive mean metal loss.

    Split a branch equally among its editable endpoints. A feed-to-pixel
    branch goes entirely to the pixel. Fixed-only branches, reference loads
    and dielectric losses have no editable owner. When projecting onto a
    different layout, retain only shared branches without solving that layout.
    """
    mask = np.asarray(oracle.mask if base is None else base, dtype=bool)
    counts = np.zeros(mask.shape) if visits is None else np.asarray(visits)
    if counts.shape != mask.shape:
        raise ValueError('Visit counts must match the pixel mask')
    depth = distance_transform_edt(~mask) if mask.any() else np.ones(mask.shape)
    exploration = (depth / depth.max(initial=1)) / (1. + counts)
    result = dict(coupling=_gaps(mask, topology), exploration=exploration,
                  p1=np.zeros(mask.shape), p2=np.zeros(mask.shape), loss=np.zeros(mask.shape))
    layout = getattr(getattr(oracle, 'store', None), 'layout', None)
    if layout is None:
        return result
    spec = target_from(target)
    active = layout.branches(mask)
    states = getattr(oracle, 'states', ())
    weights = _weights([state.table.frequency * 1e-9 for state in states], spec)
    for state, weight in zip(states, weights):
        if not weight:
            continue
        keep = active[state.ids - 2]
        ids = state.ids[keep]
        owners = layout.owners[layout.ends[ids - 2]]
        edge, end = np.nonzero(owners >= 0)
        pixels = owners[edge, end]
        share = 1. / (owners >= 0).sum(axis=1)[edge]
        intensity = np.abs(state.current[keep])**2
        loss = intensity.mean(axis=1) * state.table.resistance[ids].real
        for key, values in (('p1', intensity[:, 0]), ('p2', intensity[:, 1]), ('loss', loss)):
            np.add.at(result[key].ravel(), pixels, weight * share * values[edge])
    return result
