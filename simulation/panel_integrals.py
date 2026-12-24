"""Area-averaged Coulomb integrals for axis-aligned rectangular pulse bases.

Near pairs use the corner primitive of the four-dimensional surface integral,
including coincident panels. Far pairs use a second-moment expansion; the
switch distance is explicit so its error can be independently checked.
"""
import numpy as np


def _primitive(x, y, z):
    r = np.sqrt(x*x + y*y + z*z)
    sx, sy = np.hypot(y, z), np.hypot(x, z)
    ax = np.arcsinh(np.divide(x, sx, out=np.zeros_like(x), where=sx != 0))
    ay = np.arcsinh(np.divide(y, sy, out=np.zeros_like(y), where=sy != 0))
    angle = np.arctan2(x*y, z*r) if z else np.zeros_like(r)
    return (.5*x*(y*y-z*z)*ax + .5*y*(x*x-z*z)*ay
            - x*y*z*angle + (2*z*z-x*x-y*y)*r/6)


def inverse_distance(first, second, z=0., far_ratio=12.):
    """Return mean 1/R over each pair of rectangles, in inverse metres.

    Memory scales with the supplied row block, not the entire full-area table.
    z is the nonnegative separation between parallel planes.
    """
    first, second = np.asarray(first), np.asarray(second)
    if z < 0 or far_ratio < 2:
        raise ValueError('Expected nonnegative separation and far_ratio >= 2')
    wa, wb = first[:, 1::2]-first[:, ::2], second[:, 1::2]-second[:, ::2]
    if np.any(wa <= 0) or np.any(wb <= 0):
        raise ValueError('Rectangles must have positive area')
    ca = (first[:, 1::2]+first[:, ::2])/2
    cb = (second[:, 1::2]+second[:, ::2])/2
    delta = ca[:, None]-cb
    r2 = np.sum(delta*delta, axis=-1)+z*z
    scale = np.maximum(wa.max(axis=1)[:, None], wb.max(axis=1))
    near = r2 < (far_ratio*scale)**2
    safe = np.where(near, 1., r2)
    variance = (wa[:, None]**2+wb**2)/12
    result = (1/np.sqrt(safe)
              + np.sum(variance*(3*delta*delta-safe[..., None]), axis=-1)
              / (2*safe**2.5))
    i, j = np.nonzero(near)
    value = np.zeros(len(i))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    x = first[i, a]-second[j, b]
                    y = first[i, 2+c]-second[j, 2+d]
                    value += (-1)**(a+b+c+d)*_primitive(x, y, z)
    result[i, j] = value/(wa[i].prod(axis=1)*wb[j].prod(axis=1))
    return result


class ConductorResistance(np.ndarray):
    """DC branch resistance carrying material data for direct assembly."""
    def __new__(cls, values, conductivity, thickness):
        obj = np.asarray(values).view(cls)
        obj.conductivity, obj.thickness = conductivity, thickness
        return obj

    def __array_finalize__(self, source):
        if source is not None:
            self.conductivity = getattr(source, 'conductivity', None)
            self.thickness = getattr(source, 'thickness', None)


def conductor_impedance(dc, frequency, conductivity, thickness):
    """Finite-thickness one-sided slab impedance, including internal inductance.

    This boundary approximation is explicit; it does not model edge crowding
    or resolve unequal fields on the two metal faces as independent unknowns.
    The first two entries are the unchanged external reference terminations.
    """
    if frequency <= 0 or conductivity <= 0 or thickness <= 0:
        raise ValueError('Frequency and conductor parameters must be positive')
    u = thickness*np.sqrt(2j*np.pi*frequency*4e-7*np.pi*conductivity)
    factor = u/np.tanh(u)
    result = np.asarray(dc, dtype=complex).copy()
    result[2:] *= factor
    return result
