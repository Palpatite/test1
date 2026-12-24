"""Discrete subpixel M1 changes on the reference 41x40 resonator mesh."""
import numpy as np

# Alternate signal fingers can be withdrawn independently. Both ends of
# each variable vertical winding segment retain an 18 um wide connection.
FINGERS = tuple(range(14, 40, 2))
ARMS = (6, 8, 10, 12)
ELEMENTS = tuple(side*69+i for side in range(2) for i in FINGERS+ARMS)


def changes(rectangles):
    if len(rectangles) != 138:
        raise ValueError('Expected the original two 69-rectangle resonators')
    for i in ELEMENTS:
        a,b,c,d = rectangles[i]
        if i%69 in FINGERS:
            if not np.allclose([b-a,d-c],[.308,.003]):
                raise ValueError('Unexpected finger geometry')
            yield (a,b,c,d), None
        else:
            if not np.isclose(b-a,.036):
                raise ValueError('Unexpected winding geometry')
            mid = round((a+b)/2, 9)
            lo, hi = (a,mid,c,d), (mid,b,c,d)
            # Remove the inside half and leave the outside half on each side.
            yield (lo,hi) if ((i%69 in (6,10)) == (i<69)) else (hi,lo)


def artwork(base, selected):
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or not set(selected).issubset(ELEMENTS):
        raise ValueError('Unknown or repeated resonator element')
    replacements = {i:list(part) if part else None for i,(_,part) in
                    zip(ELEMENTS, changes(base)) if i in selected}
    return [replacements.get(i,r) for i,r in enumerate(base) if replacements.get(i,r) is not None]


def variant(settings, selected):
    """Save the drawn metal as well as the reversible parameter selection."""
    if settings.get('kind')=='four_corner_41x40_v1':
        from geometry.corner_bank import variant as corner_variant
        return corner_variant(settings,selected)
    base = settings.get('lc_base_mm', settings['lc_mm'])
    return dict(settings, lc_base_mm=base, lc_elements=sorted(selected),
                lc_mm=artwork(base, selected))


def groups(layout, base):
    """Map each removable rectangular region to its panels and incident currents."""
    r = np.round(layout.rectangles_m*1000, 10)
    result = {}
    for i, (rect, _) in zip(ELEMENTS, changes(base)):
        a,b,c,d = np.round(rect, 10)
        panels = (r[:,0]>=a)&(r[:,1]<=b)&(r[:,2]>=c)&(r[:,3]<=d)
        area = np.prod(r[panels,1::2]-r[panels,::2], axis=1).sum()
        if not np.isclose(area, (b-a)*(d-c), atol=1e-10) or not np.all(layout.owners[panels]==-1):
            raise ValueError(f'Element {i} is not exactly represented on the master mesh')
        result[i] = (np.flatnonzero(panels), np.flatnonzero(panels[layout.ends].any(axis=1)))
    return result
