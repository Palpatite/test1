"""Four corner LC experiment on the saved 8c764a38 mask. Coordinates in um."""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.backside_via import Stadium, _from_rectangles
from geometry.pixel_design import ROOT
from geometry.stacked_lc_41x40 import Shape, artwork, mesh, clearance
from geometry.tunable_lc import groups
from simulation.hybrid_pngf import CACHE, load_layout

SOURCE = next((ROOT/'optimization_results_41x40_LC/2026-12-12_21-28-11').glob('*/*/*8c764a38/*/best.npz'), None)
if SOURCE is None:
    SOURCE = next((ROOT/'optimization_results').glob('*/*/2026-12-12_21-28-11/*/*8c764a38/*/best.npz'), None)
LOWER = ((Shape(3,16,13,3,160,bus=12),7), (Shape(2,22,12,3,140,bus=12),6))


def lower(g, settings, side):
    shape, height = LOWER[side]
    local = dict(settings, centres_mm=[[6.5,.86]], via_count=1)
    parts = artwork(g, local, shape)
    offset = np.repeat([6195-parts['coil'][-1][1], 1019-max(r[3] for r in parts['coil'])], 2)
    parts = {key:(np.array(value)+offset).tolist() for key,value in parts.items()}
    parts['leads'][0][2] = 1025-50*height
    draw = np.vstack(list(parts.values()))
    if not (draw[:,0].min()>=6000 and draw[:,1].max()<=6197 and parts['leads'][0][3]-parts['leads'][0][2]>=3):
        raise ValueError('Invalid lower slot')
    centre = np.array([6500,860])+offset[::2]
    local['centres_mm'] = [(centre/1000).tolist()]
    tiles = mesh(g,local,shape,isolated=True,fine=2,parts=parts).rectangles_m*1e6
    for rect in (draw,tiles):
        rect[:,2:] = -rect[:,3:1:-1]
        if side:
            rect[:,:2] = 14000-rect[:,1::-1]
    centre[1] *= -1
    if side:
        centre[0] = 14000-centre[0]
    return draw,tiles,(centre/1000).tolist()


def inside(tiles, r):
    a,b,c,d = r
    return ((tiles[:,0]>=a-1e-6)&(tiles[:,1]<=b+1e-6)&
            (tiles[:,2]>=c-1e-6)&(tiles[:,3]<=d+1e-6))


def verify(layout, centres, slot_panels, active):
    r = layout.rectangles_m*1e6
    ends = layout.ends[active[layout.ends].all(axis=1)]
    graph = coo_matrix((np.ones(len(ends)),ends.T),shape=(len(r),)*2)
    _, labels = connected_components(graph,directed=False)
    port, = set(labels[np.concatenate(layout.port_nodes)])
    nets = []
    for xy in centres:
        via, = set(labels[active & inside(r,np.array(Stadium().contact_mm(xy))*1000)])
        nets.append(via)
    if nets[2:4] != [port,port] or len(set([port,*nets])) != 5:
        raise ValueError('Signal or ground contact mismatch')
    for panels, i in zip(slot_panels,(0,1,4,5)):
        if set(labels[panels & active]) != {port,nets[i]}:
            raise ValueError('Broken resonator or unintended DC connection')
    gap = clearance(r[active])
    if gap < 3-1e-6:
        raise ValueError(f'Metal gap {gap} um')
    return gap


def build():
    if SOURCE is None:
        raise FileNotFoundError('This trial needs the 8c764a38 twin-LC best.npz')
    with np.load(SOURCE) as a:
        original = a['mask'].astype(bool)
        s = json.loads(str(a['summary']))['geometry']['model_settings']
    meta = json.loads((CACHE/'manifest.json').read_text())
    g = meta['geometry']
    if s['identity'] != meta['identity'] or s['lc_base_mm']!=meta['model_settings']['lc_mm']:
        raise ValueError('Wrong starting geometry')
    old,_ = load_layout(CACHE)
    mask = original.copy()
    mask[:7,:4] = False
    mask[:6,-4:] = False
    mask[10,1] = True
    on = np.r_[mask.ravel(),True][old.owners]
    pieces = groups(old,s['lc_base_mm'])
    for i in s['lc_elements']:
        on[pieces[i][0]] = False
    r = old.rectangles_m[on]*1e6
    draws = [np.array(s['lc_mm'])*1000]
    centres = list(s['centres_mm'])
    for side in range(2):
        draw,tiles,xy = lower(g,s,side)
        draws.append(draw)
        centres.append(xy)
        r = np.vstack((r,tiles))
    layout = _from_rectangles(r/1000,np.full(len(r),-1),mask.shape,g)
    slots = [inside(r,b) for b in ((6000,6350,375,1025),(7650,8000,375,1025),
                                   (6000,6200,-1025,-675),(7800,8000,-1025,-725))]
    settings = dict(s, centres_mm=centres, via_count=6)
    verify(layout,centres,slots,np.ones(len(r),bool))
    return g, settings, layout, mask, original, draws, slots
