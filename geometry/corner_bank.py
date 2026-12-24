"""Mutually exclusive lower winding and feed meshes, plus pixel and finger controls."""
from dataclasses import dataclass, replace
import hashlib
import json

import numpy as np

from geometry.backside_via import _from_rectangles
from geometry.compact_idc_41x40 import tile
from geometry.four_corner_lc import LOWER, build, inside, verify, CACHE, load_layout
from geometry.stacked_lc_41x40 import artwork as original_artwork


# Turns, width, pitch gap in um. The BV centre and M1 contact never move.
COILS = (((3,16,3),(2,20,3),(3,11,3),(4,10,3)),
         ((2,22,3),(2,14,3),(3,12,3),(3,9,3)))
TAPS = (((7,0),(7,1)), ((6,39),(6,38),(6,37)))
REMOVE = ((3,1,5,2,4),(3,1,4,2,5))
# winding, tap, signal finger tip tiles removed, missing signal fingers
START = (0,0,0,4, 0,0,0,2, 0,0)
BASE_LIMITS = (4,2,3,6, 4,3,3,6, 3,3)
# The original Schur bank already exposes the first two signal teeth. Extra
# settings use multipliers on the fixed currents, leaving that bank intact.
RIGHT_ORDER = (94,86,102,90,98,84,104,88,100,92,96,106,82,85,97,105)
RIGHT_REMOVE = (0,1,2,4,6,8,10,12,14,16)
LIMITS = BASE_LIMITS[:-1]+(len(RIGHT_REMOVE),)


def winding(g, s, side, option):
    turns, w, gap = COILS[side][option]
    shape = replace(LOWER[side][0],turns=turns,trace=w,gap=gap,overlap=80)
    x,y = s['centres_mm'][4+side]
    local = dict(s,centres_mm=[[14-x if side else x,-y]],via_count=1)
    parts = original_artwork(g,local,shape)
    # Keep the original IDC and extend the final winding end to its bus.
    a,b,c,d = parts['coil'][-1]
    target = (803,817)[side]
    if c < target-1e-6 or b > 6195+1e-6:
        raise ValueError('Winding exceeds the slot')
    parts['coil'][-1] = (a,6195,c,d)
    link = (6183,6195,target-3,c)
    # Reuse the same fine=2 rectangular tiling as the trial coil.
    rects = parts['coil'][1:]+[link]
    panels = []
    for a,b,c,d in rects:
        dx,dy = 25,25
        if (a,b,c,d)!=link:
            if b-a>=d-c:
                dy = min((d-c)/2,25)
            else:
                dx = min((b-a)/2,25)
        panels.extend(tile(a,b,c,d,dx,across=dy))
    return orient(rects,panels,side)


def orient(rects,panels,side):
    out = []
    for r in (rects,panels):
        a = np.array(r,float)
        if side:
            a[:,:2] = 14000-a[:,1::-1]
        a[:,2:] = -a[:,3:1:-1]
        out.append(a)
    return tuple(out)


def lead(side, option):
    x,y,h = ((6005,675,50),(6025,725,20))[side]
    if option==0:
        rects = [(x,x+12,y,y+h)]
    else:
        u = x+50*option
        rects = [(x,u+12,y+h-6,y+h),(u,u+12,y,y+h-6)]
    return orient(rects,[p for r in rects for p in tile(*r,25)],side)


@dataclass
class Bank:
    g: dict
    settings: dict
    layout: object
    initial: np.ndarray
    reserved: np.ndarray
    labels: np.ndarray
    slots: list
    draws: list
    choices: list
    identity: str
    right_groups: tuple

    def active(self, mask, state):
        if len(state)!=len(LIMITS) or any(not 0<=k<n for k,n in zip(state,LIMITS)):
            raise ValueError('Invalid four-corner state')
        active = np.r_[mask.ravel(),True][self.layout.owners]
        for ids,values in self.choices:
            active[ids] = all(state[k] in options for k,options in values)
        for ids in self.right_groups[:max(0,RIGHT_REMOVE[state[9]]-2)]:
            active[ids] = False
        return active

    def check(self, mask, state):
        if mask.shape!=self.initial.shape or mask[self.reserved].any():
            raise ValueError('Body encroaches on reserved LC area')
        return verify(self.layout,self.settings['centres_mm'],self.slots,self.active(mask,state))

def artwork(g, settings, base_um, state):
    draws = [base_um[0].copy()]
    for side in range(2):
        w,t,trim,removed = state[4*side:4*side+4]
        base = base_um[side+1]
        first = 14 if side==0 else 10
        idc = base[first:-2].copy()
        for j in range((7,6)[side]):
            length = idc[j,1]-idc[j,0]
            idc[j,1-side] -= (1-2*side)*trim*length/np.ceil(length/25)
        idc = np.delete(idc,REMOVE[side][:removed],axis=0)
        draws.append(np.vstack((base[0],winding(g,settings,side,w)[0],
                               idc,lead(side,t)[0])))
    omit = set()
    omit.update((0,i) for i in (25,17)[:state[8]])
    omit.update((0,i) for i in RIGHT_ORDER[:RIGHT_REMOVE[state[9]]])
    return draws,omit


def make_bank():
    g,s,trial,mask,_,draws,_ = build()
    old,_ = load_layout(CACHE)
    reserved = np.array(s['reserved_mask'],bool)
    reserved[:7,:4] = reserved[:6,-4:] = True
    # Fixed pads, upper LCs and original body BV contacts use the archived mesh.
    upper = trial.rectangles_m*1e6
    body = ~np.r_[reserved.ravel(),True][old.owners]
    fixed = (old.owners==-1)
    # Restore all pixel-owned panels; preserve fixed subpixel shapes exactly.
    fixed_rect = {tuple(v) for v in np.round(old.rectangles_m[fixed]*1e6,7)}
    keep = np.array([tuple(v) in fixed_rect for v in np.round(upper,7)])
    panels = [old.rectangles_m[body]*1e6,upper[keep]]
    owners = old.owners[body]
    choices = []
    labels = [(-1,-1)]*sum(map(len,panels))
    for side,indices in enumerate(((25,17),(94,86))):
        for j,i in enumerate(indices):
            ids = len(owners)+np.flatnonzero(inside(panels[1],draws[0][i]))
            if len(ids)<10 or not np.isclose(np.diff(draws[0][i,2:])[0],3):
                raise ValueError('Upper finger is not represented')
            choices.append((ids,[(8+side,range(j+1))]))

    def add(rect,conditions=(),exclusive=(-1,-1)):
        if len(rect)==0:
            raise ValueError('Missing metal')
        if conditions:
            choices.append((np.arange(len(rect))+len(labels),conditions))
        labels.extend([exclusive]*len(rect))
        panels.append(rect)

    for side in range(2):
        k = 4*side
        draw = draws[side+1]
        first = (14,10)[side]
        add(upper[inside(upper,draw[0])])
        for j,r in enumerate(draw[first:-2]):
            p = upper[inside(upper,r)]
            if j >= (7,6)[side]:
                add(p)
                continue
            steps = np.unique(np.round(p[:,0],6))
            if not side:
                steps = steps[::-1]
            order = REMOVE[side]
            levels = range(order.index(j)+1) if j in order else range(6)
            for n in range(3):
                use = np.isin(np.round(p[:,0],6),steps[n:n+1] if n<2 else steps[2:])
                add(p[use],[(k+2,range(n+1)),(k+3,levels)])
        for group,make in ((k,lambda j:winding(g,s,side,j)),(k+1,lambda j:lead(side,j))):
            for j in range(LIMITS[group]):
                add(make(j)[1],[(group,[j])],(group,j))
    r = np.round(np.vstack(panels),8)
    owners = np.r_[owners,np.full(len(r)-len(owners),-1,int)]
    layout = _from_rectangles(r/1000,owners,mask.shape,g)
    labels = np.asarray(labels)
    a,b = labels[layout.ends].transpose(1,0,2)
    valid = (a[:,0]!=b[:,0]) | (a[:,1]==b[:,1])
    layout = replace(layout,ends=layout.ends[valid],axes=layout.axes[valid],
                     widths_m=layout.widths_m[valid])
    slots = [inside(r,box) for box in ((6000,6350,375,1025),(7650,8000,375,1025),
                                      (6000,6200,-1025,-675),(7800,8000,-1025,-725))]
    digest = hashlib.sha256(json.dumps([g,s,COILS,BASE_LIMITS,REMOVE,'corner_v1'],sort_keys=True).encode())
    for arr in (r,owners,layout.ends,mask):
        digest.update(arr.tobytes())
    for ids,condition in choices:
        digest.update(ids.tobytes()+str(condition).encode())
    extra = tuple(np.flatnonzero(inside(r,draws[0][j])) for j in RIGHT_ORDER[2:])
    bank = Bank(g,s,layout,mask,reserved,labels,slots,draws,choices,digest.hexdigest(),extra)
    bank.check(mask,START)
    return bank

KIND = 'four_corner_41x40_v1'
FEATURE = 'four_corner_lc'


def describe(state):
    items = []
    for side,name in enumerate(('左下','右下')):
        w,t,trim,n = state[4*side:4*side+4]
        turns,width,gap = COILS[side][w]
        length = (163,143)[side]*(1-trim/(7,6)[side])
        items.append(f'{name} {turns}匝/{width}μm · 接点{t+1} · 信号齿 {length:.1f}μm/去{n}')
    return '  |  '.join(items)+f'  |  上方去齿 {state[8]}/{RIGHT_REMOVE[state[9]]}'


def variant(settings,state):
    if (len(state)!=len(LIMITS) or any(type(k) is not int or not 0<=k<n
                                      for k,n in zip(state,LIMITS))):
        raise ValueError('Invalid four-corner parameters')
    base = [np.asarray(v) for v in settings['corner_base_um']]
    draws,omit = artwork(dict(optimization_region=settings['optimization_region']),settings,base,state)
    metal = [(r/1000).tolist() for k,d in enumerate(draws) for i,r in enumerate(d) if (k,i) not in omit]
    return dict(settings,lc_elements=list(state),lc_mm=metal,corner_description=describe(state))


def model_settings(bank,state):
    s = {k:bank.settings[k] for k in ('centres_mm','via_dimensions','via_count','conductivity_S_m',
                                     'ground_policy','ads_validated','extrusion','pdk_source_files')}
    s.update(kind=KIND,features=['backside_via','non_grid_M1_contact','positioned_bv_layout',FEATURE],
             identity=bank.identity,corner_base_um=[a.tolist() for a in bank.draws],
             optimization_region=bank.g['optimization_region'],reserved_mask=bank.reserved.astype(int).tolist(),
             taps=bank.settings['taps']+[list(c) for taps in TAPS for c in taps],
             mesh_factor=2)
    return variant(s,state)

