"""Six-BV four-resonator numerical experiment on the 8c764a38 body."""
import json
import hashlib
from pathlib import Path
import numpy as np
from geometry.four_corner_lc import build, ROOT, SOURCE
from simulation.multi_bv_pngf import MultiBVNetwork

OUT = ROOT/'output/four_corner_8c764a38_20261214'


def assemble(out):
    g,s,l,m,_,_,_ = build()
    out.mkdir(exist_ok=True,parents=True)
    key = hashlib.sha256(l.rectangles_m.tobytes()+l.ends.tobytes()+
                         json.dumps([s,g],sort_keys=True).encode()).hexdigest()
    if (out/'terms.json').exists():
        if json.loads((out/'terms.json').read_text())['key']!=key:
            raise ValueError('Geometry changed, use a new output directory')
        return
    print('Assembling',len(l.ends),'currents',flush=True)
    net = MultiBVNetwork(l,g,s,workers=5)
    for name,value in zip(('e','l','r','cross','via_e','via_l'),(*net.base,net.cross,net.via_e,net.via_l)):
        np.save(out/f'{name}.npy',value)
    (out/'terms.json').write_text(json.dumps(dict(key=key,source=str(SOURCE),branches=len(l.ends),
                                centres_mm=s['centres_mm'],geometry=g),indent=2))
    print('Terms ready',flush=True)

from scipy.linalg import solve
from simulation.bv_peec import via_impedance
from simulation.panel_integrals import conductor_impedance
from simulation.hybrid_pngf import plan
from geometry.four_corner_lc import inside, verify, Stadium

FREQ = sorted(set((*plan(),3.9,4.1,5.5,6.5,9.5,10.5,11.5,12.5,13.5,14.5,15.5,16.5,17.5,18.5,19.5)))


def controls(layout,draws):
    # Removable signal fingers spread over each bus. Index lists are
    # nested so that a sweep can reuse the previous constrained inverse.
    order = [12,4,20,8,16,2,22,6,18,10,14,24]
    options = [[(0,14+j-1) for j in order], [(0,68+14+j) for j in order],
               [(1,14+j) for j in (3,1,5,2,4)], [(2,10+j) for j in (3,1,4,2,5)]]
    currents = []
    panels = []
    r = layout.rectangles_m*1e6
    for side in options:
        for k,j in side:
            rect = draws[k][j]
            p = inside(r,rect)
            if not np.isclose(rect[3]-rect[2],3) or p.sum()<10:
                raise ValueError('Finger not represented by mesh')
            panels.append(p)
            currents.append(2+np.flatnonzero(p[layout.ends].any(axis=1)))
    ids = np.concatenate(currents)
    if len(set(ids))!=len(ids):
        raise ValueError('Overlapping controls')
    return options,panels,ids,np.cumsum([0]+list(map(len,currents)))


def matrix(out,g,s,hz,keep=None):
    e,l,r,c,ve,vl = (np.load(out/f'{k}.npy',mmap_mode='r') for k in ('e','l','r','cross','via_e','via_l'))
    n = len(e)
    jw = 2j*np.pi*hz
    z = np.empty((n+6,n+6),complex,order='F')
    for start in range(0,n,160):
        cols = slice(start,start+160)
        z[:n,start:min(n,start+160)] = e[:,cols]/jw
    for start in range(0,n-2,160):
        z[2:n,start+2:min(n,start+162)] += jw*l[:,start:start+160]
    z[n:,:n] = c.T/jw
    z[:n,n:] = c/jw
    via = via_impedance(Stadium(**s['via_dimensions']),g['substrate']['thickness']*1e-3,s['conductivity_S_m'],hz)
    z[n:,n:] = ve/jw+jw*vl+np.eye(6)*via
    metal = g['metal_layer']
    z[np.arange(n),np.arange(n)] += conductor_impedance(r,hz,metal['conductivity'],metal['thickness']*1e-3)
    return z if keep is None else np.asfortranarray(z[np.ix_(keep,keep)])


def projected(z, ids, xp=np):
    idx = np.r_[0,1,ids]
    rhs = xp.zeros((len(z),len(idx)),complex,order='F')
    rhs[xp.asarray(idx),xp.arange(len(idx))] = 1
    if xp is np:
        sol = solve(z,rhs,assume_a='sym',overwrite_a=True,overwrite_b=True,check_finite=False)
        a = sol[idx]
    else:
        sol = xp.linalg.solve(xp.asarray(z),rhs)
        a = xp.asnumpy(sol[xp.asarray(idx)])
    if not np.isfinite(a).all() or np.max(abs(a-a.T))>1e-6:
        raise ValueError('Invalid constraint response')
    return (a+a.T)/2


def generate(out,frequencies=FREQ,gpu=False):
    import time
    from simulation.hybrid_trial_41x40 import cuda_backend
    xp, handles = cuda_backend() if gpu else (np,[])
    assemble(out)
    g,s,l,m,_,draw,slots = build()
    opt,panels,ids,offsets = controls(l,draw)
    verify(l,s['centres_mm'],slots,~np.any(panels,axis=0))
    print('Constraint count',len(ids),flush=True)
    for f in frequencies:
        file = out/f'ports_{round(f*1e9)}.npz'
        if file.exists():
            with np.load(file) as a:
                np.testing.assert_array_equal(a['ids'],ids)
            continue
        start = time.monotonic()
        a = projected(matrix(out,g,s,f*1e9),ids,xp)
        if gpu:
            xp.get_default_memory_pool().free_all_blocks()
        if file.exists():
            continue
        temp = file.with_suffix('.gpu.tmp' if gpu else '.tmp')
        with temp.open('wb') as stream:
            np.savez(stream,response=a,ids=ids)
        temp.replace(file)
        print(f, 'GHz', round(time.monotonic()-start,2), 's',flush=True)


LEVELS = ((0,1,3,6,9,12),)*2+(tuple(range(6)),)*2


def sweep(a, offsets, ref=50., levels=LEVELS):
    """Sequentially constrain the removed currents. Reuse common prefixes."""
    answers = []
    def recurse(block, depth, first, counts):
        if depth == len(levels):
            answers.append((counts, np.eye(2)-2*ref*block[:2,:2]))
            return
        last = first+levels[depth][-1]
        previous = 0
        for level in levels[depth]:
            n = offsets[first+level]-offsets[first+previous]
            if n:
                keep = np.r_[0,1,2+n:len(block)]
                coupling = block[keep,2:2+n]
                block = (block[np.ix_(keep,keep)] - coupling @
                         solve(block[2:2+n,2:2+n],coupling.T,assume_a='sym',check_finite=False))
            previous = level
            tail = 2+offsets[last]-offsets[first+level]
            sub = np.r_[0,1,tail:len(block)]
            recurse(block[np.ix_(sub,sub)],depth+1,last,counts+(level,))
    recurse(a,0,0,())
    keys, values = map(np.asarray,zip(*answers))
    if not np.isfinite(values).all() or np.linalg.svd(values,compute_uv=False).max()>1.000001:
        raise ValueError('Invalid S matrix')
    return keys, values


def evaluate(out, freq):
    _,_,l,_,_,draw,_ = build()
    options,panels,ids,offsets = controls(l,draw)
    values = []
    for f in freq:
        sample = out/f'grid_{round(f*1e9)}.npz'
        if not sample.exists():
            with np.load(out/f'ports_{round(f*1e9)}.npz') as data:
                np.testing.assert_array_equal(data['ids'],ids)
                keys, scattering = sweep(data['response'],offsets)
            np.savez(sample,counts=keys,scattering=scattering)
        with np.load(sample) as data:
            if values:
                np.testing.assert_array_equal(data['counts'],counts)
            counts = data['counts']
            values.append(data['scattering'])
    return counts,np.stack(values,axis=1)


def metrics(freq, scattering):
    f = np.asarray(freq)
    db = 20*np.log10(np.maximum(abs(scattering[...,0]),1e-15))
    s11, s21 = db[:,:,0], db[:,:,1]
    band = (f>=7.125)&(f<=8.4)
    low, high = s21[:,f<=6.625], s21[:,f>=8.9]
    result = dict(pass_S11=s11[:,band].max(1), pass_S21=s21[:,band].min(1),
                  low_peak=low.max(1), high_peak=high.max(1))
    for point in (4,10,12.5,15,17.5):
        result[f'S21_{point}'] = s21[:,list(freq).index(point)]
    def cost(values):
        excess = np.maximum(values+20,0)
        return excess.max(1)+excess.mean(1)
    result['upper_cost'] = cost(low)+2*np.maximum(0,result['S21_4']+20)
    result['lower_cost'] = cost(high)
    for a,b in ((10,12.5),(15,17.5)):
        samples = s21[:,(f>=a)&(f<=b)]
        result[f'peak_{a}_{b}'] = samples.max(1)
        result[f'min_{a}_{b}'] = samples.min(1)
        result['lower_cost'] += cost(samples)/2
    # Penalize passband damage jointly. These weights are local to this trial.
    result['cost'] = (result['upper_cost']+result['lower_cost']+
                      2*np.maximum(0,result['pass_S11']+15)+
                      8*np.maximum(0,-1.5-result['pass_S21']))
    return result


def selection(layout, draws, counts):
    groups, panels, _, _ = controls(layout,draws)
    active = np.ones(len(layout.rectangles_m),bool)
    omitted = set()
    first = 0
    for group, count in zip(groups,counts,strict=True):
        omitted.update(group[:count])
        for p in panels[first:first+count]:
            active[p] = False
        first += len(group)
    return active, omitted


def direct_check(out, g, s, layout, active, freq, samples):
    keep = np.r_[True,True,active[layout.ends].all(axis=1),np.ones(6,bool)]
    checks = {}
    for f in (4,7.125,8.4,12.5,17.5):
        z = matrix(out,g,s,f*1e9,keep)
        rhs = np.zeros((len(z),2),complex)
        rhs[:2] = np.eye(2)*2*np.sqrt(50)
        sol = solve(z,rhs,assume_a='sym',check_finite=False)
        delta = np.max(abs(np.eye(2)-np.sqrt(50)*sol[:2]-samples[list(freq).index(f)]))
        residual = np.max(abs(z@sol-rhs))/(2*np.sqrt(50))
        if not (delta<2e-6 and residual<1e-6):
            raise ValueError((f,delta,residual))
        checks[str(f)] = dict(max_abs_delta=delta,residual=residual)
        print(f,checks[str(f)],flush=True)
        del z
    return checks


def reference(out, freq):
    """Only compare actual samples. Add the two missing observation points."""
    from simulation.hybrid_pngf import CACHE
    from simulation.hybrid_search_model import HybridModel
    from simulation.hybrid_check import direct_samples
    with np.load(SOURCE.parents[1]/'PEEC_check/samples.npz') as a:
        pairs = dict(zip(a['frequencies_ghz'],a['scattering']))
        mask = a['mask']
    path = out/'reference.npz'
    with np.load(SOURCE) as a:
        np.testing.assert_array_equal(a['mask'],mask)
        settings = json.loads(str(a['summary']))['geometry']['model_settings']
    if path.exists():
        with np.load(path) as a:
            pairs.update(zip(a['frequencies_ghz'],a['scattering']))
    missing = [f for f in (12.5,17.5) if f not in pairs]
    if missing:
        g = json.loads((CACHE/'manifest.json').read_text())['geometry']
        model = HybridModel(settings)
        with model.open_store(CACHE,g) as store:
            pairs.update(direct_samples(store,settings,mask,missing,False))
        np.savez(path,frequencies_ghz=list(pairs),scattering=list(pairs.values()))
    return {f:pairs[f] for f in freq if f in pairs}


def export_layout(out,g,s,mask,draws,omitted):
    import csv
    from simulation.mom_comparison import drawing_rectangles

    spec = Stadium(**s['via_dimensions'])
    centres = s['centres_mm']
    rects = drawing_rectangles(g,mask)
    rects.extend(('body_BV',*spec.contact_mm(xy)) for xy in centres[2:4])
    rects.extend(('LC',*(rect/1000)) for i,group in enumerate(draws)
                 for j,rect in enumerate(group) if (i,j) not in omitted)
    with (out/'M1_mm.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['part','x_min_mm','x_max_mm','y_min_mm','y_max_mm'])
        writer.writerows(rects)
    (out/'BV.json').write_text(json.dumps(dict(centres_mm=centres,**s['via_dimensions']),indent=2))
    draw_layout(out,rects,s,(3,2))


def draw_layout(out,rects,s,turns,windows=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon
    from matplotlib.collections import PatchCollection
    spec = Stadium(**s['via_dimensions'])
    centres = s['centres_mm']
    fig,ax = plt.subplots(figsize=(9,8.6))
    ax.set_aspect('equal')
    for x in np.linspace(6,8,41):
        ax.plot([x,x],[-1.025,1.025],lw=.35,c='#d9e1e7',zorder=0)
    for y in np.linspace(-1.025,1.025,42):
        ax.plot([6,8],[y,y],lw=.35,c='#d9e1e7',zorder=0)
    patches = [Rectangle((a,c),b-a,d-c) for _,a,b,c,d in rects]
    ax.add_collection(PatchCollection(patches,linewidth=0,facecolor=[
        ('#146586' if c>0 else '#cb5b22') if k.lower()=='lc' else '#d3a04b' for k,a,b,c,d in rects]))
    for xy in centres:
        ax.add_patch(Polygon(spec.outline_mm(xy),color='#162a3c',zorder=3))
    def label(key,default):
        if not windows:
            return default
        name,a,b = windows[key]
        return f'{name}目标  {a:g}–{b:g} GHz'
    for x,y,t in ((6.17,1.08,label('UL','低频 · 左上')),(7.83,1.08,label('UR','低频 · 右上')),
                  (6.1,-1.09,label('LL','高频 · 左下')+f'  {turns[0]} 匝'),
                  (7.9,-1.09,label('LR','高频 · 右下')+f'  {turns[1]} 匝'),
                  (5.91,.10,'P1'),(8.09,.10,'P2')):
        ax.text(x,y,t,ha='center',va='center',fontsize=12)
    ax.set(xlim=(5.68,8.32),ylim=(-1.16,1.16))
    ax.set_title('四角谐振版图    |    41 × 40 格    ·    50 μm / 格    ·    黑色为 6 个 BV',fontsize=15)
    ax.axis('off')
    fig.savefig(out/'layout.png',dpi=270,bbox_inches='tight')
    plt.close(fig)


def compare(out, freq, samples, old, labels=('原双支路','四支路'),windows=None):
    import matplotlib.pyplot as plt
    import csv
    common = np.array(list(old))
    base = 20*np.log10(abs(np.stack(list(old.values()))[:,:,0]))
    new = 20*np.log10(abs(samples[:,:,0]))
    with (out/'comparison.csv').open('w',newline='') as file:
        w = csv.writer(file)
        w.writerow(['GHz','old_S11_dB','old_S21_dB','new_S11_dB','new_S21_dB','delta_S21_dB'])
        for f,values in zip(common,base):
            current = new[freq.index(f)]
            w.writerow([f,*values,*current,current[1]-values[1]])
    fig,(ax,bx) = plt.subplots(2,1,figsize=(12,7.4),height_ratios=[1.65,1],layout='constrained')
    for axis in (ax,bx):
        axis.grid(color='#e0e7ec',linewidth=.7)
        axis.set_axisbelow(True)
        axis.axvspan(7.125,8.4,color='#dcf3e7')
        axis.set_ylabel('幅度 (dB)')
    if windows:
        for region,(name,a,b) in windows.items():
            ax.axvspan(a,b,color='#d7eaf7' if region[0]=='U' else '#fff0d8')
            ax.text((a+b)/2,.96,name,ha='center',va='top',transform=ax.get_xaxis_transform())
    else:
        for a,b in ((10,12.5),(15,17.5)):
            ax.axvspan(a,b,color='#fff0d8')
    for a,b in ((.5,6.625),(8.9,20)):
        ax.plot([a,b],[-20,-20],':',c='#9c3330')
    ax.plot(common,base[:,1],'o--',color='#8394a2',ms=4,label=labels[0]+' S21')
    ax.plot(freq,new[:,1],'o-',color='#106686',ms=5,label=labels[1]+' S21')
    ax.set(xlim=(.3,20.2),xticks=range(1,21),ylim=(min(-39,new[:,1].min()-4,base[:,1].min()-4),1))
    points = (4,5.5,11.5,16.5) if windows else (4,10,12.5,15,17.5)
    for f in points:
        y = new[freq.index(f),1]
        dx,dy = {10:(-38,-25),12.5:(-35,22),17.5:(30,29)}.get(f,(0,-22))
        if windows:
            dx,dy = {4:(-48,-29),5.5:(36,-22),11.5:(22,28),16.5:(45,24)}[f]
        ax.annotate(f'{f} GHz   {y:.2f} dB',(f,y),xytext=(dx,dy),textcoords='offset points',
                    arrowprops=dict(arrowstyle='-',color='#08465c',lw=.9),
                    ha='center',fontsize=10,color='#08465c',bbox=dict(fc='white',ec='none',alpha=.9))
    title = '四角目标窗口   |   蓝色为低频，橙色为高频，红虚线为 −20 dB' if windows else '两侧阻带对比   |   浅橙色为高频探索区，红虚线为 −20 dB'
    ax.set_title(title,loc='left')
    if windows:
        for target,color in ((-15,'#b95326'),(-1.5,'#106686')):
            bx.plot([7.125,8.4],[target,target],':',color=color)
    for i,color in enumerate(('#b95326','#106686')):
        for f,db,style,name in ((common,base,'o--',labels[0]),(np.array(freq),new,'o-',labels[1])):
            use = (f>=7.125)&(f<=8.4)
            bx.plot(f[use],db[use,i],style,c=color,alpha=1 if name==labels[1] else .55,
                    ms=5,label=f'{name} S{i+1}1')
    bx.set(xlim=(7.09,8.44),xticks=np.array(freq)[(np.array(freq)>=7.125)&(np.array(freq)<=8.4)],
           xlabel='频率 (GHz)   ·   准静态 PEEC 数值仿真，圆点为实际采样，连线仅辅助阅读')
    bx.set_title('通带放大   |   S11 目标 ≤ −15 dB，S21 目标 ≥ −1.5 dB',loc='left')
    for axis in (ax,bx):
        axis.legend(loc='upper right',ncol=1,bbox_to_anchor=(1.18,1),frameon=False)
    fig.savefig(out/'comparison.png',dpi=170)
    plt.close(fig)


def sensitivity(out, counts, values, best):
    """One-corner-at-a-time variation with all other settings held fixed."""
    import csv
    with (out/'sensitivity.csv').open('w',newline='') as file:
        w = csv.writer(file)
        w.writerow(['GHz','UL_S21_span_dB','UR_S21_span_dB','LL_S21_span_dB','LR_S21_span_dB'])
        spans = []
        for k in range(4):
            others = np.arange(4)!=k
            same = np.all(counts[:,others]==counts[best,others],axis=1)
            spans.append(np.ptp(20*np.log10(abs(values[same,:,1,0])),axis=0))
        w.writerows(np.column_stack([FREQ,*spans]))


def report(out):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    from desktop.sparameter_report import export_report
    from simulation.mom_comparison import write_sweep
    from simulation.branch_trial_41x40 import TARGET

    g,s,layout,m,original,draws,slots = build()
    counts,values = evaluate(out,FREQ)
    scores = metrics(FREQ,values)
    i = scores['cost'].argmin()
    best = values[i]
    active, omitted = selection(layout,draws,counts[i])
    gap = verify(layout,s['centres_mm'],slots,active)
    print('Selected',counts[i],{k:round(v[i],3) for k,v in scores.items()},flush=True)
    checks = direct_check(out,g,s,layout,active,FREQ,best)
    with (out/'candidates.csv').open('w',newline='') as file:
        w = csv.writer(file)
        w.writerow(['UL_remove','UR_remove','LL_remove','LR_remove',*scores.keys()])
        w.writerows(np.column_stack([counts,*scores.values()]))
    sensitivity(out,counts,values,i)
    old = reference(out,FREQ)
    summary = dict(source=str(SOURCE),trial_count=len(counts),removed_fingers=counts[i].tolist(),
                   omitted_rectangles=sorted(omitted),min_gap_um=gap,
                   pixels_added=int((m&~original).sum()),pixels_removed=int((original&~m).sum()),
                   checks=checks,metrics={k:v[i] for k,v in scores.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    np.savez(out/'samples.npz',body_mask=m,frequencies_ghz=FREQ,scattering=best,
             all_fingers=values[0],panels_m=layout.rectangles_m[active],centres_mm=s['centres_mm'])
    write_sweep(out,FREQ,best,50.,'response','pad_center')
    export_report(out,FREQ,best,TARGET,'Quasi-static PEEC, 6 BV, 47 samples','Four corner trial',50.)
    with matplotlib.rc_context({'font.family':'Microsoft YaHei','axes.unicode_minus':False}):
        export_layout(out,g,s,m,draws,omitted)
        compare(out,FREQ,best,old)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    generate(args.output,gpu=args.gpu)
    report(args.output)

