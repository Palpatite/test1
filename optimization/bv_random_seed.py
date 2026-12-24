"""Geometry-only dispersed BV seed library; never calls the EM solver or search."""
from geometry.seed_files import seed_grid, seed_image, compact_seed_files
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from geometry.backside_via import Stadium
from geometry.mom_layout import build_layout
from geometry.pixel_design import ROOT, export, load_geometry
from optimization.pixel_topology import PixelTopology


PROFILES = (
    ('51x50', 'pixel_geometry.json', 'optimization_results_BV'),
    ('41x40', 'pixel_geometry_41x40.json', 'optimization_results_41x40_BV'),
)
FEATURES = ('backside_via', 'non_grid_M1_contact', 'positioned_bv_layout')


def placements(g, mask, topology, count, rng, spec=Stadium(), spacing_fraction=.38):
    """Choose separated, in-region contacts anchored to the P1-P2 M1 component.

    Four: one per quadrant; two: opposite quadrants. Connections through the
    common backside ground are never counted as an M1 path between ports.
    """
    if count not in (1, 2, 4) or not 0 < spacing_fraction < .5:
        raise ValueError('Expected 1/2/4 BVs and spacing fraction in (0, .5)')
    labs, _ = label(mask)
    common = (set(labs.ravel()[list(topology.left)]) &
              set(labs.ravel()[list(topology.right)])) - {0}
    if not common:
        raise ValueError('An M1-only shared-edge P1-P2 path is required')
    rows, cols = np.nonzero(np.isin(labs, list(common)))
    r, p = g['optimization_region'], g['pixel_size']
    xmin, xmax, ymin, ymax = (r[k] for k in ('x_min','x_max','y_min','y_max'))
    width, height = xmax-xmin, ymax-ymin
    xy = np.column_stack((xmin+(cols+.5)*p, ymin+(rows+.5)*p))
    # Keep the complete contact plus one pixel of clearance inside the region.
    hx, hy = spec.contact_x_um/2000+p, spec.contact_y_um/2000+p
    keep = ((xy[:,0]>=xmin+hx) & (xy[:,0]<=xmax-hx) &
            (xy[:,1]>=ymin+hy) & (xy[:,1]<=ymax-hy))
    xy, rows, cols = xy[keep], rows[keep], cols[keep]
    quadrants = (xy[:,0] >= (xmin+xmax)/2).astype(int)+2*(xy[:,1] >= (ymin+ymax)/2)
    required = (tuple(range(4)) if count == 4 else
                ((0,3) if rng.integers(2) else (1,2)) if count == 2 else (None,))
    minimum = spacing_fraction*min(width,height)
    for _ in range(2048):
        selected = []
        for quadrant in required:
            candidates = np.flatnonzero(np.ones(len(xy),bool) if quadrant is None else quadrants==quadrant)
            if selected:
                candidates = candidates[np.all(np.linalg.norm(
                    xy[candidates,None,:]-xy[np.array(selected)][None,:,:],axis=2)>=minimum-1e-12,axis=1)]
            if not len(candidates):
                break
            selected.append(int(rng.choice(candidates)))
        if len(selected) == count:
            centres = xy[selected]
            # Contact rectangles must not overlap even if dimensions are changed.
            if any(abs(a[0]-b[0]) < 2*hx-2*p and abs(a[1]-b[1]) < 2*hy-2*p
                   for i,a in enumerate(centres) for b in centres[i+1:]):
                continue
            return [dict(id=f'BV{i+1}',centre_mm=point.tolist(),
                         anchor_row=int(rows[j]),anchor_column=int(cols[j]),
                         quadrant=int(quadrants[j]),contact_mm=list(spec.contact_mm(point)))
                    for i,(j,point) in enumerate(zip(selected,centres))], minimum
    raise ValueError('No dispersed BV placement on this random M1 component')


def make_seed(g, seed, count, density=.60, max_attempts=10000):
    if count not in (1,2,4) or not 0 < density < 1 or max_attempts < 1:
        raise ValueError('Invalid random draw settings')
    topology = PixelTopology.from_layout(build_layout(g),True)
    rng = np.random.default_rng(seed)
    for attempt in range(1,max_attempts+1):
        mask = rng.random(topology.shape)<density
        result = topology.inspect(mask)
        if not result.valid:
            continue
        try:
            vias, minimum = placements(g,mask,topology,count,rng)
        except ValueError:
            continue
        return mask, vias, dict(seed=seed,density=density,attempt=attempt,
            cleanup=False,predefined_route=False,minimum_BV_centre_spacing_mm=minimum,
            spacing_fraction_of_short_side=.38,topology=asdict(result))
    raise ValueError('No connected dispersed-BV seed; change the seed or draw limit')


def save_seed(g, out, seed, count, *, prepared=None):
    from simulation.mom_comparison import drawing_rectangles
    from simulation.plot_mom_comparison import plot_layout
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    mask,vias,generation = make_seed(g,seed,count) if prepared is None else prepared
    export(g,mask.astype(int).tolist(),out)
    spec = Stadium()
    data = json.loads(seed_grid(out).read_text(encoding='utf-8'))
    data.update(requires_model_features=list(FEATURES),generation=generation,
        model_settings=dict(kind='positioned_stadium_bv_seed',via_count=count,
            via_dimensions=asdict(spec),vias=vias,geometry_only=True,solver_ready=False,
            ads_validated=False,ground_policy=('all_vias_M1_attached_to_a_port_component' if
                generation.get('require_connected') is False else 'all_vias_M1_attached_to_P1_P2_component'),
            limitation='Requires a new position-specific cache and a multi-BV solver; no S parameters computed'))
    seed_grid(out).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'bv_contacts.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id','x_mm','y_mm','anchor_row','anchor_column','x_min_mm','x_max_mm','y_min_mm','y_max_mm'])
        for via in vias:
            writer.writerow([via['id'],*via['centre_mm'],via['anchor_row'],via['anchor_column'],*via['contact_mm']])
    with (out/'bv_outlines.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f);writer.writerow(['id','vertex','x_mm','y_mm'])
        for via in vias:
            for vertex,point in enumerate(spec.outline_mm(via['centre_mm'])):
                writer.writerow([via['id'],vertex,*point])
    rectangles = drawing_rectangles(g,mask.astype(int))
    rectangles.extend(('bv_contact',*v['contact_mm']) for v in vias)
    connection='disconnected' if generation.get('require_connected') is False else 'connected'
    plot_layout(g,mask,rectangles,f'Random {connection} M1 + {count} dispersed BV (geometry only)',seed,out,
        point_markers=[dict(x_mm=v['centre_mm'][0],y_mm=v['centre_mm'][1],label=v['id']) for v in vias],
        polygon_overlays=[spec.outline_mm(v['centre_mm']) for v in vias])
    (out/'说明.md').write_text(
        f'# 随机起始版图：{count}个BV\n\n'
        '橙色为M1，红色跑道为BV孔口；BV尺寸30×60 μm、M1接触区72×102 μm，长轴沿y。\n\n'+
        ('P1–P2无M1直通路径，每个BV仍经M1接入至少一侧端口；未清理浮置岛。\n\n' if connection=='disconnected' else
         'P1–P2通过M1共享边连通，每个BV中心均落在该金属网络上；未清理浮置岛。\n\n')+
        '4个BV分属四象限；2个BV分属对角象限。最小中心间距为设计区短边的38%，接触区不重叠且留在设计区内。\n\n'
        '此文件仅记录几何起点，不表示已开始优化。随机位置不能复用原固定位置单BV缓存；缓存状态见cache_ready.json，统一桌面入口按文件自动匹配模型，缺表时需先建表。\n'
        '精确坐标见bv_contacts.csv和bv_outlines.csv，像素见pixels.csv。\n',encoding='utf-8')
    compact_seed_files(out)
    return data


def generate_library(root=ROOT, variants=3, seed=2026120110):
    root = Path(root)
    records = []
    for profile_index,(name,config,result_root) in enumerate(PROFILES):
        g = load_geometry(ROOT/'config'/config)
        for count in (1,2,4):
            parent = root/result_root/'随机初始版图'/'连通'/f'分散BV_{count}个'
            for index in range(1,variants+1):
                actual_seed = seed+profile_index*10000+count*100+index
                out = parent/f'随机{index:03d}'
                if out.exists():
                    data = json.loads(seed_grid(out).read_text(encoding='utf-8'))
                    if (data.get('geometry') != g or data.get('generation',{}).get('seed') != actual_seed
                            or data.get('model_settings',{}).get('via_count') != count
                            or data.get('requires_model_features') != list(FEATURES)
                            or any(not (out/name).is_file() for name in
                                   ('pixels.csv','bv_contacts.csv','bv_outlines.csv','说明.md'))):
                        raise FileExistsError(f'Existing seed is different or incomplete: {out}')
                else:
                    data = save_seed(g,out,actual_seed,count)
                records.append(dict(profile=name,via_count=count,number=index,path=str(out),
                    **data['generation']))
                print(f'Generated {name}, BV={count}, #{index}: {out}',flush=True)
    return records


def save_overview(records, out, number=1):
    from simulation.mom_comparison import drawing_rectangles
    from simulation.plot_mom_comparison import plt, LineCollection, ListedColormap, Rectangle, Polygon
    fig,axes = plt.subplots(len(PROFILES),3,figsize=(13,4*len(PROFILES)),layout='constrained')
    for row,(profile,_,_) in enumerate(PROFILES):
        for column,count in enumerate((1,2,4)):
            record = next(r for r in records if (r['profile'],r['via_count'],r['number'])==(profile,count,number))
            data = json.loads(seed_grid(record['path']).read_text(encoding='utf-8'))
            g,mask = data['geometry'],np.asarray(data['grid'])
            region = g['optimization_region']
            x0,x1,y0,y1 = (region[k] for k in ('x_min','x_max','y_min','y_max'))
            ax = axes[row,column]
            ax.imshow(mask,origin='lower',extent=(x0,x1,y0,y1),interpolation='nearest',
                      cmap=ListedColormap(['#e7ebef','#ffc048']),vmin=0,vmax=1)
            lines = [[(x,y0),(x,y1)] for x in np.linspace(x0,x1,mask.shape[1]+1)]
            lines += [[(x0,y),(x1,y)] for y in np.linspace(y0,y1,mask.shape[0]+1)]
            ax.add_collection(LineCollection(lines,linewidth=.25,colors='#516070',alpha=.7))
            rectangles = drawing_rectangles(g,mask)
            rectangles.extend(('bv_contact',*v['contact_mm']) for v in data['model_settings']['vias'])
            for name,xa,xb,ya,yb in rectangles:
                if name in ('pad','feed','bv_contact'):
                    ax.add_patch(Rectangle((xa,ya),xb-xa,yb-ya,fc='#ffc048',ec='#694915',lw=.6))
            for via in data['model_settings']['vias']:
                point = via['centre_mm']
                ax.add_patch(Polygon(Stadium().outline_mm(point),fc='#c66380',ec='#902040',lw=1))
                ax.annotate(via['id'],point,xytext=(0,8),textcoords='offset points',ha='center',color='#902040',fontsize=8)
            ax.set(xlim=(x0-.23,x1+.23),ylim=(y0-.05,y1+.05),aspect='equal',
                   title=f'{profile} | {g["pixel_size"]*1000:g} um | {count} BV')
            ax.axis('off')
    fig.suptitle(f'Dispersed random BV starting layouts #{number:03d}\nOrange: M1 / Red: BV / Geometry only, no S parameters',fontsize=16)
    fig.savefig(Path(out)/f'overview_{number:03d}.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--variants',type=int,default=3)
    parser.add_argument('--seed',type=int,default=2026120110)
    args = parser.parse_args()
    if not 1<=args.variants<=20 or args.seed<0:
        parser.error('Expected 1..20 variants and a nonnegative seed')
    records = generate_library(args.root,args.variants,args.seed)
    index = args.root/'output'/f'dispersed_bv_seeds_{args.seed}'
    index.mkdir(parents=True,exist_ok=False)
    (index/'index.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (index/'index.md').write_text('# 分散BV随机起始版图库\n\n'+
        '\n'.join(f'- {r["profile"]} / {r["via_count"]}个BV / 随机{r["number"]:03d}：[版图]({seed_image(r["path"]).as_posix()})' for r in records)+
        '\n\n本页为几何索引；对应缓存状态见各起点的cache_ready.json，统一桌面入口按文件自动选择普通或BV模型。\n',encoding='utf-8')
    for number in range(1,args.variants+1):
        save_overview(records,index,number)
    print(f'Index: {index}',flush=True)


if __name__=='__main__':
    main()
