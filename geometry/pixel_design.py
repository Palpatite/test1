"""Generate a reproducible pixel-layout baseline; dimensions are in mm."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _validate_substrate(sub):
    if not isinstance(sub, dict) or sub.get('thickness', 0) <= 0:
        raise ValueError('Substrate thickness must be positive')
    layers = sub.get('layers')
    if layers is None:
        return
    if not isinstance(layers, list) or len(layers) not in (1, 2):
        raise ValueError('Substrate layers must contain 1 or 2 dielectric layers (bottom to top)')
    total = 0.0
    for layer in layers:
        if (not isinstance(layer, dict) or layer.get('thickness', 0) <= 0
                or layer.get('relative_permittivity', 0) < 1
                or layer.get('loss_tangent_reference', 0) < 0):
            raise ValueError('Invalid dielectric layer parameters')
        total += float(layer['thickness'])
    if not math.isclose(total, float(sub['thickness']), rel_tol=0, abs_tol=1e-9):
        raise ValueError('Sum of dielectric layer thicknesses does not match substrate thickness')


def load_geometry(path=ROOT / 'config' / 'pixel_geometry.json'):
    g = json.loads(Path(path).read_text(encoding='utf-8'))
    region = g['optimization_region']
    p = g['pixel_size']
    if p <= 0 or not math.isclose(region['x_max'] - region['x_min'], p*g['columns_x'], abs_tol=1e-9) or not math.isclose(region['y_max'] - region['y_min'], p*g['rows_y'], abs_tol=1e-9):
        raise ValueError('Pixel dimensions do not match the optimization region')
    _validate_substrate(g.get('substrate'))
    return g


def initial_grid(g):
    # Straight strip, centered about y=0, rounded to whole pixels.
    rows, cols = g['rows_y'], g['columns_x']
    count = max(1, min(rows, round(g['feed']['width_nominal']/g['pixel_size'])))
    start = (rows-count)//2
    return [[int(start <= y < start+count) for _ in range(cols)] for y in range(rows)]


def substrate_slug(g=None):
    g = load_geometry() if g is None else g
    material = (g.get('substrate') or {}).get('material')
    if not material or material == 'SiC':
        return ''
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', str(material)).strip('_')
    if not slug:
        raise ValueError(f'Invalid substrate material identifier: {material!r}')
    return slug


def geometry_tag(g=None):
    g = load_geometry() if g is None else g
    tag = f'{g["pixel_size"]*1000:g}um'
    tag = tag if (g['rows_y'], g['columns_x']) == (51, 50) else f'{tag}_{g["rows_y"]}x{g["columns_x"]}'
    tag = tag+'_direct_pad' if g['feed']['length'] == 0 else tag
    slug = substrate_slug(g)
    if g.get('custom_grid'):
        tag = 'custom_'+tag
    return f'{tag}_{slug}' if slug else tag


def baseline_directory(g=None):
    return ROOT/'output'/f'pixel_baseline_{geometry_tag(g)}'


def flip_group(grid, x, y, size):
    if size <= 0 or x < 0 or y < 0 or y+size > len(grid) or x+size > len(grid[0]):
        raise ValueError('Group lies outside the grid')
    new = [row[:] for row in grid]
    for j in range(y, y+size):
        for i in range(x, x+size):
            new[j][i] ^= 1
    return new


def export(g, grid, out):
    out.mkdir(parents=True, exist_ok=True)
    reg, sub, p = g['optimization_region'], g['substrate'], g['pixel_size']
    with (out/'pixels.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['column','row','x_min_mm','y_min_mm','width_mm','height_mm','metal'])
        for y, row in enumerate(grid):
            for x, metal in enumerate(row):
                w.writerow([x,y,round(reg['x_min']+x*p,6),round(reg['y_min']+y*p,6),p,p,metal])
    with (out/'grid.json').open('w', encoding='utf-8') as f:
        json.dump({'row_direction': 'increasing y', 'grid': grid, 'geometry': g}, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    geometry = load_geometry(); layout = initial_grid(geometry)
    output = args.output or baseline_directory(geometry)
    export(geometry, layout, output)
    print(f'Wrote {geometry["columns_x"]} x {geometry["rows_y"]} pixel baseline to {output}')
    print(f'Metal strip width: {sum(row[0] for row in layout)*geometry["pixel_size"]:.3f} mm; feed: {geometry["feed"]["width_nominal"]:.3f} mm')
