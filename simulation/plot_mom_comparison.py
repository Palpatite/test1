"""Render the ADS drawing reference and the independent MoM sweep for either layout."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Polygon
import numpy as np
from geometry.mom_layout import pad_port_points_mm
from optimization.filter_target import target_from


def plot_layout(g, mask, rectangles, title, seed, out, *, point_markers=(), polygon_overlays=()):
    r, f, p = g['optimization_region'], g['feed'], g['pixel_size']
    x0, x1, y0, y1 = (r[key] for key in ('x_min', 'x_max', 'y_min', 'y_max'))
    ny, nx = mask.shape
    fig, ax = plt.subplots(figsize=(10.4, 9.5), layout='constrained')
    ax.imshow(mask, origin='lower', extent=(x0, x1, y0, y1), interpolation='nearest',
              cmap=ListedColormap(['#e7ebef', '#ffc048']), vmin=0, vmax=1)
    lines = [[(x, y0), (x, y1)] for x in np.linspace(x0, x1, nx+1)]
    lines += [[(x0, y), (x1, y)] for y in np.linspace(y0, y1, ny+1)]
    ax.add_collection(LineCollection(lines, linewidth=0.36, colors='#516070', alpha=0.65))
    for name, xa, xb, ya, yb in rectangles:
        if name == 'lc':
            ax.add_patch(Rectangle((xa, ya), xb-xa, yb-ya, fc='#dd8500', ec='none', zorder=3))
        if name in ('pad', 'feed', 'bv_contact'):
            ax.add_patch(Rectangle((xa, ya), xb-xa, yb-ya, fc='#ffc048', ec='#694915', lw=.9))
    for vertices in polygon_overlays:
        ax.add_patch(Polygon(vertices, closed=True, fc='#c66380', ec='#902040', lw=1.1, zorder=5))
    distance = f['length'] + f['pad_size']
    for marker in point_markers:
        x, y = marker['x_mm'], marker['y_mm']
        ax.plot(x, y, 'x', color='#902040', ms=8, mew=2)
        ax.annotate(marker['label'], (x, y), xytext=(0, 14), textcoords='offset points',
                    ha='center', color='#902040', fontsize=9)
    for i, (x, y) in enumerate(pad_port_points_mm(g), 1):
        sign = 2*i-3
        if f.get('port_location') == 'pad_center':
            ax.plot(x, y, 'o', color='#00649b', ms=5)
        else:
            ax.plot([x, x], [-f['pad_size']/2, f['pad_size']/2], color='#00649b', lw=2.6)
        ax.annotate(f'P{i}', xy=(x, y), xytext=(x+sign*.20, .32), ha='center',
                    color='#00649b', weight='bold', arrowprops=dict(arrowstyle='->', color='#00649b'))
    ax.set(xlim=(x0-distance-.22, x1+distance+.22), ylim=(y0-.10, y1+.10),
           xlabel='x (mm)', ylabel='y (mm)', aspect='equal')
    top = ax.secondary_xaxis('top', functions=(lambda x: (x-x0)/p-.5,
                                               lambda col: x0+(col+.5)*p))
    right = ax.secondary_yaxis('right', functions=(lambda y: (y-y0)/p-.5,
                                                   lambda row: y0+(row+.5)*p))
    top.set(xticks=sorted(set((*range(0, nx, 10), nx-1))), xlabel='Column (zero-based)')
    right.set(yticks=list(range(0, ny, 10)), ylabel='Row (zero-based)')
    seed_text = f'  |  seed {seed}' if seed is not None else ''
    ax.set_title(f'{title}{seed_text}  |  {mask.sum()} metal pixels\n'
                 f'{nx} columns × {ny} rows, {g["pixel_size"]*1000:g} μm pitch   /   Orange: M1   /   Blue: port',
                 pad=13, fontsize=12)
    fig.savefig(out / 'layout.png', dpi=180)
    plt.close(fig)


def plot_sweep(ghz, s, check_ghz, check, title, out, target=None):
    target = target_from(target)
    db = lambda x: 20*np.log10(np.maximum(abs(x), 1e-12))
    fig, ax = plt.subplots(figsize=(9.6, 5.4), layout='constrained')
    ax.plot(ghz, db(s[:, 1, 0]), color='#007281', lw=2, label='S21')
    ax.plot(ghz, db(s[:, 0, 0]), color='#bf5a26', label='S11')
    ax.plot(ghz, db(s[:, 1, 1]), color='#6552a2', label='S22')
    if len(check_ghz):
        ax.plot(check_ghz, db(check[:, 1, 0]), 'o', mfc='none', mec='#252a31', ms=5,
                linestyle='none', label='S21, 3 × 3 panels/pixel check')
    for band in target.pass_intervals:
        ax.axvspan(*band, color='seagreen', alpha=.07)
    for band in target.stopbands:
        ax.axvspan(*band, color='royalblue', alpha=.06)
        ax.plot(band, [target.stop_s21_max_db]*2, ':', color='gray')
    for level in (target.pass_s11_max_db, target.pass_s21_min_db):
        for band in target.pass_intervals:
            ax.plot(band, [level]*2, ':', color='gray')
    ax.set(xlim=(0, target.span[1]), xlabel='Frequency (GHz)', ylabel='Magnitude (dB)',
           title=f'{title}: independent quasi-static MoM\n50 Ω port normalization; DC is not solved')
    ax.grid(alpha=.24)
    ax.legend(ncols=2)
    fig.savefig(out / 's_parameters.png', dpi=180)
    plt.close(fig)
