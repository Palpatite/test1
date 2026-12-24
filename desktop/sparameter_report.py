"""Explicit, sample-only S-parameter figures, extrema and portable data tables."""
import csv
from dataclasses import asdict
import json

import numpy as np

from optimization.filter_target import target_from


def summarize(ghz, scattering, target=None, source='Source not recorded'):
    target = target_from(target)
    f, s = np.asarray(ghz, float), np.asarray(scattering, complex)
    if (f.ndim != 1 or not len(f) or s.shape != (len(f), 2, 2) or
            not np.isfinite(f).all() or not np.isfinite(s).all() or
            (f <= 0).any() or len(np.unique(f)) != len(f)):
        raise ValueError('Expected unique positive GHz samples and finite complex 2-port data')
    db = 20*np.log10(np.maximum(np.abs(s), 1e-15))

    def metric(label, parameter, band, limit, direction):
        indices = np.flatnonzero((f >= band[0]) & (f <= band[1]))
        row, col = (0, 0) if parameter == 'S11' else (1, 0)
        result = dict(label=label, parameter=parameter, band_ghz=band, limit_db=limit,
                      requirement=direction, sample_count=len(indices), value_db=None,
                      frequency_ghz=None, margin_db=None, passed=None)
        if len(indices):
            values = db[indices, row, col]
            i = indices[np.argmax(values) if direction == '<=' else np.argmin(values)]
            value = float(db[i, row, col])
            margin = limit-value if direction == '<=' else value-limit
            result.update(value_db=value, frequency_ghz=float(f[i]), margin_db=margin, passed=bool(margin >= 0))
        return result

    rows = []
    for i, band in enumerate(target.pass_intervals, 1):
        name = f'Passband {i}' if len(target.pass_intervals) > 1 else 'Passband'
        rows.extend((metric(name+' worst S11', 'S11', band, target.pass_s11_max_db, '<='),
                     metric(name+' lowest S21', 'S21', band, target.pass_s21_min_db, '>=')))
    rows += [metric(f'Stopband {i} highest S21', 'S21', band, target.stop_s21_max_db, '<=')
             for i, band in enumerate(target.stopbands, 1)]
    return dict(source=source, sample_count=len(f), frequencies_ghz=f.tolist(), target=asdict(target),
                dc_evaluated=False, lowest_sample_frequency_ghz=float(f.min()),
                metrics=rows, sampled_requirements_passed=(None if any(r['passed'] is None for r in rows)
                                                          else all(r['passed'] for r in rows)),
                qualification='Only actual samples are assessed; no dense sweep or ADS verification implied.')


def export_report(out, ghz, scattering, target, source, title, reference_ohm):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    report = summarize(ghz, scattering, target, source)
    t = target_from(target)
    order = np.argsort(ghz)
    f, s = np.asarray(ghz)[order], np.asarray(scattering)[order]
    db = 20*np.log10(np.maximum(np.abs(s), 1e-15))
    (out/'s_parameters_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (out/'s_parameters.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        parameters = [('S11', 0, 0), ('S21', 1, 0), ('S12', 0, 1), ('S22', 1, 1)]
        writer.writerow(['frequency_GHz', *(name+suffix for name, _, _ in parameters
                                           for suffix in ('_dB', '_phase_deg', '_real', '_imag'))])
        for freq, sample, magnitude in zip(f, s, db):
            writer.writerow([float(freq), *(float(value) for _, i, j in parameters
                                            for value in (magnitude[i, j], np.angle(sample[i, j], deg=True),
                                                          sample[i, j].real, sample[i, j].imag))])

    table_height = max(1.5, .28*len(report['metrics'])+.5)
    fig = plt.figure(figsize=(12, 9.2+max(0, table_height-1.5)), layout='constrained')
    grid = fig.add_gridspec(2, 1, height_ratios=(3.7, table_height))
    ax, info = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    colors = dict(S11='#c55a16', S21='#0072b2')
    ax.plot(f, db[:, 0, 0], '-o', color=colors['S11'], lw=1.8, ms=4,
            label='S11 | input reflection | orange circles')
    ax.plot(f, db[:, 1, 0], '--s', color=colors['S21'], lw=1.8, ms=4,
            label='S21 | forward transmission | blue squares')
    for band in t.pass_intervals:
        ax.axvspan(*band, color='#d9efe0', zorder=0)
    for band in t.stopbands:
        ax.axvspan(*band, color='#dfe8fa', zorder=0)
        ax.plot(band, [t.stop_s21_max_db]*2, ':', color=colors['S21'], lw=1.5)
    for band in t.transitions:
        ax.axvspan(*band, color='#fff0d1', zorder=0)
    for value, color in ((t.pass_s11_max_db, colors['S11']), (t.pass_s21_min_db, colors['S21'])):
        for band in t.pass_intervals:
            ax.plot(band, [value]*2, ':', color=color, lw=1.5)
    # Numbers connect actual extremum markers to the table, keeping text off the curves.
    for number, row in enumerate(report['metrics'], 1):
        if row['value_db'] is not None:
            ax.annotate(str(number), (row['frequency_ghz'], row['value_db']), xytext=(7, 9),
                        textcoords='offset points', fontsize=10, weight='bold',
                        color=colors[row['parameter']],
                        bbox=dict(boxstyle='circle,pad=.2', fc='white', ec=colors[row['parameter']]))
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color='gray', ls=':', label='Dotted: specification limits'),
                Patch(fc='#d9efe0', label='Passband'), Patch(fc='#fff0d1', label='Transition (unscored)'),
                Patch(fc='#dfe8fa', label='Stopband')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.19), ncols=2, fontsize=9)
    ax.set(xlim=t.span, xlabel='Frequency (GHz)', ylabel='S-parameter magnitude (dB)')
    ax.grid(alpha=.22)
    source_label = ('PNGF optimization samples | quasi-static MoM' if 'PNGF' in source else
                    'Saved samples | source details in report')
    fig.suptitle(f'{title}\n{source_label} | {len(f)} actual points | {reference_ohm:g} ohm reference',
                 fontsize=12, weight='bold')
    info.axis('off')
    table_rows = []
    for i, r in enumerate(report['metrics'], 1):
        table_rows.append([f'{i}  {r["label"]}', f'{r["band_ghz"][0]:g}-{r["band_ghz"][1]:g}',
                           '--' if r['value_db'] is None else f'{r["value_db"]:.3f}',
                           '--' if r['frequency_ghz'] is None else f'{r["frequency_ghz"]:.6g}',
                           f'{r["requirement"]} {r["limit_db"]:g}',
                           'NO SAMPLES' if r['passed'] is None else 'PASS' if r['passed'] else 'FAIL'])
    table = info.table(cellText=table_rows,
                       colLabels=['Metric (curve marker)', 'Band / GHz', 'Worst / dB', 'At / GHz', 'Limit / dB', 'Sample check'],
                       colWidths=[.29, .14, .13, .13, .13, .18], bbox=[0, .28, 1, .7], cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for i, r in enumerate(report['metrics'], 1):
        table[i, 5].set_facecolor('#dcf2df' if r['passed'] else '#ffe2df' if r['passed'] is False else '#eeeeee')
    info.text(0, .12, 'Symbols are solved frequencies; connecting segments are visual guides, not a dense sweep.\n'
              'PASS applies only to saved samples; DC is not solved. Complex values: s_parameters.csv / response.s2p.',
              fontsize=9, va='center', transform=info.transAxes)
    fig.savefig(out/'s_parameters.png', dpi=180)
    plt.close(fig)

    lines = ['# S参数结果说明', '', f'- 来源：{source}', f'- 版图/快照：{title}',
             f'- 参考阻抗：{reference_ohm:g} Ω；实际求解频点：{len(f)}个。',
             '- S11：从端口1输入时返回端口1的反射，通带内越负越好；图中橙色圆点实线。',
             '- S21：从端口1到端口2的传输，通带越接近0 dB越好、阻带越负越好；蓝色方点虚线。',
             '- 图中圈号对应下表；浅绿/浅黄/浅蓝分别是通带/过渡带/阻带，点线是对应指标。',
             '- 连线只连接实际样点，不代表密扫；采样达标不等于全频带或ADS验证达标。', '',
             '| 编号/指标 | 频带 GHz | 最差值 dB | 对应频率 GHz | 目标 dB | 裕量 dB | 采样判定 |',
             '|---|---|---|---|---|---|---|']
    if t.span[0] == 0:
        lines.insert(5, '- 0 GHz仅为设计边界；未执行直流求解，低于首个实际频点的性能未验证。')
    for i, r in enumerate(report['metrics'], 1):
        fmt = lambda v: '无样点' if v is None else f'{v:.9g}'
        lines.append(f'| {i} {r["label"]} | {r["band_ghz"][0]:g}–{r["band_ghz"][1]:g} | '
                     f'{fmt(r["value_db"])} | {fmt(r["frequency_ghz"])} | {r["requirement"]} {r["limit_db"]:g} | '
                     f'{fmt(r["margin_db"])} | {"未评估" if r["passed"] is None else "达标" if r["passed"] else "未达标"} |')
    lines += ['', '裕量为正表示有余量，为负表示超标。每个阻带单独检查，过渡带内部不设硬指标。',
              'CSV可用Excel打开，列出全部实际频点的S11/S21/S12/S22：dB、相位（度）、复数实部和虚部。',
              'response.s2p为可导入ADS的Touchstone复数数据；JSON提供精确指标、频率及本轮设计目标。',
              'S12是反向传输，S22是端口2输入反射；主图仅画S11/S21，避免混淆。', '']
    (out/'S参数说明.md').write_text('\n'.join(lines), encoding='utf-8')
    return report
