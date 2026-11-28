"""Algorithm-based result storage and offline snapshot image exports."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import re
import shutil

import numpy as np

from geometry.pixel_design import ROOT, export
from optimization.filter_target import target_from

RESULT_ROOT = ROOT/'optimization_results'
INITIAL = '起始版图及S参数'
PROCESS = '中间过程'
BEST = '最优版图及S参数'
ALGORITHMS = dict(none='贪心', tabu='贪心_禁忌', anneal='贪心_退火', genetic='直接遗传_精修', nsga2='NSGAII_精修', map_elites='MAPElites_结构探索')


def discard_run(directory, output_root):
    """Remove one verified optimizer run inside its explicitly selected output root."""
    root, target = Path(output_root).resolve(), Path(directory).resolve()
    if (target == root or not target.is_relative_to(root)
            or not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{8}', target.name)):
        raise ValueError(f'拒绝清理运行目录之外的路径：{target}')
    manifest = json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    if not isinstance(manifest.get('config'), dict) or 'initial_grid' not in manifest:
        raise ValueError(f'不是有效的优化运行目录，未删除：{target}')
    shutil.rmtree(target)


def target_folder(target):
    return dict(lowpass='低通', bandpass='带通', highpass='高通')[target_from(target).kind]


def save_target_description(run, manifest):
    """Publish a readable specification from this run's saved configuration."""
    config = manifest['config']
    target = target_from(config.get('target'))
    frequencies = manifest['frequencies_ghz']
    bands = lambda band: f'{band[0]:g}–{band[1]:g} GHz'
    policy = manifest.get('dc_path_policy', 'not_recorded')
    selection = (config.get('enhancement') if config.get('enhancement') in ('nsga2', 'map_elites') else 'scalar'
                 if config.get('enhancement') == 'genetic' else config.get('genetic_selection', 'scalar'))
    topology = dict(disconnected='禁止两端连续金属直通；两端各自接触设计区，允许耦合传输',
                    connected='两端须通过共边金属连通', not_recorded='历史运行未记录，不能按新规则推断')[policy]
    text = [
        '# 本轮优化目标', '',
        f'- 类型：{target_folder(target)}',
        f'- 导通拓扑：{topology}',
        f'- 通带：{bands(target.passband)}',
        f'- 通带 S11 ≤ {target.pass_s11_max_db:g} dB',
        f'- 通带 S21 ≥ {target.pass_s21_min_db:g} dB',
        f'- 阻带：{"；".join(bands(b) for b in target.stopbands)}',
        f'- 所有阻带内 S21 ≤ {target.stop_s21_max_db:g} dB',
        f'- 过渡带：{"；".join(f"{bands(b)}（宽 {b[1]-b[0]:g} GHz）" for b in target.transitions)}，内部不评分。',
        '- 未达标先减少超标；全部达标后继续压低所有阻带里最高的 S21。',
        f'- 0.5–4 GHz 优先：{"开启" if config.get("lowband_first") else "关闭"}',
        f'- S11 专项模式：{"开启" if config.get("matching_focus") else "关闭"}',
        f'- 每个浮置岛罚分：{config.get("island_weight", .1):g}',
        f'- 遗传选择：{selection}；初始遗传停滞阈值 {config.get("genetic_patience", 250)} 次（运行中修改另记日志）',
        f'- MAP-Elites每轴分箱：{config.get("map_bins", 6)}；容量上限 {config.get("map_bins", 6)**2}（仅该方法生效）',
        f'- 停滞回退扰动：{"开启" if config.get("restart_enabled", False) else "关闭或历史未记录"}；'
        f'停滞 {config.get("restart_patience", 150)} 次；每批 {config.get("restart_candidates", 5)} 张；'
        f'最多重试 {config.get("restart_batches", 1)} 批',
        f'- 采样点数：{len(frequencies)}',
        f'- 实算采样频率 / GHz：{", ".join(f"{f:g}" for f in frequencies)}',
        '', '以上是本轮设置，不是已达到的性能；稀疏采样达标仍需密扫和独立验证。',
        '来源：manifest.json 中的 config.target、frequencies_ghz 和搜索配置。', '',
    ]
    record = dict(target=asdict(target), frequencies_ghz=frequencies,
                  dc_path_policy=policy,
                  transition_bands_ghz=target.transitions,
                  lowband_first=config.get('lowband_first', False),
                  matching_focus=config.get('matching_focus', False),
                  island_weight=config.get('island_weight', .1),
                  restart_enabled=config.get('restart_enabled', False),
                  restart_patience=config.get('restart_patience', 150),
                  restart_candidates=config.get('restart_candidates', 5),
                  restart_batches=config.get('restart_batches', 1), genetic_selection=selection,
                  genetic_patience=config.get('genetic_patience', 250),
                  source='manifest.json', inferred_default='target' not in config)
    (run/'optimization_target.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    (run/'优化目标.md').write_text('\n'.join(text), encoding='utf-8')


def algorithm_folder(config):
    name = ALGORITHMS[config.enhancement]
    if config.genetic_on_stall and config.enhancement not in ('genetic', 'nsga2', 'map_elites'):
        name += ('_MAPElites接力' if config.genetic_selection == 'map_elites' else
                 '_NSGAII接力' if config.genetic_selection == 'nsga2' else '_遗传接力')
    if config.lowband_first:
        name += '_低频优先'
    return name


def snapshot_path(run, step, version=2):
    if version == 1:
        return run/f'accepted_{step:05d}.npz'
    return run/(INITIAL if step == 0 else PROCESS)/f'accepted_{step:05d}.npz'


def export_images(run, snapshot, target):
    """A separate process keeps matplotlib away from the Qt worker's threads."""
    completed = subprocess.run([sys.executable, '-B', '-m', 'desktop.result_files',
                                '--run', str(run), '--snapshot', str(snapshot), '--target', str(target)],
                               cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if completed.returncode:
        raise RuntimeError(f'结果图片导出失败：{completed.stderr}')


def render(run, snapshot, target):
    from simulation.mom_comparison import drawing_rectangles, write_sweep
    from simulation.plot_mom_comparison import plot_layout, plot_sweep
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    g = manifest['geometry']
    with np.load(snapshot, allow_pickle=False) as data:
        mask, ghz, s = (data[key] for key in ('mask', 'frequencies_ghz', 'scattering'))
    export(g, mask.astype(int).tolist(), target)
    plot_layout(g, mask, drawing_rectangles(g, mask.astype(int)),
                'Saved optimization layout', None, target)
    plot_sweep(ghz, s, np.array([]), np.empty((0, 2, 2), complex),
               f'PNGF optimization samples ({len(ghz)} points)', target,
               manifest.get('config', {}).get('target'))
    write_sweep(target, ghz, s, g['feed']['reference_impedance_ohm'], 'response',
                g['feed'].get('port_location', 'pad_outer_edge'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'snapshot', 'target'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    render(args.run, args.snapshot, args.target)
