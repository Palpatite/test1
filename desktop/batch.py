"""Run independent distributed starts sequentially with identical RF sampling."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import signal
from uuid import uuid4

from desktop.session import DEFAULT_FREQS, DISTRIBUTED_GRIDS, RunControl, parse_frequencies, run_task
from optimization.mom_search import SearchConfig
from simulation.mom_device import ROOT


def run_batch(grids, ghz, config, control, output, emit=print, task=run_task):
    """Persist each independent run and rank the results on one sampling grid."""
    ghz = tuple(ghz)
    directories, winner = [], None
    for index, grid in enumerate(grids):
        if not control.boundary(lambda _: None):
            break
        cfg = replace(config, seed=config.seed+index)
        emit(f'起点 {index+1}：{grid}，搜索种子 {cfg.seed}')
        directory, summary = task(grid, ghz, cfg, control, lambda _: None, output_root=output)
        if summary.get('discarded'):
            emit('用户停止：本轮未保存，不参与最佳结果排名。')
            break
        row = dict(run=str(directory.relative_to(output)), initial_grid=str(grid), seed=cfg.seed, **summary)
        directories.append(row)
        if 'best' in row and (winner is None or row['best']['rank'] < winner['best']['rank']):
            winner = row
        emit(f'完成：{directory} / {summary["stop_reason"]}')
        if summary['stop_reason'] == 'user_stop':
            emit('用户停止：已保留本轮最佳并标记未完成，后续种子不再启动。')
            break
    report = dict(frequencies_ghz=list(ghz), runs=directories,
                  winner=winner['run'] if winner else None)
    if directories:
        output.mkdir(parents=True, exist_ok=True)
        (output/'batch_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, action='append', help='Explicit start mask; may be repeated')
    parser.add_argument('--budget', type=int, required=True, help='Candidate budget for each start')
    parser.add_argument('--freqs', default=','.join(map(str, DEFAULT_FREQS)))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    from desktop.run_storage import resolve_path
    grids = tuple(resolve_path(p) for p in (args.grid or DISTRIBUTED_GRIDS))
    if not all(p.is_file() for p in grids):
        parser.error('One or more starting grid files are missing')
    try:
        cfg = SearchConfig(evaluation_budget=args.budget, seed=args.seed, regional_groups=True)
        frequencies = parse_frequencies(args.freqs)
        if args.seed < 0:
            raise ValueError('Seed must be nonnegative')
    except ValueError as exc:
        parser.error(str(exc))
    name = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8]
    out = ROOT/'output'/'distributed_batches'/name
    ctrl = RunControl()
    signal.signal(signal.SIGINT, lambda *_: ctrl.stop())
    result = run_batch(grids, frequencies, cfg, ctrl, out)
    if result['runs']:
        print(f'对照报告：{out / "batch_summary.json"}，最佳运行：{result["winner"]}')
    else:
        print('没有已完成的运行，未保存批量优化结果。')
