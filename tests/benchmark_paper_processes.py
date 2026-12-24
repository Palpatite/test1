"""Benchmark paper-GA initial candidates in independent Windows processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
import os
import threading
import time

import numpy as np
import psutil

from geometry.pixel_design import ROOT, load_geometry
from optimization.filter_target import FilterTarget
from optimization.mom_pixel_updates import PixelNetwork
from optimization.mom_search import SearchConfig
from optimization.paper_ga import search_generations
from optimization.pixel_topology import PixelTopology
from simulation.mom_global_pngf import Store, table_directory


BATCH_SIZE = 24
GHZ = (.5, *range(1, 21))
GRID = ROOT/'optimization_results_100um_51x50/随机初始版图/不连通/随机002/随机002.json'


def init_worker(g, barrier):
    global network
    store = Store(table_directory(g), g)
    # Full-mask evaluation reads the frequency tables only. No inverse per worker.
    network = PixelNetwork(store, np.asarray(GHZ)*1e9, np.zeros(store.layout.shape, bool))
    barrier.wait(timeout=180)


def ready(_):
    return os.getpid()


def evaluate(mask):
    return os.getpid(), network.evaluate_mask(mask)


def initial_masks(config, topology, initial):
    """Look ahead only within independent draws; the real GA checks every mask."""
    rng = np.random.default_rng(config.seed)
    seen = {initial.tobytes()}
    while len(seen) <= BATCH_SIZE:
        mask = rng.random(initial.shape) < config.paper_initial_density
        if mask.tobytes() not in seen and topology.inspect(mask).valid:
            seen.add(mask.tobytes())
            yield mask


class Replay:
    def __init__(self, store, initial, response, masks, pool):
        self.store, self.mask, self.response = store, initial.copy(), response
        self.masks, self.pool = masks, pool
        self.results = None
        self.workers = set()
        self.responses = []

    def current_result(self):
        return self.response

    def evaluate_mask(self, mask):
        if self.results is None:
            self.results = self.pool.map(evaluate, self.masks, chunksize=1)
        np.testing.assert_array_equal(self.masks[len(self.responses)], mask)
        pid, s = next(self.results)
        self.workers.add(pid)
        self.responses.append(s)
        return s

    def reset_mask(self, mask):
        # GA only needs the best mask. No local low-rank refinement in this benchmark.
        self.mask = mask.copy()


def monitor(done, workers, stats):
    psutil.cpu_percent()
    while not done.wait(.25):
        stats['load'].append(psutil.cpu_percent())
        stats['avail'].append(psutil.virtual_memory().available)
        stats['private'].append(sum(p.memory_info().private for p in workers))


def run(n, store, initial, response, topology, cfg, out):
    context = get_context('spawn')
    start = time.perf_counter()
    with ProcessPoolExecutor(n, mp_context=context, initializer=init_worker,
                             initargs=(store.geometry, context.Barrier(n))) as pool:
        list(pool.map(ready, range(n)))
        processes = [p for p in psutil.Process().children() if p.is_running()]
        stats = dict(load=[], avail=[], private=[])
        done = threading.Event()
        thread = threading.Thread(target=monitor, args=(done, processes, stats))
        thread.start()
        begin = time.perf_counter()
        try:
            masks = list(initial_masks(cfg, topology, initial))
            oracle = Replay(store, initial, response, masks, pool)
            def observe(event):
                if event['paper_generation'] > 0:
                    done.set()

            result = search_generations(oracle, topology, GHZ, cfg, tuple(np.ndindex(initial.shape)),
                                        checkpoint=out/f'best_{n}.npz',
                                        observe=observe, can_continue=lambda: not done.is_set())
            elapsed = time.perf_counter()-begin
        finally:
            done.set()
            thread.join()
        if len(oracle.workers) != n or result['evaluations'] != BATCH_SIZE:
            raise RuntimeError('Worker or evaluation count mismatch')
        cpu = sum(sum(p.cpu_times()[:2]) for p in processes)
    scores = np.asarray([row['candidate']['score'] for row in result['history']])
    data = dict(scattering=np.asarray(oracle.responses), scores=scores, masks=np.asarray(masks))
    np.savez_compressed(out/f'batch_{n}.npz', **data, frequencies_ghz=GHZ)
    row = dict(workers=n, evaluations=result['evaluations'], setup_s=begin-start,
               elapsed_s=elapsed, seconds_per_mask=elapsed/len(scores), masks_per_min=60*len(scores)/elapsed,
               system_cpu_pct=float(np.mean(stats['load'])), worker_cpu_s_with_setup=cpu,
               peak_private_gib=max(stats['private'])/2**30, min_available_gib=min(stats['avail'])/2**30,
               best_score=result['best']['score'], accepted=result['accepted_moves'],
               rejected=result['topology_rejections'])
    return row, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', nargs='+', type=int, default=[2, 4, 6, 8])
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    g = load_geometry(ROOT/'config/pixel_geometry_100um_51x50.json')
    store = Store(table_directory(g), g)
    topology = PixelTopology.from_layout(store.layout, False)
    initial = np.array(json.loads(GRID.read_text(encoding='utf8'))['grid'], bool)
    topology.validate(initial)
    cfg = SearchConfig(seed=42, enhancement='paper_ga', paper_population=BATCH_SIZE+1, paper_generations=1,
                       paper_tournament=8, paper_elites=2, dc_path_policy='disconnected',
                       target=FilterTarget('bandpass', (7., 8.), ((.5, 6.), (9., 20.))))
    out = ROOT/'output'/datetime.now().strftime('paper_processes_%Y%m%d_%H%M%S')
    out.mkdir()
    print(out, flush=True)
    ctx = get_context('spawn')
    with ProcessPoolExecutor(1, mp_context=ctx, initializer=init_worker,
                             initargs=(g, ctx.Barrier(1))) as pool:
        _, response = pool.submit(evaluate, initial).result()
    report = dict(config=asdict(cfg), initial=str(GRID), identity=store.manifest['identity'],
                  frequencies_ghz=GHZ, rows=[])
    reference = None
    for n in args.workers:
        print('Starting', n, flush=True)
        row, data = run(n, store, initial, response, topology, cfg, out)
        if reference is None:
            reference = data
        np.testing.assert_array_equal(data['masks'], reference['masks'])
        for k in ('scattering', 'scores'):
            assert np.isfinite(data[k]).all()
            row['max_diff_'+k] = float(np.max(np.abs(reference[k]-data[k])))
            np.testing.assert_allclose(reference[k], data[k], rtol=1e-9, atol=1e-10)
        report['rows'].append(row)
        (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()


