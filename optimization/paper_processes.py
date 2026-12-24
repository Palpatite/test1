"""Ordered, full-mask PNGF evaluation for plain-pixel generational searches."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context

import numpy as np

from optimization.mom_pixel_updates import PixelNetwork
from simulation.mom_global_pngf import Store


def _init_worker(directory, geometry, frequencies, identity):
    from threadpoolctl import threadpool_limits
    global _network
    threadpool_limits(limits=1, user_api='blas')
    store = Store(directory, geometry)
    if store.manifest['identity'] != identity:
        raise ValueError('PNGF identity changed during worker startup')
    # Full-mask evaluation only uses the immutable frequency tables.
    _network = PixelNetwork(store, frequencies, np.zeros(store.layout.shape, bool))


def _solve(mask):
    return _network.evaluate_mask(mask)


class PopulationNetwork:
    """The parent owns the selected mask. Workers only evaluate complete candidates."""

    def __init__(self, store, mask, pool, workers):
        self.store = store
        self.mask = mask.copy()
        self.pool = pool
        self.prefetch = workers * 2

    def submit_mask(self, mask):
        return self.pool.submit(_solve, mask)

    def current_result(self):
        return self.submit_mask(self.mask).result()

    def reset_mask(self, mask):
        self.mask = mask.copy()


@contextmanager
def population_network(store, frequencies, mask, workers):
    pool = ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                               initializer=_init_worker,
                               initargs=(store.directory, store.geometry, frequencies,
                                         store.manifest['identity']))
    try:
        yield PopulationNetwork(store, mask, pool, workers)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
