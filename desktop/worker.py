"""Qt thread bridge; numerical work and file I/O stay outside the GUI thread."""
from contextlib import nullcontext

from PySide6.QtCore import QThread, Signal

from desktop.session import InitialResponse, RunControl, Snapshot, run_task


class SearchWorker(QThread):
    event = Signal(object)
    error = Signal(str)

    def __init__(self, grid, frequencies, config, parent=None, **options):
        super().__init__(parent)
        self.control = RunControl()
        self.args = grid, frequencies, config, self.control, self.event.emit
        self.options = options

    def run(self):
        try:
            run_task(*self.args, **self.options)
        except Exception as exc:
            self.error.emit(f'{type(exc).__name__}: {exc}')


class InitialResponseWorker(QThread):
    """Evaluate a single mask with the existing table, without starting a run."""
    ready = Signal(object)
    error = Signal(str)

    def __init__(self, mask, frequencies, geometry, table, model, parent=None):
        super().__init__(parent)
        self.mask, self.frequencies = mask.copy(), tuple(frequencies)
        self.geometry, self.table, self.model = geometry, table, model

    def run(self):
        import numpy as np
        from optimization.mom_pixel_updates import PixelNetwork
        from simulation.mom_global_pngf import Store

        try:
            cache = (nullcontext(Store(self.table, self.geometry)) if self.model is None else
                     self.model.open_store(self.table, self.geometry))
            samples = []
            with cache as store:
                for frequency in self.frequencies:
                    if self.isInterruptionRequested():
                        return
                    # Use the same initialization solve as search, one frequency at a time.
                    samples.append(PixelNetwork(store, [frequency*1e9], self.mask).current_result()[0])
            scattering = np.asarray(samples)
            if not np.isfinite(scattering).all():
                raise ValueError('PNGF返回了非有限S参数')
            if not self.isInterruptionRequested():
                self.ready.emit(InitialResponse(
                    self.frequencies, Snapshot(0, 0, False, self.mask, scattering, {})))
        except Exception as exc:
            self.error.emit(f'{type(exc).__name__}: {exc}')
