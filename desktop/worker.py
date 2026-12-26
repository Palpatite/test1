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
            if self.options.pop('prepare_pngf', False):
                from desktop.custom_size import prepare_table

                def report(message):
                    self.event.emit(dict(kind='preparation', message=message))

                prepare_table(self.options['geometry'], self.options['table'], report, lambda: self.control.stop_requested)
                if self.control.stop_requested:
                    self.event.emit(dict(kind='cancelled_preparation'))
                    return
                report('校验通过 · 正在初始化优化')
            run_task(*self.args, **self.options)
        except Exception as exc:
            self.error.emit(f'{type(exc).__name__}: {exc}')


class InitialResponseWorker(QThread):
    """Evaluate a single mask, optionally preparing a custom table without starting a run."""
    ready = Signal(object)
    error = Signal(str)

    def __init__(self, mask, frequencies, geometry, table, model, parent=None):
        super().__init__(parent)
        self.prepare_pngf = False
        self.mask, self.frequencies = mask.copy(), tuple(frequencies)
        self.geometry, self.table, self.model = geometry, table, model

    def run(self):
        import numpy as np
        from optimization.mom_pixel_updates import PixelNetwork
        from simulation.mom_global_pngf import Store

        try:
            if self.prepare_pngf:
                from desktop.custom_size import prepare_table
                prepare_table(self.geometry, self.table, lambda _: None, self.isInterruptionRequested)
                if self.isInterruptionRequested():
                    return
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
