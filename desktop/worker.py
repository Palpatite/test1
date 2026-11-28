"""Qt thread bridge; numerical work and file I/O stay outside the GUI thread."""
from PySide6.QtCore import QThread, Signal

from desktop.session import RunControl, run_task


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
