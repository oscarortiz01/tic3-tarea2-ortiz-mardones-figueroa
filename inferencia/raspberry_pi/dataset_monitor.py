"""Sondeo y lectura en un hilo de trabajo; nunca bloquea la recepción de la GUI."""
from PyQt5 import QtCore

from dataset_tracking import DatasetTracker


class _ReaderWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(object, str)

    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    @QtCore.pyqtSlot(bool)
    def read(self, force):
        try:
            self.finished.emit(self.tracker.refresh(force), '')
        except (OSError, ValueError, TypeError) as error:
            self.finished.emit(None, str(error))


class DatasetMonitor(QtCore.QObject):
    updated = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    requested = QtCore.pyqtSignal(bool)

    def __init__(self, capture_root, reviewed_root=None, parent=None, interval_ms=1000):
        super().__init__(parent)
        self._busy = False
        self._pending = False
        self._stopped = False
        self.thread = QtCore.QThread(self)
        self.worker = _ReaderWorker(DatasetTracker(capture_root, reviewed_root))
        self.worker.moveToThread(self.thread)
        self.requested.connect(self.worker.read)
        self.worker.finished.connect(self._finished)
        self.thread.finished.connect(self.worker.deleteLater)
        self.timer = QtCore.QTimer(self, interval=interval_ms)
        self.timer.timeout.connect(self.refresh)
        self.thread.start()
        self.timer.start()

    def refresh(self, force=False):
        if self._stopped:
            return
        if self._busy:
            self._pending = self._pending or force
            return
        self._busy = True
        self.requested.emit(force)

    @QtCore.pyqtSlot(object, str)
    def _finished(self, report, error):
        self._busy = False
        if self._stopped:
            return
        if error:
            self.failed.emit(error)
        elif report is not None:
            self.updated.emit(report)
        if self._pending:
            self._pending = False
            self.refresh(force=True)

    def stop(self):
        self._stopped = True
        self.timer.stop()
        self.thread.quit()
        self.thread.wait()
