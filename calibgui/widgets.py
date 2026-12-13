"""Shared widgets and the background-process runner."""
from __future__ import annotations

import json
import os
import sys
import tempfile

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Qt, Signal
from PySide6.QtGui import QPixmap, QPainter, QDesktopServices, QTextCursor
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QFileDialog, QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
                               QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget, QListWidget, QListWidgetItem)

from . import theme

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(PKG_DIR)            # folder that holds calibgui/ (project root in dev mode)
FROZEN = getattr(sys, "frozen", False)


def open_path(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def label(text: str, name: str = "") -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(name in ("help", "muted"))
    return lb


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


# ---------------------------------------------------------------------------
class PathPicker(QWidget):
    """Line edit + Browse for a folder (or file)."""
    changed = Signal(str)

    def __init__(self, placeholder="", mode="dir", file_filter="", parent=None):
        super().__init__(parent)
        self.mode, self.file_filter = mode, file_filter
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.btn = QPushButton("Browse…")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.btn)
        self.btn.clicked.connect(self._browse)
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.path()))

    def path(self) -> str:
        return self.edit.text().strip().strip('"')

    def set_path(self, p: str, emit=True) -> None:
        self.edit.setText(p)
        if emit:
            self.changed.emit(p)

    def _browse(self):
        start = self.path() or os.path.expanduser("~")
        if self.mode == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose folder", start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose file", start, self.file_filter)
        if p:
            self.set_path(os.path.normpath(p))


# ---------------------------------------------------------------------------
class LogView(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("log")
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setMaximumBlockCount(20000)

    def append_text(self, text: str) -> None:
        if not text:
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        cur = self.textCursor()
        cur.movePosition(QTextCursor.End)
        cur.insertText(text)
        if at_end:
            bar.setValue(bar.maximum())


# ---------------------------------------------------------------------------
class ImageView(QGraphicsView):
    """Zoom with the mouse wheel, pan by dragging, double-click to fit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHints(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._fitted = True
        self._empty = True

    def set_pixmap(self, pm: QPixmap, keep_view=False) -> None:
        self._empty = pm.isNull()
        self._item.setPixmap(pm)
        self._scene.setSceneRect(self._item.boundingRect())
        if not keep_view or self._fitted:
            self.fit()

    def set_image_file(self, path: str) -> None:
        self.set_pixmap(QPixmap(path) if path and os.path.exists(path) else QPixmap())

    def fit(self) -> None:
        if not self._empty:
            self.fitInView(self._item, Qt.KeepAspectRatio)
        self._fitted = True

    def wheelEvent(self, e):
        if self._empty:
            return
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self._fitted = False

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fitted:
            self.fit()


# ---------------------------------------------------------------------------
class CheckList(QListWidget):
    """Shows [(level, message)] from cfg_schema.check()."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setSelectionMode(QListWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)

    def show_results(self, results) -> None:
        from PySide6.QtGui import QColor
        self.clear()
        for level, msg in results:
            it = QListWidgetItem(f"{theme.LEVEL_MARK[level]}  {msg}")
            it.setForeground(QColor(theme.LEVEL_COLOR[level]) if level != "info" else QColor(theme.INK))
            self.addItem(it)


# ---------------------------------------------------------------------------
class ProcessRunner(QObject):
    """
    Runs one worker in a separate process and streams its log.

    The worker writes everything it prints to a log file (see workers.Tee); the
    runner tails that file. This works the same from source and from the
    windowed .exe, where a child process may have no console to print to.
    """
    output = Signal(str)                  # new log text
    finished = Signal(int, bool)          # exit code, stopped by user

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)
        self._log_path = ""
        self._pos = 0
        self._stopped = False
        self._pipe = b""
        self.text = ""                    # full log of the current/last run

    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def start(self, worker: str, job: dict) -> None:
        self._log_path = job["log"]
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        open(self._log_path, "w").close()
        self._pos, self._stopped, self._pipe, self.text = 0, False, b"", ""

        fd, job_path = tempfile.mkstemp(prefix="calibgui_job_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(job, f)

        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("MPLBACKEND", "Agg")
        if FROZEN:
            program, args = sys.executable, ["--worker", worker, job_path]
        else:
            program, args = sys.executable, ["-m", "calibgui", "--worker", worker, job_path]
            old = env.value("PYTHONPATH", "")
            env.insert("PYTHONPATH", APP_ROOT + (os.pathsep + old if old else ""))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(APP_ROOT if not FROZEN else os.path.dirname(sys.executable))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._drain)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(self._error)
        self.proc.start(program, args)
        self._timer.start()

    def stop(self) -> None:
        if self.running():
            self._stopped = True
            self.proc.kill()

    # ------------------------------------------------------------- internals
    def _drain(self):
        self._pipe += bytes(self.proc.readAllStandardOutput())

    def _poll(self):
        try:
            with open(self._log_path, "rb") as f:
                f.seek(self._pos)
                chunk = f.read()
        except OSError:
            return
        if chunk:
            # do not split a multi-byte character or a line across two polls
            cut = chunk.rfind(b"\n") + 1 if self.running() else len(chunk)
            if cut:
                self._pos += cut
                txt = chunk[:cut].decode("utf-8", errors="replace").replace("\r\n", "\n")
                self.text += txt
                self.output.emit(txt)

    def _error(self, err):
        if err == QProcess.FailedToStart:
            self._timer.stop()
            msg = "The worker process could not be started.\n"
            self.text += msg
            self.output.emit(msg)
            self.finished.emit(-1, False)

    def _done(self, code, _status):
        self._timer.stop()
        self._drain()
        self._poll()
        if not self.text.strip() and self._pipe.strip():      # crashed before logging started
            txt = self._pipe.decode("utf-8", errors="replace")
            self.text += txt
            self.output.emit(txt)
        self.finished.emit(code, self._stopped)
