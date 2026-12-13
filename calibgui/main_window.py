"""Main window: experiment-folder bar + Points / Config / Calibration / Results tabs."""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from . import __version__
from .tab_calibration import CalibrationTab
from .tab_config import ConfigTab
from .tab_points import PointsTab
from .tab_results import ResultsTab
from .widgets import PathPicker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PTV Self-Calibration")
        self.resize(1320, 860)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # ---- header: title + the experiment folder every tab works on
        header = QWidget()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 10, 16, 10)
        tv = QVBoxLayout()
        tv.setSpacing(0)
        t = QLabel("PTV Self-Calibration")
        t.setObjectName("appTitle")
        s = QLabel(f"Multi-camera calibration through glass and water  ·  v{__version__}")
        s.setObjectName("appSub")
        tv.addWidget(t)
        tv.addWidget(s)
        hl.addLayout(tv)
        hl.addSpacing(30)
        hl.addWidget(QLabel("Experiment folder"))
        self.exp = PathPicker("Folder for IdMat.dat, points.dat, the config and all results")
        self.exp.edit.setStyleSheet("color: #16222B;")
        self.exp.btn.setStyleSheet("color: #16222B;")
        self.exp.changed.connect(self._exp_changed)
        hl.addWidget(self.exp, 1)
        lay.addWidget(header)

        # ---- tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        get = self.exp_dir
        self.points = PointsTab(get)
        self.config = ConfigTab(get)
        self.calib = CalibrationTab(get, self.config)
        self.results = ResultsTab(get)
        for w, name in ((self.points, "Points"), (self.config, "Config"),
                        (self.calib, "Calibration"), (self.results, "Results")):
            self.tabs.addTab(w, name)
        lay.addWidget(self.tabs, 1)

        self.points.points_ready.connect(self._points_ready)
        self.config.saved.connect(self.calib.select_cfg)
        self.calib.edit_config.connect(self._edit_config)
        self.calib.finished.connect(self._calib_finished)
        self.results.open_results.connect(self._open_results)

        last = QSettings().value("exp_dir", "")
        if last and os.path.isdir(last):
            self.exp.set_path(last)
        else:
            self._exp_changed("")

    # ------------------------------------------------------------------
    def exp_dir(self) -> str:
        return self.exp.path()

    def _exp_changed(self, path: str):
        if path and not os.path.isdir(path):
            a = QMessageBox.question(self, "Create folder?", f"This folder does not exist:\n{path}\n\nCreate it?")
            if a == QMessageBox.Yes:
                try:
                    os.makedirs(path, exist_ok=True)
                except OSError as e:
                    QMessageBox.critical(self, "Create folder", f"Could not create the folder:\n{e}")
                    return
            else:
                return
        if path:
            QSettings().setValue("exp_dir", path)
        self.points.exp_dir_changed(path)
        self.config.exp_dir_changed(path)
        self.calib.exp_dir_changed(path)
        self.results.reload()

    def _points_ready(self, _path: str):
        self.config.run_check()
        self.calib.exp_dir_changed(self.exp_dir())

    def _edit_config(self, path: str):
        if path and os.path.normpath(path) != self.config.path:
            self.config.open_file(path)
        self.tabs.setCurrentWidget(self.config)

    def _open_results(self, exp: str, run_dir: str):
        """'Open results…' in the Results tab: switch the whole app to that experiment."""
        self.results.select_run(run_dir)
        if os.path.normpath(exp) != os.path.normpath(self.exp_dir() or ""):
            self.exp.set_path(exp)              # reloads every tab, Results included
        else:
            self.results.reload()

    def _calib_finished(self, _path: str, ok: bool):
        self.results.select_run(self.exp_dir())     # show the run that just finished
        self.results.reload()
        if ok:
            self.tabs.setCurrentWidget(self.results)

    def closeEvent(self, e):
        if self.points.runner.running() or self.calib.runner.running():
            if QMessageBox.question(self, "Quit", "A run is still in progress. Stop it and quit?") != QMessageBox.Yes:
                e.ignore()
                return
            self.points.runner.stop()
            self.calib.runner.stop()
        if self.config.dirty:
            if QMessageBox.question(self, "Quit", "The config has unsaved changes. Quit without saving?") \
                    != QMessageBox.Yes:
                e.ignore()
                return
        self.points._save_settings()
        e.accept()
