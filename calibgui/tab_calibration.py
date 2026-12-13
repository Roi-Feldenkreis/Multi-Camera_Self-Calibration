"""Calibration tab: run GoCal_derefract on the experiment folder."""
from __future__ import annotations

import glob
import os
import time

from PySide6.QtCore import QSettings, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QSplitter, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from . import cfg_schema as S
from .cfg_doc import CfgDoc
from .results_parse import progress as parse_progress
from .history import save_run
from .tab_config import CFG_NAME
from .widgets import APP_ROOT, FROZEN, CheckList, LogView, ProcessRunner, label

LOG_NAME = "calibration_log.txt"


def find_pipeline_root() -> str:
    """Folder that holds GoCal_derefract.py (only needed when running from source)."""
    if FROZEN:
        return ""
    for cand in (APP_ROOT, QSettings().value("pipeline_root", "") or ""):
        if cand and os.path.isfile(os.path.join(cand, "GoCal_derefract.py")):
            return cand
    return ""


class CalibrationTab(QWidget):
    finished = Signal(str, bool)             # experiment folder, success
    edit_config = Signal(str)

    def __init__(self, get_exp_dir, config_tab, parent=None):
        super().__init__(parent)
        self.get_exp_dir = get_exp_dir
        self.config_tab = config_tab
        self.runner = ProcessRunner(self)
        self.runner.output.connect(self._on_output)
        self.runner.finished.connect(self._on_finished)
        self._t0 = 0.0
        self._max_iter = None
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 8, 0)

        gb = QGroupBox("Run")
        g = QVBoxLayout(gb)
        row = QHBoxLayout()
        row.addWidget(QLabel("Config file"))
        self.cfg_box = QComboBox()
        self.cfg_box.currentIndexChanged.connect(self.refresh_check)
        row.addWidget(self.cfg_box, 1)
        b = QPushButton("Edit")
        b.clicked.connect(lambda: self.edit_config.emit(self.cfg_path()))
        row.addWidget(b)
        g.addLayout(row)
        g.addWidget(label("Results are written into the experiment folder, next to IdMat.dat and points.dat. "
                          "Files from an earlier run are replaced.", "help"))
        if not FROZEN:
            row = QHBoxLayout()
            self.root_label = label("", "help")
            rb = QPushButton("Locate pipeline…")
            rb.clicked.connect(self._locate)
            row.addWidget(self.root_label, 1)
            row.addWidget(rb)
            g.addLayout(row)
            self._show_root()
        row = QHBoxLayout()
        self.run_btn = QPushButton("Run calibration")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        row.addWidget(self.run_btn)
        row.addWidget(self.stop_btn)
        row.addStretch(1)
        g.addLayout(row)
        self.phase = QLabel("Not started")
        self.phase.setObjectName("h2")
        g.addWidget(self.phase)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        g.addWidget(self.progress)
        self.elapsed = label("", "muted")
        g.addWidget(self.elapsed)
        ll.addWidget(gb)

        gb = QGroupBox("Check before running")
        g = QVBoxLayout(gb)
        self.checks = CheckList()
        g.addWidget(self.checks)
        rb = QPushButton("Check again")
        rb.clicked.connect(self.refresh_check)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(rb)
        g.addLayout(row)
        ll.addWidget(gb, 1)

        self.log = LogView()
        self.log.setPlaceholderText("The calibration log appears here while it runs.")
        split.addWidget(left)
        split.addWidget(self.log)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([480, 780])

    # ------------------------------------------------------------- helpers
    def _show_root(self):
        r = find_pipeline_root()
        self.root_label.setText(f"Pipeline code: {r}" if r else
                                "Pipeline code not found. Locate the folder that holds GoCal_derefract.py.")

    def _locate(self):
        p = QFileDialog.getExistingDirectory(self, "Folder that holds GoCal_derefract.py", APP_ROOT)
        if p:
            if not os.path.isfile(os.path.join(p, "GoCal_derefract.py")):
                QMessageBox.warning(self, "Pipeline", "GoCal_derefract.py is not in that folder.")
                return
            QSettings().setValue("pipeline_root", os.path.normpath(p))
            self._show_root()

    def cfg_path(self) -> str:
        return self.cfg_box.currentData() or ""

    def exp_dir_changed(self, path: str):
        cur = self.cfg_path()
        self.cfg_box.blockSignals(True)
        self.cfg_box.clear()
        if path and os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.cfg")),
                           key=lambda p: (os.path.basename(p).lower() != CFG_NAME, p.lower()))
            for f in files:
                self.cfg_box.addItem(os.path.basename(f), f)
        i = self.cfg_box.findData(cur)
        if i >= 0:
            self.cfg_box.setCurrentIndex(i)
        self.cfg_box.blockSignals(False)
        self.refresh_check()

    def select_cfg(self, path: str):
        self.exp_dir_changed(self.get_exp_dir())
        i = self.cfg_box.findData(os.path.normpath(path))
        if i >= 0:
            self.cfg_box.setCurrentIndex(i)

    def refresh_check(self, *_):
        exp, cfg = self.get_exp_dir(), self.cfg_path()
        if not exp:
            self.checks.show_results([(S.ERROR, "Choose the experiment folder at the top of the window.")])
            return False
        if not cfg:
            self.checks.show_results([(S.ERROR, "No config file in the experiment folder. "
                                                "Create one in the Config tab and save it there.")])
            return False
        try:
            doc = CfgDoc.from_file(cfg)
        except OSError as e:
            self.checks.show_results([(S.ERROR, f"Cannot read the config: {e}")])
            return False
        res = S.check(doc, exp)
        self.checks.show_results(res)
        try:
            self._max_iter = int(doc.get("Calibration", "Global-Iteration-Max", "5")) \
                if (doc.get("Calibration", "Do-Global-Iterations", "0").strip() in ("1", "true", "yes", "on")) else 1
        except ValueError:
            self._max_iter = None
        return not any(lv == S.ERROR for lv, _ in res)

    def showEvent(self, e):
        super().showEvent(e)
        self.exp_dir_changed(self.get_exp_dir())

    # ------------------------------------------------------------------ run
    def _run(self):
        if self.config_tab.dirty and self.config_tab.path == self.cfg_path():
            a = QMessageBox.question(self, "Unsaved config",
                                     "The config has unsaved changes in the Config tab. Save them before running?",
                                     QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if a == QMessageBox.Cancel:
                return
            if a == QMessageBox.Yes and not self.config_tab.save():
                return
        if not self.refresh_check():
            QMessageBox.warning(self, "Cannot run", "Fix the problems marked ✖ in the check list first.")
            return
        root = find_pipeline_root()
        if not FROZEN and not root:
            QMessageBox.warning(self, "Pipeline", "Locate the folder that holds GoCal_derefract.py first.")
            return
        exp = self.get_exp_dir()
        self.log.clear()
        self.progress.setValue(0)
        self.phase.setText("Starting…")
        self.phase.setStyleSheet("")
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._t0 = time.time()
        self._clock.start()
        self._tick()
        self.runner.start("pipeline", {
            "log": os.path.join(exp, LOG_NAME),
            "exp_dir": exp,
            "cfg": self.cfg_path(),
            "pipeline_root": root,
        })

    def _stop(self):
        if QMessageBox.question(self, "Stop calibration",
                                "Stop the running calibration? Its partial results are not usable.") == QMessageBox.Yes:
            self.runner.stop()

    def _tick(self):
        s = int(time.time() - self._t0)
        self.elapsed.setText(f"Elapsed {s // 60}:{s % 60:02d}")

    def _on_output(self, text: str):
        self.log.append_text(text)
        phase, frac = parse_progress(self.runner.text, self._max_iter)
        self.phase.setText(phase)
        if frac is not None:
            self.progress.setValue(max(self.progress.value(), int(1000 * frac)))

    def _on_finished(self, code: int, stopped: bool):
        from . import theme
        self._clock.stop()
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        ok = code == 0 and not stopped and "TOTAL RUNTIME" in self.runner.text
        if stopped:
            self.phase.setText("Stopped")
        elif ok:
            self.progress.setValue(1000)
            self.phase.setText("Finished. See the Results tab.")
            self.phase.setStyleSheet(f"color: {theme.PASS};")
        else:
            self.phase.setText("The run stopped with an error. See the end of the log.")
            self.phase.setStyleSheet(f"color: {theme.FAIL};")
        if not stopped:
            try:                               # keep every finished run in runs\<date>\
                save_run(self.get_exp_dir(), self.cfg_path(), self._t0)
            except OSError as e:
                self.log.append_text(f"\n[CalibGUI] The run could not be saved to the history: {e}\n")
            self.finished.emit(self.get_exp_dir(), ok)
