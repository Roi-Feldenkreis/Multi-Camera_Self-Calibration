"""Results tab: the bottom line of the last run and the figures the pipeline saved."""
from __future__ import annotations

import os
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QMessageBox, QPushButton, QSplitter, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from . import theme
from .results_parse import FIGURES, parse_log
from .history import RUNS_DIR, latest_in_folder, list_runs
from .compare import CompareDialog
from .rig3d import Rig3DPanel
from .tab_calibration import LOG_NAME
from .widgets import ImageView, card, label, open_path


class Tile(QFrame):
    def __init__(self, caption: str):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.cap = label(caption, "muted")
        self.cap.setWordWrap(False)
        self.val = QLabel("–")
        self.val.setStyleSheet("font-size: 19pt; font-weight: 600;")
        self.sub = label("", "help")
        lay.addWidget(self.cap)
        lay.addWidget(self.val)
        lay.addWidget(self.sub)

    def set(self, value: str, sub: str = "", color: str = theme.INK):
        self.val.setText(value)
        self.val.setStyleSheet(f"font-size: 19pt; font-weight: 600; color: {color};")
        self.sub.setText(sub)


class ResultsTab(QWidget):
    open_results = Signal(str, str)        # experiment folder, run folder to select ('' = latest)

    def __init__(self, get_exp_dir, parent=None):
        super().__init__(parent)
        self.get_exp_dir = get_exp_dir
        self._figs: list[tuple[str, str]] = []
        self._want_3d = False          # keep the 3D view selected across reloads
        self._runs = []                # [latest in the folder] + saved runs, newest first
        self._pending_run = ""         # run folder to select at the next reload
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)

        self.banner = QLabel("No results yet")
        self.banner.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.banner_sub = QLabel("")
        head = card()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(16, 12, 16, 12)
        v = QVBoxLayout()
        v.setSpacing(2)
        v.addWidget(self.banner)
        v.addWidget(self.banner_sub)
        rr = QHBoxLayout()
        rr.setContentsMargins(0, 6, 0, 0)
        rr.addWidget(QLabel("Run"))
        self.run_box = QComboBox()
        self.run_box.setMinimumWidth(420)
        self.run_box.setToolTip("The latest run in the experiment folder, or any saved run from runs\\")
        self.run_box.currentIndexChanged.connect(self._run_changed)
        rr.addWidget(self.run_box, 1)
        v.addLayout(rr)
        hl.addLayout(v, 1)
        bv = QGridLayout()
        bv.setSpacing(6)
        buttons = (("Open results…", self._open_results), ("Compare runs…", self._compare),
                   ("Open folder", self._open_folder), ("Open log", self._open_log))
        for k, (text, slot) in enumerate(buttons):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bv.addWidget(b, k // 2, k % 2)
            if text == "Compare runs…":
                self.compare_btn = b
        hl.addLayout(bv)
        self._head = head
        lay.addWidget(head)

        tiles = QGridLayout()
        tiles.setSpacing(10)
        self.t_reproj = Tile("Reprojection error")
        self.t_misfit = Tile("Camera-distance misfit")
        self.t_iter = Tile("Returned solution")
        self.t_los = Tile("Camera-glass line of sight")
        self.t_time = Tile("Runtime")
        for i, t in enumerate((self.t_reproj, self.t_misfit, self.t_iter, self.t_los, self.t_time)):
            tiles.addWidget(t, 0, i)
        lay.addLayout(tiles)

        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 6, 8, 0)
        ll.addWidget(label("Line of sight to the glass, per camera (mm)", "h2"))
        self.los_table = QTableWidget(0, 4)
        self.los_table.setHorizontalHeaderLabels(["Camera", "Measured", "Recovered", "Difference"])
        self.los_table.verticalHeader().setVisible(False)
        self.los_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.los_table.setSelectionMode(QTableWidget.NoSelection)
        self.los_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.los_table.setAlternatingRowColors(True)
        ll.addWidget(self.los_table)
        self.notes = label("", "muted")
        ll.addWidget(self.notes)
        ll.addStretch(1)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 6, 0, 0)
        self.fig_bar = QHBoxLayout()
        self.fig_bar.setSpacing(0)
        self._fig_group = QButtonGroup(self)
        self._fig_group.idClicked.connect(self._show_fig)
        rl.addLayout(self.fig_bar)
        self.view = ImageView()
        self.rig = Rig3DPanel()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.rig)
        rl.addWidget(self.stack, 1)
        self.fig_hint = label("Scroll to zoom, drag to pan, double-click to fit.", "help")
        rl.addWidget(self.fig_hint)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 820])

    # ------------------------------------------------------------------
    def _source(self) -> str:
        """Folder of the run being shown."""
        i = self.run_box.currentIndex()
        if 0 <= i < len(self._runs):
            return self._runs[i].path
        return self.get_exp_dir() or ""

    def _open_log(self):
        p = os.path.join(self._source(), LOG_NAME)
        if os.path.isfile(p):
            open_path(p)

    def _open_folder(self):
        if self._source():
            open_path(self._source())

    def _open_results(self):
        start = self.get_exp_dir() or os.path.expanduser("~")
        p = QFileDialog.getExistingDirectory(self, "Open the results of an experiment, or one saved run", start)
        if not p:
            return
        p = os.path.normpath(p)
        parent = os.path.dirname(p)
        if os.path.basename(parent).lower() == RUNS_DIR:          # picked runs\<date>\ itself
            self.open_results.emit(os.path.dirname(parent), p)
        elif os.path.basename(p).lower() == RUNS_DIR:             # picked the runs\ folder
            self.open_results.emit(parent, "")
        else:
            self.open_results.emit(p, "")

    def select_run(self, run_dir: str):
        self._pending_run = os.path.normpath(run_dir) if run_dir else ""

    def _compare(self):
        if len(self._runs) < 2:
            QMessageBox.information(self, "Compare runs", "This experiment has only one run so far. "
                                    "Each calibration you run from the app is saved, so the next one can be compared.")
            return
        cur = max(self.run_box.currentIndex(), 0)
        other = 1 if cur == 0 else 0
        if cur == 0 and len(self._runs) > 2 and self._same_run(0, 1):
            other = 2                     # the latest folder and the newest saved run are the same run
        CompareDialog(self._runs, other, cur, self).exec()

    def _same_run(self, i: int, j: int) -> bool:
        a, b = self._runs[i], self._runs[j]
        return abs(a.created - b.created) < 5 or (a.summary and a.summary == b.summary)

    def _run_changed(self, *_):
        if not getattr(self, "_filling", False):
            self._render()

    def _set_banner(self, text: str, sub: str, color: str):
        self.banner.setText(text)
        self.banner.setStyleSheet(f"font-size: 15pt; font-weight: 600; color: {color};")
        self.banner_sub.setText(sub)
        self.banner_sub.setStyleSheet(f"color: {theme.SLATE};")
        self._head.setStyleSheet(f"QFrame#card {{ border-left: 6px solid {color}; }}")

    def reload(self, *_):
        """Re-read the run list of the experiment folder and show the selected run."""
        exp = self.get_exp_dir()
        keep = self._pending_run or (self._runs[self.run_box.currentIndex()].path
                                     if 0 <= self.run_box.currentIndex() < len(self._runs) else "")
        self._pending_run = ""
        latest = latest_in_folder(exp)
        self._runs = ([latest] if latest else []) + list_runs(exp)
        self._filling = True
        self.run_box.clear()
        for r in self._runs:
            if r.is_latest_folder:
                self.run_box.addItem("Latest, in the experiment folder" + (f":  {r.label()}" if r.summary else ""))
            else:
                same = latest is not None and latest.summary and abs(r.created - latest.created) < 5
                self.run_box.addItem("Saved run:  " + r.label() + ("   (same run as the latest)" if same else ""))
        idx = next((k for k, r in enumerate(self._runs) if os.path.normpath(r.path) == os.path.normpath(keep)), 0)
        if keep and os.path.normpath(keep) == os.path.normpath(exp or ""):
            idx = 0
        self.run_box.setCurrentIndex(idx if self._runs else -1)
        self.run_box.setEnabled(len(self._runs) > 1)
        self.compare_btn.setEnabled(len(self._runs) > 1)
        self._filling = False
        self._render()

    def _render(self):
        exp = self._source()
        saved = 0 <= self.run_box.currentIndex() < len(self._runs) and \
            not self._runs[self.run_box.currentIndex()].is_latest_folder
        log = os.path.join(exp, LOG_NAME) if exp else ""
        s = {}
        when = ""
        if log and os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                s = parse_log(f.read())
            when = time.strftime("%d %b %Y, %H:%M", time.localtime(os.path.getmtime(log)))

        for t in (self.t_reproj, self.t_misfit, self.t_iter, self.t_los, self.t_time):
            t.set("–")
        self.los_table.setRowCount(0)
        self.notes.setText("")

        if not s:
            has_fig = bool(exp) and any(os.path.isfile(os.path.join(exp, f)) for f, _ in FIGURES)
            self._set_banner("No results yet",
                             ("The figures below are from an earlier run made outside this app; "
                              "run the calibration here to get the summary." if has_fig else
                              "Run a calibration to see its summary and figures here.")
                             if exp else "Choose an experiment folder at the top of the window.", theme.SLATE)
        elif s.get("error"):
            self._set_banner("The run stopped with an error", s["error"], theme.FAIL)
        elif not s.get("finished"):
            self._set_banner("The last run did not finish", f"Log from {when}", theme.LED)
        elif s.get("verdict") == "CONVERGED":
            self._set_banner("Converged: calibration usable", f"Run finished {when}", theme.PASS)
        elif s.get("verdict") == "NOT CONVERGED":
            self._set_banner("Not converged: calibration unreliable, run again", f"Run finished {when}", theme.FAIL)
        elif s.get("selfcal_rad"):
            self._set_banner("In-air run finished: lens distortion estimated",
                             f"{when}. Saved as <basename>N.selfcal.rad for the water run's "
                             f"Lens-Distortion-From.", theme.PASS)
        else:
            self._set_banner("Run finished", f"{when}. The pipeline printed no verdict.", theme.WATER_DARK)
        if saved and s:
            self.banner_sub.setText(self.banner_sub.text() + "  ·  saved run, viewed from runs\\"
                                    + os.path.basename(exp))

        if s:
            r = s.get("reproj_px")
            if r is not None:
                self.t_reproj.set(f"{r:.3f} px", "RMS per axis" + (
                    f"; mean {s['reproj_mean_px']:.2f}, std {s['reproj_std_px']:.2f}" if "reproj_mean_px" in s else ""),
                    theme.PASS if r < 0.5 else theme.INK)
            elif "reproj_mean_px" in s:
                self.t_reproj.set(f"{s['reproj_mean_px']:.2f} px", f"mean; std {s['reproj_std_px']:.2f}")
            m = s.get("misfit_mm")
            if m is not None:
                self.t_misfit.set(f"{m:.2f} mm", "recovered vs hand-measured distances")
            if "best_iter" in s:
                pol = {"accepted": "polish accepted", "rejected": "polish rejected", "ran": "polish ran"}.get(s.get("polish"), "no polish")
                self.t_iter.set(f"Iteration {s['best_iter']}",
                                (f"of {s['iterations']} run; " if "iterations" in s else "") + pol)
            if s.get("los"):
                worst = max(abs(d) for *_, d in s["los"])
                ok = s.get("los_ok")
                self.t_los.set("OK" if ok else ("Fail" if ok is False else "–"), f"largest difference {worst:.1f} mm",
                               theme.PASS if ok else theme.FAIL)
                for cam, meas, rec, diff in s["los"]:
                    row = self.los_table.rowCount()
                    self.los_table.insertRow(row)
                    for c, txt in enumerate((str(cam), f"{meas:.1f}", f"{rec:.1f}", f"{diff:+.1f}")):
                        it = QTableWidgetItem(txt)
                        it.setTextAlignment(Qt.AlignCenter)
                        self.los_table.setItem(row, c, it)
            if "runtime_s" in s:
                t = s["runtime_s"]
                self.t_time.set(f"{int(t // 60)} min {int(t % 60)} s" if t >= 60 else f"{t:.0f} s")
            notes = []
            if "gt_camera_rms_mm" in s:
                notes.append(f"Ground-truth diagnostic: camera positions agree to {s['gt_camera_rms_mm']:.3f} mm RMS "
                             f"after a similarity fit. The solver never uses the ground truth.")
            if "intrinsics" in s:
                notes.append("Estimated intrinsics: " + s["intrinsics"])
            self.notes.setText("\n\n".join(notes))

        self._load_figures(exp)

    def _load_figures(self, exp: str):
        while self.fig_bar.count():
            w = self.fig_bar.takeAt(0).widget()
            if w:
                self._fig_group.removeButton(w)
                w.hide()                  # not shown while waiting to be deleted
                w.deleteLater()
        self._figs = [(os.path.join(exp, f), title) for f, title in FIGURES
                      if exp and os.path.isfile(os.path.join(exp, f))]
        for i, (_, title) in enumerate(self._figs):
            b = QPushButton(title)
            b.setObjectName("seg")
            b.setCheckable(True)
            self._fig_group.addButton(b, i)
            self.fig_bar.addWidget(b)
        b = QPushButton("3D view")
        b.setObjectName("seg")
        b.setCheckable(True)
        b.setToolTip("The calibrated rig in 3D: cameras, view cones, glass, origin axes and particles")
        self._fig_group.addButton(b, len(self._figs))
        self.fig_bar.addWidget(b)
        self.fig_bar.addStretch(1)
        self.rig.load(exp)
        start = len(self._figs) if (self._want_3d or not self._figs) else 0
        self._fig_group.button(start).setChecked(True)
        self._show_fig(start)

    def _show_fig(self, i: int):
        if i == len(self._figs):
            self._want_3d = True
            self.stack.setCurrentWidget(self.rig)
            self.fig_hint.setText("Drag to rotate · right-drag or Shift+drag to pan · scroll to zoom · "
                                  "double-click to reset · hover a camera for its numbers")
            return
        self._want_3d = False
        self.stack.setCurrentWidget(self.view)
        self.fig_hint.setText("Scroll to zoom, drag to pan, double-click to fit.")
        if 0 <= i < len(self._figs):
            self.view.set_image_file(self._figs[i][0])

    def showEvent(self, e):
        super().showEvent(e)
        self.view.fit()
