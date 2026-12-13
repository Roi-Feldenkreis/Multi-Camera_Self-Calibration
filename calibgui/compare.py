"""Side-by-side comparison of two calibration runs from the history."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import theme
from .cfg_doc import CfgDoc
from .history import RunInfo
from .rig3d import SceneError, load_scene


def _cfg_values(folder: str, cfg_name: str) -> dict[tuple[str, str], str]:
    path = os.path.join(folder, cfg_name) if cfg_name else ""
    if not path or not os.path.isfile(path):
        cands = [f for f in os.listdir(folder) if f.lower().endswith(".cfg")]
        if not cands:
            return {}
        path = os.path.join(folder, cands[0])
    doc = CfgDoc.from_file(path)
    out = {}
    for sec in doc.sections():
        for k in doc.keys(sec):
            out[(sec, k.lower())] = (k, (doc.get(sec, k) or "").strip())
    return out


def _scene_rows(folder: str) -> dict:
    try:
        s = load_scene(folder)
    except SceneError:
        return {}
    rows = {}
    for cam in s.cameras:
        rows[cam.cid] = (float(cam.C[2] - s.z_top), cam.tilt_deg(), cam.c)
    return rows


class CompareDialog(QDialog):
    # (label, key, unit, decimals, lower is better)
    METRICS = [
        ("Reprojection error, RMS per axis", "reproj_px", "px", 3, True),
        ("Reprojection error, mean", "reproj_mean_px", "px", 2, True),
        ("Reprojection error, std", "reproj_std_px", "px", 2, True),
        ("Camera-distance misfit", "misfit_mm", "mm", 2, True),
        ("Ground-truth camera RMS", "gt_camera_rms_mm", "mm", 3, True),
        ("Iterations run", "iterations", "", 0, None),
        ("Returned iteration", "best_iter", "", 0, None),
        ("Runtime", "runtime_s", "s", 0, True),
    ]

    def __init__(self, runs: list[RunInfo], a: int = 0, b: int = 1, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare calibration runs")
        self.resize(980, 720)
        self.runs = runs
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        grid = QGridLayout()
        self.box_a, self.box_b = QComboBox(), QComboBox()
        for box in (self.box_a, self.box_b):
            for r in runs:
                box.addItem(("Experiment folder (latest): " if r.is_latest_folder else "") + r.label())
        self.box_a.setCurrentIndex(min(a, len(runs) - 1))
        self.box_b.setCurrentIndex(min(b, len(runs) - 1))
        grid.addWidget(QLabel("Run A"), 0, 0)
        grid.addWidget(self.box_a, 0, 1)
        grid.addWidget(QLabel("Run B"), 1, 0)
        grid.addWidget(self.box_b, 1, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["", "Run A", "Run B", "B − A"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.ContiguousSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        lay.addWidget(self.table, 1)
        note = QLabel("Green marks the better value where lower is better. Camera height and tilt are measured "
                      "against the glass, so they compare directly between runs.")
        note.setObjectName("help")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        cp = QPushButton("Copy table")
        cp.setToolTip("Tab-separated, pastes into Excel or a thesis table")
        cp.clicked.connect(self._copy)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(cp)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        self.box_a.currentIndexChanged.connect(self._fill)
        self.box_b.currentIndexChanged.connect(self._fill)
        self._fill()

    # ------------------------------------------------------------------
    def _section(self, title: str):
        r = self.table.rowCount()
        self.table.insertRow(r)
        it = QTableWidgetItem(title)
        f = QFont(self.font())
        f.setBold(True)
        it.setFont(f)
        it.setForeground(QColor(theme.WATER_DARK))
        it.setBackground(QColor(theme.WATER_TINT))
        self.table.setItem(r, 0, it)
        self.table.setSpan(r, 0, 1, 4)

    def _row(self, name, va, vb, diff="", better: str | None = None, highlight=False):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, txt in enumerate((name, va, vb, diff)):
            it = QTableWidgetItem(txt)
            if c:
                it.setTextAlignment(Qt.AlignCenter)
            if highlight and c:
                it.setBackground(QColor("#FFF4DA"))
            if better and ((better == "a" and c == 1) or (better == "b" and c == 2)):
                it.setForeground(QColor(theme.PASS))
                f = QFont(self.font())
                f.setBold(True)
                it.setFont(f)
            self.table.setItem(r, c, it)

    def _fill(self, *_):
        A = self.runs[self.box_a.currentIndex()]
        B = self.runs[self.box_b.currentIndex()]
        sa, sb = A.summary or {}, B.summary or {}
        self.table.setRowCount(0)

        self._section("Result")
        verdict = lambda s: s.get("verdict") or ("error" if s.get("error") else
                                                 ("finished" if s.get("finished") else "did not finish"))
        self._row("Verdict", verdict(sa), verdict(sb))
        for name, key, unit, dec, lower in self.METRICS:
            a, b = sa.get(key), sb.get(key)
            if a is None and b is None:
                continue
            fmt = lambda v: "–" if v is None else (f"{v:.{dec}f}" + (f" {unit}" if unit else ""))
            diff, better = "", None
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff = f"{(b - a) + 0.0:+.{dec}f}".replace("-0.", "+0.") if abs(b - a) < 0.5 * 10 ** (-dec) else f"{b - a:+.{dec}f}"
                if lower is not None and abs(b - a) > 0.5 * 10 ** (-dec):
                    better = "b" if (b < a) == lower else "a"
            self._row(name, fmt(a), fmt(b), diff, better)
        pol = {"accepted": "accepted", "rejected": "rejected", "ran": "ran"}
        self._row("Polish pass", pol.get(sa.get("polish"), "–"), pol.get(sb.get("polish"), "–"))
        lo = lambda s: "–" if s.get("los_ok") is None else ("OK" if s["los_ok"] else "Fail")
        self._row("Line-of-sight check", lo(sa), lo(sb))

        la = {c: d for c, _, _, d in sa.get("los", [])}
        lb = {c: d for c, _, _, d in sb.get("los", [])}
        ca, cb = _scene_rows(A.path), _scene_rows(B.path)
        cams = sorted(set(la) | set(lb) | set(ca) | set(cb))
        if cams:
            self._section("Cameras")
            for cid in cams:
                if cid in la or cid in lb:
                    a, b = la.get(cid), lb.get(cid)
                    better = None
                    if a is not None and b is not None and abs(abs(b) - abs(a)) > 0.05:
                        better = "b" if abs(b) < abs(a) else "a"
                    self._row(f"Cam {cid}: line of sight, recovered − measured",
                              "–" if a is None else f"{a:+.1f} mm", "–" if b is None else f"{b:+.1f} mm",
                              "" if a is None or b is None else f"{b - a:+.1f}", better)
                for k, (name, unit, dec) in enumerate((("height above glass", "mm", 1), ("tilt from vertical", "°", 2),
                                                       ("focal length", "px", 1))):
                    a = ca.get(cid, (None,) * 3)[k]
                    b = cb.get(cid, (None,) * 3)[k]
                    if a is None and b is None:
                        continue
                    self._row(f"Cam {cid}: {name}", "–" if a is None else f"{a:.{dec}f} {unit}",
                              "–" if b is None else f"{b:.{dec}f} {unit}",
                              "" if a is None or b is None else (f"{0:+.{dec}f}" if abs(b - a) < 0.5 * 10 ** (-dec) else f"{b - a:+.{dec}f}"))

        self._section("Config differences")
        ga, gb = _cfg_values(A.path, A.cfg), _cfg_values(B.path, B.cfg)
        diffs = 0
        for key in sorted(set(ga) | set(gb)):
            va, vb = ga.get(key, (None, "")), gb.get(key, (None, ""))
            if va[1] != vb[1]:
                name = va[0] or vb[0]
                self._row(f"[{key[0]}] {name}", va[1] or "not set", vb[1] or "not set", "", highlight=True)
                diffs += 1
        if not diffs:
            self._row("No differences", "", "")
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    def _copy(self):
        lines = ["\t".join(["", "Run A", "Run B", "B - A"])]
        for r in range(self.table.rowCount()):
            cells = [(self.table.item(r, c).text() if self.table.item(r, c) else "") for c in range(4)]
            lines.append("\t".join(cells).replace("−", "-"))
        QGuiApplication.clipboard().setText("\n".join(lines))
