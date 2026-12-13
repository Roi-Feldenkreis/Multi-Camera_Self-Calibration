"""Points tab: find the LED in every frame and write IdMat.dat / points.dat / Res.dat."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QSlider, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import theme
from .im2points_real import DetectionConfig, background_model, detect, list_frames, read_image
from .widgets import ImageView, LogView, PathPicker, ProcessRunner, label, open_path

IMG_EXT = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg", ".pgm")
_BG_NAME = re.compile(r"(bg|back)", re.I)
_LAST_INT = re.compile(r"(\d+)(?!.*\d)")

REASON_TEXT = {
    "ok": "LED found",
    "no_peak": "No LED: nothing rises above the minimum peak",
    "below_ksigma": "No LED: the brightest spot is within the background noise",
    "multi_blob": "Rejected: more than one bright blob (reflection?)",
    "too_small": "Rejected: blob smaller than the minimum area",
    "too_large": "Rejected: blob larger than the maximum area",
    "eccentric": "Rejected: blob is elongated (motion blur?)",
    "fit_failed": "Rejected: sub-pixel fit failed",
}


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def image_glob(folder: str):
    """-> (glob pattern for the dominant image extension, file count)."""
    counts: dict[str, int] = {}
    try:
        for f in os.listdir(folder):
            e = os.path.splitext(f)[1].lower()
            if e in IMG_EXT:
                counts[e] = counts.get(e, 0) + 1
    except OSError:
        return "", 0
    if not counts:
        return "", 0
    ext = max(counts, key=counts.get)
    # match the extension case-insensitively through a character class
    pat = "*" + "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else c for c in ext)
    return os.path.join(folder, pat), counts[ext]


def to_qimage(img: np.ndarray) -> QImage:
    """Contrast-stretched 8-bit RGB QImage from a float grey image."""
    lo = float(np.percentile(img, 1.0))
    hi = max(float(img.max()), lo + 1.0)
    g = np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(np.dstack([g, g, g]))
    h, w = g.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class PointsTab(QWidget):
    points_ready = Signal(str)            # experiment folder with fresh IdMat/points/Res

    def __init__(self, get_exp_dir, parent=None):
        super().__init__(parent)
        self.get_exp_dir = get_exp_dir
        self.runner = ProcessRunner(self)
        self.runner.output.connect(self._on_output)
        self.runner.finished.connect(self._on_finished)
        self._bg_cache: dict = {}
        self._frames_cache: dict = {}
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._update_preview)
        self._build()
        self._load_settings()

    # ------------------------------------------------------------------ UI
    def _build(self):
        split = QSplitter(Qt.Horizontal)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.addWidget(split)

        # ---------------- left: setup
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 8, 0)

        gb = QGroupBox("Images")
        g = QVBoxLayout(gb)
        g.addWidget(label("Folder that holds one sub-folder per camera", "help"))
        self.img_dir = PathPicker("e.g. D:\\exp1\\images")
        self.img_dir.changed.connect(self._scan)
        g.addWidget(self.img_dir)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Camera", "Image folder", "Images", "Background folder (optional)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        g.addWidget(self.table)
        row = QHBoxLayout()
        for text, slot in (("Add camera…", self._add_cam), ("Remove", self._remove_cam),
                           ("Move up", lambda: self._move(-1)), ("Move down", lambda: self._move(1)),
                           ("Set background…", self._set_bg), ("Clear background", self._clear_bg)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        g.addLayout(row)
        g.addWidget(label("Row order is the camera order of the calibration: row 1 is camera 1 in IdMat.dat, "
                          "points.dat and the config.", "help"))
        ll.addWidget(gb)

        gb = QGroupBox("Detection settings")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(14)
        d = DetectionConfig()
        self.w: dict = {}

        def dspin(v, lo, hi, step, dec=2):
            s = QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(dec); s.setValue(v)
            return s

        def ispin(v, lo, hi):
            s = QSpinBox(); s.setRange(lo, hi); s.setValue(v)
            return s

        self.w["min_peak"] = dspin(d.min_peak, 0, 65535, 5, 1)
        self.w["k_sigma"] = dspin(d.k_sigma, 0, 100, 0.5, 1)
        self.w["thr_frac"] = dspin(d.thr_frac, 0.05, 0.99, 0.05)
        self.w["min_area"] = ispin(d.min_area, 1, 100000)
        self.w["max_area"] = ispin(d.max_area, 1, 1000000)
        self.w["max_ecc"] = dspin(d.max_ecc, 0, 1, 0.05)
        self.w["win_half"] = ispin(d.win_half, 2, 100)
        self.w["subpix"] = QComboBox(); self.w["subpix"].addItems(["gauss", "centroid"])
        self.w["one_based"] = QComboBox()
        self.w["one_based"].addItems(["1-based (MATLAB)", "0-based (NumPy / OpenCV)"])
        self.w["workers"] = ispin(4, 1, 32)
        rows = [("Minimum peak (grey levels)", "min_peak", "LED brightness above the background"),
                ("Noise factor (k·σ)", "k_sigma", "Peak must exceed k × background noise"),
                ("Blob threshold (fraction of peak)", "thr_frac", "Pixels above this fraction form the blob"),
                ("Minimum blob area (px)", "min_area", ""),
                ("Maximum blob area (px)", "max_area", "About 4× the LED area"),
                ("Maximum eccentricity", "max_ecc", "0 = round, 1 = line"),
                ("Fit window half-size (px)", "win_half", ""),
                ("Sub-pixel method", "subpix", ""),
                ("Pixel origin", "one_based", "Must match what the calibration expects"),
                ("Parallel cameras", "workers", "")]
        for i, (text, key, tip) in enumerate(rows):
            r, c = divmod(i, 2)
            lb = QLabel(text)
            lb.setToolTip(tip)
            self.w[key].setToolTip(tip)
            grid.addWidget(lb, r, 2 * c)
            grid.addWidget(self.w[key], r, 2 * c + 1)
            sig = getattr(self.w[key], "valueChanged", None) or self.w[key].currentIndexChanged
            sig.connect(lambda *_: self._preview_timer.start())
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        ll.addWidget(gb)

        gb = QGroupBox("Output")
        g = QVBoxLayout(gb)
        self.out_label = label("", "muted")
        g.addWidget(self.out_label)
        g.addWidget(label("IdMat.dat, points.dat and Res.dat are written into the experiment folder chosen at the "
                          "top of the window. The folder is created if it does not exist.", "help"))
        ll.addWidget(gb)

        row = QHBoxLayout()
        self.run_btn = QPushButton("Find points")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.runner.stop)
        self.status = label("", "muted")
        row.addWidget(self.run_btn)
        row.addWidget(self.stop_btn)
        row.addWidget(self.status, 1)
        ll.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        ll.addWidget(self.progress)
        ll.addStretch(1)

        # ---------------- right: preview / log / checks
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        self.stack = QStackedWidget()
        self._seg = QButtonGroup(self)
        for i, name in enumerate(("Preview", "Log", "Checks")):
            b = QPushButton(name)
            b.setObjectName("seg")
            b.setCheckable(True)
            self._seg.addButton(b, i)
            seg.addWidget(b)
        seg.addStretch(1)
        self._seg.idClicked.connect(self.stack.setCurrentIndex)
        self._seg.button(0).setChecked(True)
        rl.addLayout(seg)
        rl.addWidget(self.stack, 1)

        # preview page
        pv = QWidget()
        pl = QVBoxLayout(pv)
        pl.setContentsMargins(0, 6, 0, 0)
        top = QHBoxLayout()
        self.pv_cam = QComboBox()
        self.pv_cam.currentIndexChanged.connect(self._preview_cam_changed)
        self.pv_slider = QSlider(Qt.Horizontal)
        self.pv_slider.valueChanged.connect(lambda *_: self._preview_timer.start())
        self.pv_frame = label("", "muted")
        self.pv_diff = QCheckBox("Show difference image")
        self.pv_diff.toggled.connect(lambda *_: self._preview_timer.start())
        top.addWidget(QLabel("Camera"))
        top.addWidget(self.pv_cam)
        top.addWidget(self.pv_slider, 1)
        top.addWidget(self.pv_frame)
        top.addWidget(self.pv_diff)
        pl.addLayout(top)
        self.pv_view = ImageView()
        pl.addWidget(self.pv_view, 1)
        self.pv_result = QLabel("Choose an images folder to preview the detection.")
        self.pv_result.setObjectName("h2")
        pl.addWidget(self.pv_result)
        pl.addWidget(label("Change a detection setting and the preview updates. Scroll to zoom, drag to pan, "
                           "double-click to fit.", "help"))
        self.stack.addWidget(pv)

        # log page
        self.log = LogView()
        self.stack.addWidget(self.log)

        # checks page
        ck = QWidget()
        cl = QVBoxLayout(ck)
        cl.setContentsMargins(0, 6, 0, 0)
        self.ck_report = QPlainTextEdit()
        self.ck_report.setObjectName("rawcfg")
        self.ck_report.setReadOnly(True)
        self.ck_report.setMaximumHeight(210)
        self.ck_report.setPlaceholderText("The check report appears here after a run.")
        cl.addWidget(self.ck_report)
        bar = QHBoxLayout()
        self.ck_which = QComboBox()
        self.ck_which.currentIndexChanged.connect(self._show_check_image)
        b = QPushButton("Open checks folder")
        b.clicked.connect(lambda: open_path(os.path.join(self.get_exp_dir(), "checks")))
        r = QPushButton("Reload")
        r.clicked.connect(self.load_checks)
        bar.addWidget(QLabel("Show"))
        bar.addWidget(self.ck_which, 1)
        bar.addWidget(r)
        bar.addWidget(b)
        cl.addLayout(bar)
        self.ck_view = ImageView()
        cl.addWidget(self.ck_view, 1)
        self.stack.addWidget(ck)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([560, 700])

    # ------------------------------------------------------------- settings
    def _load_settings(self):
        s = QSettings()
        for key, wdg in self.w.items():
            v = s.value(f"points/{key}")
            if v is None:
                continue
            try:
                if isinstance(wdg, QComboBox):
                    wdg.setCurrentIndex(int(v))
                elif isinstance(wdg, QSpinBox):
                    wdg.setValue(int(v))
                else:
                    wdg.setValue(float(v))
            except (TypeError, ValueError):
                pass
        p = s.value("points/img_dir", "")
        if p and os.path.isdir(p):
            self.img_dir.set_path(p)

    def _save_settings(self):
        s = QSettings()
        for key, wdg in self.w.items():
            s.setValue(f"points/{key}", wdg.currentIndex() if isinstance(wdg, QComboBox) else wdg.value())
        s.setValue("points/img_dir", self.img_dir.path())

    def detection_config(self) -> DetectionConfig:
        w = self.w
        return DetectionConfig(
            thr_frac=w["thr_frac"].value(), k_sigma=w["k_sigma"].value(), min_peak=w["min_peak"].value(),
            min_area=w["min_area"].value(), max_area=w["max_area"].value(), max_ecc=w["max_ecc"].value(),
            win_half=w["win_half"].value(), subpix=w["subpix"].currentText(),
            one_based=w["one_based"].currentIndex() == 0)

    def exp_dir_changed(self, path: str):
        self.out_label.setText(path if path else "No experiment folder chosen yet (top of the window).")
        self.load_checks()

    # --------------------------------------------------------- camera table
    def _scan(self, folder: str):
        self.table.setRowCount(0)
        if not folder or not os.path.isdir(folder):
            self._cams_changed()
            return
        subs = sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))], key=_natural)
        cams = [d for d in subs if not _BG_NAME.search(d) and image_glob(os.path.join(folder, d))[1]]
        bgs = [d for d in subs if _BG_NAME.search(d) and image_glob(os.path.join(folder, d))[1]]
        for d in cams:
            bg = ""
            m = _LAST_INT.search(d)
            if m:
                for b in bgs:
                    mb = _LAST_INT.search(b)
                    if mb and int(mb.group(1)) == int(m.group(1)):
                        bg = os.path.join(folder, b)
            self._append_row(os.path.join(folder, d), bg)
        if not cams and image_glob(folder)[1]:
            self._append_row(folder, "")
        self._cams_changed()

    def _append_row(self, cam_dir: str, bg_dir: str):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c in range(4):
            self.table.setItem(r, c, QTableWidgetItem(""))
        self.table.item(r, 1).setText(cam_dir)
        self.table.item(r, 3).setText(bg_dir)
        self._renumber()

    def _renumber(self):
        for r in range(self.table.rowCount()):
            self.table.item(r, 0).setText(f"{r + 1}")
            self.table.item(r, 0).setTextAlignment(Qt.AlignCenter)
            n = image_glob(self.table.item(r, 1).text())[1]
            self.table.item(r, 2).setText(str(n))
            self.table.item(r, 2).setTextAlignment(Qt.AlignCenter)
            for c in (1, 3):
                self.table.item(r, c).setToolTip(self.table.item(r, c).text())

    def _add_cam(self):
        p = QFileDialog.getExistingDirectory(self, "Choose a camera's image folder", self.img_dir.path())
        if p:
            if not image_glob(p)[1]:
                QMessageBox.warning(self, "No images", f"No image files were found in:\n{p}")
                return
            self._append_row(os.path.normpath(p), "")
            self._cams_changed()

    def _remove_cam(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._renumber()
            self._cams_changed()

    def _move(self, d: int):
        r = self.table.currentRow()
        t = r + d
        if r < 0 or not 0 <= t < self.table.rowCount():
            return
        for c in (1, 3):
            a, b = self.table.item(r, c).text(), self.table.item(t, c).text()
            self.table.item(r, c).setText(b)
            self.table.item(t, c).setText(a)
        self.table.selectRow(t)
        self._renumber()
        self._cams_changed()

    def _set_bg(self):
        r = self.table.currentRow()
        if r < 0:
            QMessageBox.information(self, "Background", "Select a camera row first.")
            return
        p = QFileDialog.getExistingDirectory(self, f"Background images for camera {r + 1}", self.img_dir.path())
        if p:
            self.table.item(r, 3).setText(os.path.normpath(p))
            self._renumber()
            self._bg_cache.clear()
            self._preview_timer.start()

    def _clear_bg(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.item(r, 3).setText("")
            self._bg_cache.clear()
            self._preview_timer.start()

    def cameras(self):
        """[(image glob, background glob or '')] in table order."""
        out = []
        for r in range(self.table.rowCount()):
            cam = image_glob(self.table.item(r, 1).text())[0]
            bgd = self.table.item(r, 3).text()
            out.append((cam, image_glob(bgd)[0] if bgd else ""))
        return out

    def _cams_changed(self):
        self._bg_cache.clear()
        self._frames_cache.clear()
        self.pv_cam.blockSignals(True)
        self.pv_cam.clear()
        self.pv_cam.addItems([f"{r + 1}" for r in range(self.table.rowCount())])
        self.pv_cam.blockSignals(False)
        self._preview_cam_changed()

    # --------------------------------------------------------------- preview
    def _frames(self, cam_glob: str):
        if cam_glob not in self._frames_cache:
            fr = list_frames(cam_glob)
            self._frames_cache[cam_glob] = (sorted(fr), fr)
        return self._frames_cache[cam_glob]

    def _preview_cam_changed(self):
        cams = self.cameras()
        i = self.pv_cam.currentIndex()
        if not cams or i < 0 or not cams[i][0]:
            self.pv_view.set_pixmap(QPixmap())
            self.pv_result.setText("Choose an images folder to preview the detection.")
            self.pv_slider.setRange(0, 0)
            return
        try:
            ids, _ = self._frames(cams[i][0])
        except Exception as e:                                   # noqa: BLE001
            self.pv_result.setText(str(e))
            return
        self.pv_slider.blockSignals(True)
        self.pv_slider.setRange(0, max(len(ids) - 1, 0))
        self.pv_slider.setValue(min(self.pv_slider.value(), len(ids) - 1))
        self.pv_slider.blockSignals(False)
        self._preview_timer.start()

    def _background(self, cam_glob: str, bg_glob: str, cfg: DetectionConfig):
        key = (cam_glob, bg_glob, cfg.channel)
        if key not in self._bg_cache:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                paths = sorted(glob.glob(bg_glob)) if bg_glob else sorted(glob.glob(cam_glob))
                small = DetectionConfig(**{**asdict(cfg), "bg_max_frames": 40})   # fast preview model
                self._bg_cache[key] = background_model(paths, small)
            finally:
                QApplication.restoreOverrideCursor()
        return self._bg_cache[key]

    def _update_preview(self):
        if self.stack.currentIndex() != 0 or not self.isVisible():
            return
        cams = self.cameras()
        i = self.pv_cam.currentIndex()
        if not cams or i < 0 or not cams[i][0]:
            return
        cfg = self.detection_config()
        try:
            ids, frames = self._frames(cams[i][0])
            fid = ids[self.pv_slider.value()]
            img = read_image(frames[fid], cfg.channel)
            mean, std = self._background(cams[i][0], cams[i][1], cfg)
            if img.shape != mean.shape:
                raise ValueError("Background images have a different size than the camera images.")
            u, v, why = detect(img, mean, std, cfg)
        except Exception as e:                                   # noqa: BLE001
            self.pv_result.setText(f"Preview failed: {e}")
            return
        self.pv_frame.setText(f"frame {fid}  ({self.pv_slider.value() + 1} of {len(ids)})")
        shown = np.clip(img - mean, 0, None) if self.pv_diff.isChecked() else img
        pm = QPixmap.fromImage(to_qimage(shown))
        off = 1.0 if cfg.one_based else 0.0
        if u is not None:
            x, y = u - off + 0.5, v - off + 0.5                 # pixel centre in painter coordinates
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            r = max(10.0, 0.012 * max(pm.width(), pm.height()))
            pen = QPen(QColor(theme.LED)); pen.setWidthF(max(1.5, r / 8)); p.setPen(pen)
            p.drawEllipse(int(x - r), int(y - r), int(2 * r), int(2 * r))
            p.drawLine(int(x - 2.2 * r), int(y), int(x - 1.3 * r), int(y))
            p.drawLine(int(x + 1.3 * r), int(y), int(x + 2.2 * r), int(y))
            p.drawLine(int(x), int(y - 2.2 * r), int(x), int(y - 1.3 * r))
            p.drawLine(int(x), int(y + 1.3 * r), int(x), int(y + 2.2 * r))
            p.end()
            self.pv_result.setText(f"LED found at u = {u:.2f}, v = {v:.2f}")
            self.pv_result.setStyleSheet(f"color: {theme.PASS};")
        else:
            peak = float((img - mean).max())
            self.pv_result.setText(f"{REASON_TEXT.get(why, why)}  (peak {peak:.0f} grey levels above background)")
            self.pv_result.setStyleSheet(f"color: {theme.FAIL if why.startswith(('multi', 'too', 'ecc')) else theme.SLATE};")
        self.pv_view.set_pixmap(pm, keep_view=True)

    def showEvent(self, e):
        super().showEvent(e)
        self._preview_timer.start()

    # ------------------------------------------------------------------- run
    def _run(self):
        exp = self.get_exp_dir()
        cams = self.cameras()
        if not exp:
            QMessageBox.warning(self, "Experiment folder", "Choose the experiment folder at the top of the window first.")
            return
        if len(cams) < 3 or any(not c for c, _ in cams):
            QMessageBox.warning(self, "Cameras", "At least 3 camera folders with images are needed.")
            return
        os.makedirs(exp, exist_ok=True)
        existing = [f for f in ("IdMat.dat", "points.dat", "Res.dat") if os.path.exists(os.path.join(exp, f))]
        if existing and QMessageBox.question(
                self, "Replace existing files?",
                f"{', '.join(existing)} already exist in\n{exp}\n\nReplace them?") != QMessageBox.Yes:
            return
        self._save_settings()
        self.log.clear()
        self._seg.button(1).setChecked(True)
        self.stack.setCurrentIndex(1)
        self.progress.setValue(0)
        self._cam_prog = {}
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText("Finding points…")
        self.runner.start("points", {
            "log": os.path.join(exp, "points_log.txt"),
            "cams": [c for c, _ in cams],
            "bgs": [b for _, b in cams] if all(b for _, b in cams) else None,
            "out_dir": exp,
            "detection": asdict(self.detection_config()),
            "workers": self.w["workers"].value(),
        })
        if any(b for _, b in cams) and not all(b for _, b in cams):
            self.log.append_text("Note: a background folder is set for only some cameras, so none is used; "
                                 "the background is estimated from the calibration frames.\n")

    def _on_output(self, text: str):
        keep = []
        for line in text.splitlines(keepends=True):
            m = re.match(r"\[progress\] cam (\d+) (\d+)/(\d+)", line)
            if m:
                self._cam_prog[int(m.group(1))] = int(m.group(2)) / max(int(m.group(3)), 1)
            elif not line.startswith("[progress]"):
                keep.append(line)
        n = max(self.table.rowCount(), 1)
        self.progress.setValue(int(1000 * sum(self._cam_prog.values()) / n))
        self.log.append_text("".join(keep))

    def _on_finished(self, code: int, stopped: bool):
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if stopped:
            self.status.setText("Stopped. No files were completed.")
            return
        if code != 0:
            self.status.setText("Point finding failed. See the log.")
            return
        self.progress.setValue(1000)
        self.status.setText("Points written to the experiment folder.")
        self.load_checks()
        self._seg.button(2).setChecked(True)
        self.stack.setCurrentIndex(2)
        self.points_ready.emit(self.get_exp_dir())

    # ---------------------------------------------------------------- checks
    def load_checks(self):
        exp = self.get_exp_dir()
        chk = os.path.join(exp, "checks") if exp else ""
        rep = os.path.join(chk, "report.txt")
        self.ck_report.setPlainText(open(rep, encoding="utf-8", errors="replace").read() if os.path.isfile(rep) else "")
        self.ck_which.blockSignals(True)
        self.ck_which.clear()
        cov = os.path.join(chk, "coverage.png")
        if os.path.isfile(cov):
            self.ck_which.addItem("Coverage of each sensor", cov)
        for f in sorted(glob.glob(os.path.join(chk, "spot", "*.png"))):
            self.ck_which.addItem("Overlay " + os.path.splitext(os.path.basename(f))[0].replace("_", " "), f)
        self.ck_which.blockSignals(False)
        self._show_check_image()

    def _show_check_image(self):
        self.ck_view.set_image_file(self.ck_which.currentData() or "")
