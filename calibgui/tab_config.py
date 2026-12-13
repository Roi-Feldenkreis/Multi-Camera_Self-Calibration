"""Config tab: create, edit, check and save multicamselfcal.cfg."""
from __future__ import annotations

import os
import re
from itertools import combinations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import cfg_schema as S
from .cfg_doc import CfgDoc
from .widgets import CheckList, label

CFG_NAME = "multicamselfcal.cfg"


class ConfigTab(QWidget):
    saved = Signal(str)                       # path of the saved file

    def __init__(self, get_exp_dir, parent=None):
        super().__init__(parent)
        self.get_exp_dir = get_exp_dir
        self.doc = CfgDoc("")
        self.path = ""
        self.dirty = False
        self._loading = False
        self.widgets: dict[tuple[str, str], QWidget] = {}
        self.rows: dict[tuple[str, str], list[QWidget]] = {}
        self._build()
        self._set_doc(CfgDoc(""), "")

    # ------------------------------------------------------------------ UI
    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)

        bar = QHBoxLayout()
        for text, slot, name in (("New default", self.new_default, ""), ("Open…", self.open_file, ""),
                                 ("Save", self.save, "primary"), ("Save as…", self.save_as, "")):
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(slot)
            bar.addWidget(b)
        self.file_label = label("", "muted")
        self.file_label.setWordWrap(False)
        bar.addSpacing(10)
        bar.addWidget(self.file_label, 1)
        self._seg = QButtonGroup(self)
        for i, name in enumerate(("Form", "Text")):
            b = QPushButton(name)
            b.setObjectName("seg")
            b.setCheckable(True)
            self._seg.addButton(b, i)
            bar.addWidget(b)
        self._seg.button(0).setChecked(True)
        self._seg.idClicked.connect(self._switch_view)
        lay.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        self.stack = QStackedWidget()
        split.addWidget(self.stack)

        # ---- form view
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        self.form_lay = QVBoxLayout(inner)
        self.form_lay.setContentsMargins(0, 0, 8, 0)
        self.adv = QCheckBox("Show advanced settings")
        self.adv.toggled.connect(self._toggle_advanced)
        self.form_lay.addWidget(self.adv)
        self.mm_enable = None
        for sec in ("Files", "Images", "Calibration", "Multimedia"):
            self.form_lay.addWidget(self._section_box(sec))
        self.form_lay.addWidget(self._geometry_box())
        self.form_lay.addStretch(1)
        scroll.setWidget(inner)
        self.stack.addWidget(scroll)

        # ---- text view
        self.raw = QPlainTextEdit()
        self.raw.setObjectName("rawcfg")
        self.raw.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.raw.textChanged.connect(self._mark_dirty)
        self.stack.addWidget(self.raw)

        # ---- check panel
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(10, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(label("Config check", "h2"))
        head.addStretch(1)
        b = QPushButton("Check now")
        b.clicked.connect(self.run_check)
        head.addWidget(b)
        sl.addLayout(head)
        sl.addWidget(label("Checks the values and compares them with the files in the experiment folder.", "help"))
        self.checks = CheckList()
        sl.addWidget(self.checks, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([820, 420])

    def _section_box(self, sec: str) -> QGroupBox:
        gb = QGroupBox(S.SECTION_TITLES[sec])
        grid = QGridLayout(gb)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 2)
        grid.setHorizontalSpacing(12)
        grid.setColumnMinimumWidth(0, 230)
        grid.setColumnMinimumWidth(1, 200)
        r, group = 0, None
        if sec == "Multimedia":
            self.mm_enable = QCheckBox("Correct for refraction through glass and water")
            self.mm_enable.toggled.connect(self._mm_toggled)
            grid.addWidget(self.mm_enable, r, 0, 1, 3)
            r += 1
        for f in [f for f in S.FIELDS if f.section == sec]:
            row_widgets: list[QWidget] = []
            if f.group and f.group != group:
                group = f.group
                g = label(group, "muted")
                g.setStyleSheet("font-weight: 600; margin-top: 6px;")
                grid.addWidget(g, r, 0, 1, 3)
                self.rows[(sec, "__group__" + group)] = [g]
                r += 1
            lb = QLabel(f.label)
            lb.setToolTip(f"{f.key}")
            if f.kind == "bool":
                w = QCheckBox()
                w.toggled.connect(self._mark_dirty)
            elif f.kind == "choice":
                w = QComboBox()
                w.addItems(list(f.choices))
                w.currentIndexChanged.connect(self._mark_dirty)
            else:
                w = QLineEdit()
                w.setPlaceholderText(f"default: {f.default}" if f.default else "not set")
                w.textEdited.connect(self._mark_dirty)
                w.editingFinished.connect(lambda f=f: self._validate_field(f))
                if (sec, f.key) == ("Calibration", "Num-Cameras"):
                    w.editingFinished.connect(self._rebuild_geometry)
            w.setToolTip(f.key)
            hl = label(f"{f.key}" + (f"  ·  {f.help}" if f.help else ""), "help")
            grid.addWidget(lb, r, 0)
            grid.addWidget(w, r, 1)
            grid.addWidget(hl, r, 2)
            row_widgets += [lb, w, hl]
            self.widgets[(sec, f.key)] = w
            self.rows[(sec, f.key)] = row_widgets
            r += 1
        return gb

    def _geometry_box(self) -> QGroupBox:
        gb = QGroupBox(S.SECTION_TITLES["CameraGeometry"])
        v = QVBoxLayout(gb)
        v.addWidget(label("Hand-measured distances in mm. Indices in the file are 0-based: camera 1 is index 0.", "help"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Cyclic order of the cameras around the rig"))
        self.cyclic = QLineEdit()
        self.cyclic.setPlaceholderText("e.g. 0, 1, 2, 3")
        self.cyclic.setToolTip("CyclicOrder: breaks the mirror-image ambiguity")
        self.cyclic.textEdited.connect(self._mark_dirty)
        row.addWidget(self.cyclic, 1)
        v.addLayout(row)
        tables = QHBoxLayout()
        self.dist_table = self._mk_table(["Camera pair", "Key", "Distance (mm)"])
        self.los_table = self._mk_table(["Camera", "Key", "Line of sight to glass (mm)"])
        left, right = QVBoxLayout(), QVBoxLayout()
        left.addWidget(label("Distance between cameras", "muted"))
        left.addWidget(self.dist_table)
        right.addWidget(label("Distance from each camera to the glass", "muted"))
        right.addWidget(self.los_table)
        tables.addLayout(left, 1)
        tables.addLayout(right, 1)
        v.addLayout(tables)
        return gb

    def _mk_table(self, headers) -> QTableWidget:
        t = QTableWidget(0, 3)
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        t.setAlternatingRowColors(True)
        t.setMinimumHeight(190)
        t.itemChanged.connect(self._mark_dirty)
        return t

    # ---------------------------------------------------------- doc <-> form
    def _set_doc(self, doc: CfgDoc, path: str):
        self.doc, self.path = doc, path
        self._loading = True
        self.raw.setPlainText(doc.to_text() if doc.lines else "")
        self._doc_to_form()
        self._loading = False
        self._set_dirty(False)
        self.checks.clear()

    def _doc_to_form(self):
        self._loading = True
        d = self.doc
        has_mm = d.has_section("Multimedia")
        self.mm_enable.setChecked(has_mm)
        for f in S.FIELDS:
            w = self.widgets[(f.section, f.key)]
            raw = d.get(f.section, f.key)
            if isinstance(w, QCheckBox):
                val = raw if raw is not None else f.default
                w.setChecked(val.strip().lower() in ("1", "true", "yes", "on"))
            elif isinstance(w, QComboBox):
                val = (raw if raw is not None else f.default).strip().lower()
                w.setCurrentIndex(max(w.findText(val), 0))
            else:
                w.setText(raw if raw is not None else ("" if not f.core else ""))
                w.setProperty("invalid", False)
                w.style().unpolish(w); w.style().polish(w)
        dists, los, order = S.geometry(d)
        self.cyclic.setText(order)
        self._fill_geometry(S.num_cameras(d), dists, los)
        self._mm_toggled(has_mm)
        self._toggle_advanced(self.adv.isChecked())
        self._loading = False

    def _fill_geometry(self, m: int, dists: dict, los: dict):
        m = max(min(m, 16), 0)
        for t in (self.dist_table, self.los_table):
            t.blockSignals(True)
            t.setRowCount(0)
        for i, j in combinations(range(m), 2):
            self._add_row(self.dist_table, f"Camera {i + 1} to camera {j + 1}", f"Dist-{i}-{j}", dists.get((i, j), ""))
        for i in range(m):
            self._add_row(self.los_table, f"Camera {i + 1}", f"LOS-{i}", los.get(i, ""))
        for t in (self.dist_table, self.los_table):
            t.blockSignals(False)

    @staticmethod
    def _add_row(t: QTableWidget, name: str, key: str, value: str):
        r = t.rowCount()
        t.insertRow(r)
        for c, txt in enumerate((name, key, value)):
            it = QTableWidgetItem(txt)
            if c < 2:
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            t.setItem(r, c, it)

    def _table_values(self, t: QTableWidget) -> dict[str, str]:
        return {t.item(r, 1).text(): (t.item(r, 2).text() or "").strip() for r in range(t.rowCount())}

    def _rebuild_geometry(self):
        try:
            m = int(self.widgets[("Calibration", "Num-Cameras")].text())
        except ValueError:
            return
        d = {tuple(map(int, k.split("-")[1:])): v for k, v in self._table_values(self.dist_table).items()}
        l = {int(k.split("-")[1]): v for k, v in self._table_values(self.los_table).items()}
        if self.dist_table.rowCount() != m * (m - 1) // 2:
            self._fill_geometry(m, d, l)

    def _form_to_doc(self):
        """Write the form into the document. Untouched keys, comments and order are kept."""
        d = self.doc
        mm_on = self.mm_enable.isChecked()
        if not mm_on and d.has_section("Multimedia"):
            d.remove_section("Multimedia")
        for f in S.FIELDS:
            if f.section == "Multimedia" and not mm_on:
                continue
            w = self.widgets[(f.section, f.key)]
            present = d.get(f.section, f.key) is not None
            if isinstance(w, QCheckBox):
                val = "1" if w.isChecked() else "0"
            elif isinstance(w, QComboBox):
                val = w.currentText()
            else:
                val = w.text().strip()
            if isinstance(w, QLineEdit) and val == "":
                if present:
                    d.remove(f.section, f.key)        # empty = use the pipeline default
                continue
            if not present and _same(f.default, val, f.kind):
                continue                               # key absent and still at the pipeline default
            if present and _same(d.get(f.section, f.key), val, f.kind):
                continue                               # unchanged: keep the original text
            d.set(f.section, f.key, val)
        # geometry
        vals = {**self._table_values(self.dist_table), **self._table_values(self.los_table)}
        order = self.cyclic.text().strip()
        if order or any(vals.values()) or d.has_section("CameraGeometry"):
            d.add_section("CameraGeometry")
            if order:
                if (d.get("CameraGeometry", "CyclicOrder") or "") != order:
                    d.set("CameraGeometry", "CyclicOrder", order)
            else:
                d.remove("CameraGeometry", "CyclicOrder")
            valid = set(vals)
            for key in list(d.keys("CameraGeometry")):
                if re.fullmatch(r"(dist-\d+-\d+|los-\d+)", key.lower()) and \
                        key.lower() not in {k.lower() for k in valid}:
                    d.remove("CameraGeometry", key)    # pair no longer exists (fewer cameras)
            for key, v in vals.items():
                if v:
                    if (d.get("CameraGeometry", key) or "") != v:
                        d.set("CameraGeometry", key, v)
                else:
                    d.remove("CameraGeometry", key)

    def _sync_from_active_view(self):
        if self.stack.currentIndex() == 0:
            self._form_to_doc()
        else:
            self.doc = CfgDoc(self.raw.toPlainText())

    def _switch_view(self, idx: int):
        if idx == self.stack.currentIndex():
            return
        dirty = self.dirty
        self._sync_from_active_view()
        self._loading = True
        if idx == 1:
            self.raw.setPlainText(self.doc.to_text())
        else:
            self._doc_to_form()
        self._loading = False
        self.stack.setCurrentIndex(idx)
        self._set_dirty(dirty)

    # --------------------------------------------------------------- helpers
    def _mm_toggled(self, on: bool):
        for (sec, key), ws in self.rows.items():
            if sec == "Multimedia":
                for w in ws:
                    w.setEnabled(on)
        self._mark_dirty()

    def _toggle_advanced(self, on: bool):
        groups_visible: dict[tuple[str, str], bool] = {}
        for f in S.FIELDS:
            vis = f.core or on
            for w in self.rows[(f.section, f.key)]:
                w.setVisible(vis)
            if f.group:
                k = (f.section, "__group__" + f.group)
                groups_visible[k] = groups_visible.get(k, False) or vis
        for k, vis in groups_visible.items():
            for w in self.rows[k]:
                w.setVisible(vis)

    def _validate_field(self, f: S.Field):
        w = self.widgets[(f.section, f.key)]
        txt = w.text().strip()
        bad = False
        if txt and not (f.key == "Camera-Glass-Distance" and txt.lower() == "auto"):
            try:
                S.parse_value("float" if f.key == "Camera-Glass-Distance" else f.kind, txt)
            except ValueError:
                bad = True
        w.setProperty("invalid", bad)
        w.style().unpolish(w); w.style().polish(w)

    def _mark_dirty(self, *_):
        if not self._loading:
            self._set_dirty(True)

    def _set_dirty(self, d: bool):
        self.dirty = d
        name = self.path if self.path else "New file, not saved yet"
        self.file_label.setText(("● " if d else "") + name)
        self.file_label.setToolTip(name)

    def default_path(self) -> str:
        exp = self.get_exp_dir()
        return os.path.join(exp, CFG_NAME) if exp else ""

    # --------------------------------------------------------------- actions
    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        return QMessageBox.question(self, "Unsaved changes",
                                    "The config has unsaved changes. Discard them?") == QMessageBox.Yes

    def new_default(self):
        if not self._confirm_discard():
            return
        m = 4
        exp = self.get_exp_dir()
        idm = S._find_file(exp, "IdMat.dat") if exp else None
        if idm:
            try:
                m = int(S._load_matrix(idm).shape[0])       # match the data already in the folder
            except Exception:                               # noqa: BLE001
                pass
        else:
            m, ok = QInputDialog.getInt(self, "New default config", "Number of cameras", 4, 3, 16)
            if not ok:
                return
        kinds = ["Water run: through the glass (refraction)",
                 "In-air run: lens distortion only (RadialBA)"]
        pick, ok = QInputDialog.getItem(self, "New default config", "Which recording is this config for?",
                                        kinds, 0, False)
        if not ok:
            return
        air = pick == kinds[1]
        # Intrinsics follow the folder: .rad files for every camera -> use them,
        # otherwise estimate (and say so, because it changes how the run works).
        base = S.TEMPLATE_VALUES[("Files", "Basename")]
        missing = S.missing_rad_files(exp, m, base)
        mode = "estimate" if missing else "rad"
        self._set_doc(CfgDoc(S.default_text(m, mode, "air" if air else "water")), "")
        self._set_dirty(True)
        self.run_check()
        if air:
            present = [f"{base}{i}.rad" for i in range(1, m + 1) if f"{base}{i}.rad" not in missing]
            if present:
                QMessageBox.warning(
                    self, "Remove the .rad files",
                    "RadialBA is skipped when .rad files are in the folder. Move these out of the "
                    f"in-air folder before running:\n\n{', '.join(present)}")
            return
        if missing:
            where = f"in\n{exp}" if exp else "because no experiment folder is chosen yet"
            QMessageBox.information(
                self, "No .rad files found",
                f"These camera files were not found {where}:\n\n{', '.join(missing)}\n\n"
                "The new config is set to Intrinsics = estimate: focal length and principal point "
                "are estimated from the data, and lens distortion is assumed zero.\n\n"
                "To use .rad files instead, put them in the experiment folder and set "
                "Intrinsics to rad.")

    def open_file(self, path: str = ""):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open config", self.get_exp_dir() or "",
                                                  "Config files (*.cfg);;All files (*)")
        if path:
            self.load(path)

    def load(self, path: str):
        try:
            self._set_doc(CfgDoc.from_file(path), os.path.normpath(path))
        except OSError as e:
            QMessageBox.critical(self, "Open config", f"Could not read the file:\n{e}")
            return
        self.run_check()

    def save(self) -> bool:
        if not self.path:
            return self.save_as()
        return self._write(self.path)

    def save_as(self) -> bool:
        start = self.path or self.default_path() or CFG_NAME
        path, _ = QFileDialog.getSaveFileName(self, "Save config", start, "Config files (*.cfg)")
        if not path:
            return False
        if not path.lower().endswith(".cfg"):
            path += ".cfg"
        return self._write(path)

    def _write(self, path: str) -> bool:
        self._sync_from_active_view()
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.doc.save(path)
        except OSError as e:
            QMessageBox.critical(self, "Save config", f"Could not save the file:\n{e}")
            return False
        self.path = os.path.normpath(path)
        self._loading = True
        if self.stack.currentIndex() == 1:
            pass
        else:
            self.raw.setPlainText(self.doc.to_text())
        self._loading = False
        self._set_dirty(False)
        self.run_check()
        self.saved.emit(self.path)
        return True

    def run_check(self):
        self._sync_from_active_view()
        folder = os.path.dirname(self.path) if self.path else self.get_exp_dir()
        self.checks.show_results(S.check(self.doc, folder or None))

    def exp_dir_changed(self, path: str):
        """Load the folder's config if there is one and nothing unsaved would be lost."""
        if self.dirty:
            return
        cand = os.path.join(path, CFG_NAME) if path else ""
        if cand and os.path.isfile(cand):
            self.load(cand)
        elif path and self.path and os.path.dirname(self.path) != os.path.normpath(path):
            self._set_doc(CfgDoc(""), "")


def _same(a: str, b: str, kind: str) -> bool:
    """True when two raw values mean the same thing (so the original text is kept)."""
    a, b = (a or "").strip(), b.strip()
    if a == b:
        return True
    try:
        if kind == "bool":
            return S.parse_value("bool", a) == S.parse_value("bool", b)
        if kind in ("int", "float", "ints", "floats"):
            return S.parse_value(kind, a) == S.parse_value(kind, b)
    except ValueError:
        return False
    return a.lower() == b.lower() and kind == "choice"
