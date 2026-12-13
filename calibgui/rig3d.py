"""
Interactive 3D view of the calibrated rig, drawn with QPainter (no OpenGL, no
extra library in the exe).

Reads the files GoCal_derefract writes into the experiment folder:
    camera1.json ... cameraN.json   position (mm) and angles (omega, phi, kappa) in
                                    the glass frame: glass top at Z = z_glass_top
    multimedia_params.json          z_glass_top and glass thickness d
    Res.dat                         image size per camera (for the view cones)
    Xe.dat                          reconstructed particles, same frame
    ground_truth.json (optional)    true cameras, synthetic tests only

Camera model (verified against the pipeline's own outputs): A maps object
vectors into the camera frame, the camera looks along +A[2] (towards the water)
and a pixel (x, y) lies on the ray  A.T @ (-(x - xh), -(y - yh), c).

Mouse: left-drag rotate, right-drag (or Shift+left) pan, wheel zoom,
double-click reset. Hover a camera for its numbers.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF)
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPushButton, QToolTip, QVBoxLayout, QWidget)

from . import theme

# ---------------------------------------------------------------------------
# colours (dark scene, matching the figure viewer's background)
BG_TOP = QColor("#14232C")
BG_BOTTOM = QColor("#0A1217")
GLASS_FILL = QColor(150, 205, 228, 46)
GLASS_EDGE = QColor(170, 220, 240, 170)
GLASS_GRID = QColor(170, 220, 240, 38)
PARTICLE = QColor("#6FC3DF")
TEXT = QColor("#E4EEF2")
TEXT_DIM = QColor("#93A8B3")
HALO = QColor(10, 18, 23, 220)
AXIS = {"X": QColor("#E5534B"), "Y": QColor("#57C46B"), "Z": QColor("#5AA0FF")}
GT_COLOR = QColor("#F2F2F2")
CAM_COLORS = ["#F2A541", "#E86A92", "#B48CF0", "#7BD389", "#F25F5C", "#4FC1E9", "#FFD166", "#9AA0A6"]


class SceneError(Exception):
    """The folder holds no 3D result to show; the message says why."""


# ---------------------------------------------------------------------------
# scene data
# ---------------------------------------------------------------------------
def rotation_matrix(omega: float, phi: float, kappa: float) -> np.ndarray:
    """Same convention as Multimedia/Multimedia_params.py (object -> camera)."""
    co, so = math.cos(omega), math.sin(omega)
    cp, sp = math.cos(phi), math.sin(phi)
    ck, sk = math.cos(kappa), math.sin(kappa)
    return np.array([
        [cp * ck, cp * sk, -sp],
        [so * sp * ck - co * sk, so * sp * sk + co * ck, so * cp],
        [co * sp * ck + so * sk, co * sp * sk - so * ck, co * cp],
    ])


@dataclass
class Camera:
    cid: int
    C: np.ndarray            # centre, mm
    A: np.ndarray            # object -> camera rotation
    c: float                 # focal length, px
    xh: float
    yh: float
    w: float                 # image size, px
    h: float
    color: QColor = field(default_factory=lambda: QColor("#F2A541"))
    footprint: np.ndarray | None = None      # 4x3 corners of the view on the glass
    gt: np.ndarray | None = None             # true centre after the glass-frame fit

    @property
    def axis(self) -> np.ndarray:
        return self.A[2]

    def ray(self, x: float, y: float) -> np.ndarray:
        d = self.A.T @ np.array([-(x - self.xh), -(y - self.yh), self.c])
        return d / np.linalg.norm(d)

    def tilt_deg(self) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.axis[2]))))


@dataclass
class RigScene:
    cameras: list[Camera]
    particles: np.ndarray            # Nx3
    z_top: float
    thickness: float
    glass_xy: tuple[float, float, float, float]   # xmin, xmax, ymin, ymax
    grid_step: float
    gt_source: str = ""

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = [c.C for c in self.cameras]
        for c in self.cameras:
            if c.footprint is not None:
                pts.extend(c.footprint)
        x0, x1, y0, y1 = self.glass_xy
        pts += [np.array([x0, y0, self.z_top]), np.array([x1, y1, self.z_top])]
        P = np.vstack([np.vstack(pts), self.particles]) if len(self.particles) else np.vstack(pts)
        return P.min(axis=0), P.max(axis=0)


def _find(folder: str, name: str) -> str | None:
    try:
        for f in os.listdir(folder):
            if f.lower() == name.lower():
                return os.path.join(folder, f)
    except OSError:
        pass
    return None


def _nice_step(span: float) -> float:
    raw = span / 10.0
    mag = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _glass_frame_fit(src: np.ndarray, dst: np.ndarray):
    """Rotation about Z + horizontal shift (the freedoms that leave the glass
    unchanged), as in GoCal_derefract._glass_frame_fit: dst ~ Rz @ src + t."""
    a = src[:, :2] - src[:, :2].mean(0)
    b = dst[:, :2] - dst[:, :2].mean(0)
    th = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])),
                    float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    c, s = math.cos(th), math.sin(th)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    t = np.zeros(3)
    t[:2] = dst[:, :2].mean(0) - Rz[:2, :2] @ src[:, :2].mean(0)
    return Rz, t


def load_scene(exp_dir: str) -> RigScene:
    if not exp_dir or not os.path.isdir(exp_dir):
        raise SceneError("Choose an experiment folder at the top of the window.")
    cam_files = []
    for f in os.listdir(exp_dir):
        low = f.lower()
        if low.startswith("camera") and low.endswith(".json") and low[6:-5].isdigit():
            cam_files.append((int(low[6:-5]), os.path.join(exp_dir, f)))
    if not cam_files and any(f.lower().endswith(".selfcal.rad") for f in os.listdir(exp_dir)):
        raise SceneError("This is an in-air lens-distortion run: it has no glass and no refraction frame "
                         "to draw. The 3D view shows the water run that uses its .selfcal.rad files.")
    if not cam_files:
        raise SceneError("No 3D result in this folder yet. The view reads camera1.json … cameraN.json, "
                         "which a calibration with refraction correction writes when it finishes.")
    cam_files.sort()

    z_top, thick = 0.0, 0.0
    mp = _find(exp_dir, "multimedia_params.json")
    try:
        if mp:
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            z_top = float(m.get("z_glass_top", 0.0))
            thick = float(sum(m.get("d", [0.0])))
    except (OSError, ValueError, TypeError):
        pass

    res = None
    rp = _find(exp_dir, "Res.dat")
    if rp:
        try:
            res = np.loadtxt(rp, ndmin=2)
        except (OSError, ValueError):
            res = None

    cams: list[Camera] = []
    for k, (cid, path) in enumerate(cam_files):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            C = np.asarray(d["position"], float)
            A = rotation_matrix(*map(float, d["angles"]))
            c, xh, yh = float(d["c"]), float(d["xh"]), float(d["yh"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SceneError(f"Cannot read {os.path.basename(path)}: {e}") from e
        if not thick and isinstance(d.get("multimedia"), dict):
            thick = float(sum(d["multimedia"].get("d", [0.0])))
        if res is not None and k < len(res):
            w, h = float(res[k][0]), float(res[k][1])
        else:
            w, h = 2 * xh, 2 * yh
        cam = Camera(int(d.get("cam_id", cid)), C, A, c, xh, yh, w, h,
                     QColor(CAM_COLORS[k % len(CAM_COLORS)]))
        corners = []
        for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
            r = cam.ray(x, y)
            if r[2] < -1e-6 and C[2] > z_top:
                corners.append(C + r * (z_top - C[2]) / r[2])
        cam.footprint = np.array(corners) if len(corners) == 4 else None
        cams.append(cam)

    # particles: the calibration's own frame (Xe.dat), never the ground-truth-aligned copy
    parts = np.zeros((0, 3))
    xp = _find(exp_dir, "Xe.dat")
    if xp:
        try:
            Xe = np.loadtxt(xp, ndmin=2)
            if Xe.shape[0] == 4:
                with np.errstate(divide="ignore", invalid="ignore"):
                    parts = (Xe[:3] / Xe[3]).T
            elif Xe.shape[0] == 3:
                parts = Xe.T
            parts = parts[np.all(np.isfinite(parts), axis=1)]
        except (OSError, ValueError):
            pass

    # ground truth (synthetic tests): cameras matched by id, glass-frame fit
    gt_src = ""
    gp = _find(exp_dir, "ground_truth.json")
    if gp:
        try:
            with open(gp, encoding="utf-8") as f:
                g = json.load(f)
            true = {int(c["id"]): np.asarray(c["position_mm"], float) for c in g.get("cameras", [])}
            pairs = [(cam, true[cam.cid]) for cam in cams if cam.cid in true]
            if len(pairs) >= 2:
                src = np.array([p for _, p in pairs])
                dst = np.array([cam.C for cam, _ in pairs])
                Rz, t = _glass_frame_fit(src, dst)
                for cam, p in pairs:
                    cam.gt = Rz @ p + t
                gt_src = os.path.basename(gp)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    # glass extent: everything in the scene, plus a margin
    xy = [c.C[:2] for c in cams]
    for c in cams:
        if c.footprint is not None:
            xy.extend(c.footprint[:, :2])
    if len(parts):
        xy.extend(parts[:, :2])
    xy = np.array(xy)
    lo, hi = xy.min(0), xy.max(0)
    span = float(max(hi - lo))
    step = _nice_step(span)
    pad = 0.08 * span
    x0 = math.floor((lo[0] - pad) / step) * step
    x1 = math.ceil((hi[0] + pad) / step) * step
    y0 = math.floor((lo[1] - pad) / step) * step
    y1 = math.ceil((hi[1] + pad) / step) * step
    return RigScene(cams, parts, z_top, thick, (x0, x1, y0, y1), step, gt_src)


# ---------------------------------------------------------------------------
# view
# ---------------------------------------------------------------------------
PRESETS = {               # azimuth, elevation (deg); Z up
    "3D": (-55.0, 24.0),
    "Top": (-90.0, 89.5),
    "Front": (-90.0, 0.0),    # looking along +Y: X to the right, Z up
    "Side": (0.0, 0.0),       # looking along -X: Y to the right, Z up
}


class Rig3DView(QWidget):
    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.scene: RigScene | None = None
        self.message = "Choose an experiment folder at the top of the window."
        self.show_particles = True
        self.show_cones = True
        self.show_labels = True
        self.show_gt = True
        self.fov = math.radians(35.0)
        self.az, self.el = math.radians(PRESETS["3D"][0]), math.radians(PRESETS["3D"][1])
        self.target = np.zeros(3)
        self.dist = 1000.0
        self._drag = None
        self._cam_screen: list[tuple[QPointF, Camera]] = []

    # ------------------------------------------------------------- data
    def set_scene(self, scene: RigScene | None, message: str = ""):
        keep = self.scene is not None and scene is not None
        self.scene = scene
        self.message = message
        if scene is not None and not keep:
            self.set_preset("3D")
        self.update()

    # ------------------------------------------------------------- camera
    def _basis(self):
        ce, se = math.cos(self.el), math.sin(self.el)
        ca, sa = math.cos(self.az), math.sin(self.az)
        back = np.array([ce * ca, ce * sa, se])          # target -> eye
        eye = self.target + self.dist * back
        f = -back
        r = np.cross(f, [0.0, 0.0, 1.0])
        n = np.linalg.norm(r)
        r = r / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(r, f)
        return eye, r, u, f

    def _scene_points(self) -> np.ndarray:
        s = self.scene
        x0, x1, y0, y1 = s.glass_xy
        room = 0.09 * max(x1 - x0, y1 - y0)          # camera body and its label
        pts = []
        for c in s.cameras:
            pts += [c.C, c.C - c.axis * room, c.C + np.array([0.0, 0.0, room])]
            if c.footprint is not None:
                pts.extend(c.footprint)
        pts += [np.array([x, y, s.z_top]) for x in (x0, x1) for y in (y0, y1)]
        P = np.vstack(pts)
        if len(s.particles):
            step = max(1, len(s.particles) // 2000)
            P = np.vstack([P, s.particles[::step]])
        return P

    def _fit(self):
        """Smallest distance that keeps every scene point in the frame, centred."""
        if not self.scene:
            return
        P = self._scene_points()
        lo, hi = P.min(0), P.max(0)
        self.target = (lo + hi) / 2
        ty = math.tan(self.fov / 2) * 0.88                      # 12 % margin
        tx = ty * max(self.width(), 1) / max(self.height(), 1)
        for _ in range(3):
            _, r, u, f = self._basis()
            d = P - self.target
            x, y, z = d @ r, d @ u, d @ f
            self.dist = float(max(np.max(np.abs(x) / tx - z), np.max(np.abs(y) / ty - z), 1.0))
            depth = self.dist + z                                # centre the projected extent
            sx, sy = x / depth, y / depth
            mx, my = (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2
            self.target = self.target + r * mx * self.dist + u * my * self.dist

    def set_preset(self, name: str):
        az, el = PRESETS[name]
        self.az, self.el = math.radians(az), math.radians(el)
        self._fit()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update()

    # ---------------------------------------------------------- projection
    def _setup(self):
        self._eye, self._r, self._u, self._f = self._basis()
        self._F = (self.height() / 2) / math.tan(self.fov / 2)
        self._cx, self._cy = self.width() / 2, self.height() / 2
        self._near = max(self.dist * 1e-3, 1e-3)

    def _cam(self, P: np.ndarray) -> np.ndarray:
        """World points (..., 3) -> camera coordinates (..., 3): right, up, depth."""
        d = np.asarray(P, float) - self._eye
        return np.stack([d @ self._r, d @ self._u, d @ self._f], axis=-1)

    def _scr(self, q: np.ndarray):
        z = q[..., 2]
        return self._cx + self._F * q[..., 0] / z, self._cy - self._F * q[..., 1] / z

    def _pt(self, P) -> QPointF | None:
        q = self._cam(P)
        if q[2] <= self._near:
            return None
        x, y = self._scr(q)
        return QPointF(float(x), float(y))

    def _poly(self, P: np.ndarray) -> QPolygonF | None:
        """Project a planar polygon, clipped against the near plane."""
        q = self._cam(P)
        out = []
        n = len(q)
        for i in range(n):
            a, b = q[i], q[(i + 1) % n]
            ina, inb = a[2] > self._near, b[2] > self._near
            if ina:
                out.append(a)
            if ina != inb:
                t = (self._near - a[2]) / (b[2] - a[2])
                out.append(a + t * (b - a))
        if len(out) < 3:
            return None
        o = np.array(out)
        x, y = self._scr(o)
        return QPolygonF([QPointF(float(a), float(b)) for a, b in zip(x, y)])

    def _seg(self, p: QPainter, a, b):
        q = self._cam(np.array([a, b]))
        za, zb = q[0, 2], q[1, 2]
        if za <= self._near and zb <= self._near:
            return
        if za <= self._near:
            q[0] = q[0] + (self._near - za) / (zb - za) * (q[1] - q[0])
        elif zb <= self._near:
            q[1] = q[1] + (self._near - zb) / (za - zb) * (q[0] - q[1])
        x, y = self._scr(q)
        p.drawLine(QPointF(float(x[0]), float(y[0])), QPointF(float(x[1]), float(y[1])))

    # ------------------------------------------------------------- drawing
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0, BG_TOP)
        g.setColorAt(1, BG_BOTTOM)
        p.fillRect(self.rect(), g)
        if not self.scene:
            p.setPen(TEXT_DIM)
            f = p.font()
            f.setPointSizeF(10.5)
            p.setFont(f)
            p.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            p.end()
            return
        self._setup()
        s = self.scene
        eye_above = self._eye[2] > s.z_top
        water_side = [self._draw_particles]
        air_side = [self._draw_cones, self._draw_cameras]
        for step in (water_side if eye_above else air_side):
            step(p)
        self._draw_glass(p)
        for step in (air_side if eye_above else water_side):
            step(p)
        self._draw_axes(p)                 # always readable: drawn over the cones
        if self.show_labels:
            self._draw_labels(p)
        self._draw_triad(p)
        self._draw_legend(p)
        p.end()

    def _draw_glass(self, p: QPainter):
        s = self.scene
        x0, x1, y0, y1 = s.glass_xy
        zt, zb = s.z_top, s.z_top - max(s.thickness, 0.0)
        top = np.array([[x0, y0, zt], [x1, y0, zt], [x1, y1, zt], [x0, y1, zt]])
        bot = top.copy()
        bot[:, 2] = zb
        poly = self._poly(top)
        if poly is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(GLASS_FILL)
            p.drawPolygon(poly)
        p.setPen(QPen(GLASS_GRID, 1))
        st = s.grid_step
        for x in np.arange(x0 + st, x1 - st / 2, st):
            self._seg(p, (x, y0, zt), (x, y1, zt))
        for y in np.arange(y0 + st, y1 - st / 2, st):
            self._seg(p, (x0, y, zt), (x1, y, zt))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(GLASS_EDGE, 1.3))
        for i in range(4):
            self._seg(p, top[i], top[(i + 1) % 4])
        if zb < zt:
            p.setPen(QPen(QColor(GLASS_EDGE.red(), GLASS_EDGE.green(), GLASS_EDGE.blue(), 90), 1))
            for i in range(4):
                self._seg(p, bot[i], bot[(i + 1) % 4])
                self._seg(p, top[i], bot[i])

    def _draw_particles(self, p: QPainter):
        s = self.scene
        if not self.show_particles or not len(s.particles):
            return
        q = self._cam(s.particles)
        ok = q[:, 2] > self._near
        if not ok.any():
            return
        q = q[ok]
        x, y = self._scr(q)
        z = q[:, 2]
        z0, z1 = float(z.min()), float(z.max())
        nb = 6
        b = np.zeros(len(z), int) if z1 - z0 < 1e-9 else np.minimum(((z - z0) / (z1 - z0) * nb).astype(int), nb - 1)
        for k in range(nb - 1, -1, -1):              # far first
            m = b == k
            if not m.any():
                continue
            near = 1.0 - k / max(nb - 1, 1)
            col = QColor(PARTICLE)
            col.setAlphaF(0.35 + 0.6 * near)
            pen = QPen(col, 2.2 + 2.4 * near)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawPoints(QPolygonF([QPointF(float(a), float(c)) for a, c in zip(x[m], y[m])]))

    def _draw_cones(self, p: QPainter):
        if not self.show_cones:
            return
        cams = sorted(self.scene.cameras, key=lambda c: -float(self._cam(c.C)[2]))
        for cam in cams:
            if cam.footprint is None:
                continue
            fill = QColor(cam.color)
            fill.setAlpha(34)
            edge = QColor(cam.color)
            edge.setAlpha(150)
            p.setPen(Qt.NoPen)
            p.setBrush(fill)
            for i in range(4):
                poly = self._poly(np.array([cam.C, cam.footprint[i], cam.footprint[(i + 1) % 4]]))
                if poly is not None:
                    p.drawPolygon(poly)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(edge, 1.1))
            for i in range(4):
                self._seg(p, cam.C, cam.footprint[i])
            p.setPen(QPen(cam.color, 1.8))
            for i in range(4):
                self._seg(p, cam.footprint[i], cam.footprint[(i + 1) % 4])
            # optical axis down to the glass
            if cam.axis[2] < -1e-6:
                hit = cam.C + cam.axis * (self.scene.z_top - cam.C[2]) / cam.axis[2]
                pen = QPen(edge, 1.0, Qt.DashLine)
                p.setPen(pen)
                self._seg(p, cam.C, hit)

    def _draw_cameras(self, p: QPainter):
        self._cam_screen = []
        size = 0.035 * self.dist
        for cam in sorted(self.scene.cameras, key=lambda c: -float(self._cam(c.C)[2])):
            # ground truth: hollow ring and a connector to the calibrated centre
            if self.show_gt and cam.gt is not None:
                g = self._pt(cam.gt)
                if g is not None:
                    p.setPen(QPen(GT_COLOR, 1.0, Qt.DotLine))
                    self._seg(p, cam.gt, cam.C)
                    p.setPen(QPen(GT_COLOR, 1.6))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(g, 8, 8)
            # camera body: a small box oriented like the camera
            A = cam.A
            r, u, a = A[0], A[1], A[2]
            hw, hh, dep = size * 0.55, size * 0.4, size * 0.9
            back = [cam.C - a * dep + sx * hw * r + sy * hh * u for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            front = [cam.C + sx * hw * 0.6 * r + sy * hh * 0.6 * u for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            faces = [back, front] + [[back[i], back[(i + 1) % 4], front[(i + 1) % 4], front[i]] for i in range(4)]
            faces.sort(key=lambda f: -float(np.mean(self._cam(np.array(f))[:, 2])))
            body = QColor(cam.color).darker(160)
            for face in faces:
                poly = self._poly(np.array(face))
                if poly is not None:
                    p.setPen(QPen(cam.color, 1.0))
                    p.setBrush(body)
                    p.drawPolygon(poly)
            c = self._pt(cam.C)
            if c is not None:
                p.setPen(QPen(QColor("#0A1217"), 1.2))
                p.setBrush(cam.color)
                p.drawEllipse(c, 4.5, 4.5)
                self._cam_screen.append((c, cam))

    def _draw_axes(self, p: QPainter):
        s = self.scene
        x0, x1, y0, y1 = s.glass_xy
        L = 0.18 * max(x1 - x0, y1 - y0)
        o = np.array([0.0, 0.0, s.z_top])
        self._axis_tips = []
        for name, d in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
            tip = o + L * np.array(d, float)
            halo = QPen(HALO, 5.5)
            halo.setCapStyle(Qt.RoundCap)
            p.setPen(halo)
            self._seg(p, o, tip)
            pen = QPen(AXIS[name], 2.8)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            self._seg(p, o, tip)
            a, b = self._pt(o), self._pt(tip)
            if a is not None and b is not None:
                self._arrowhead(p, a, b, AXIS[name])
                self._axis_tips.append((name, b))
        po = self._pt(o)
        if po is not None:
            p.setPen(QPen(QColor("#0A1217"), 1.2))
            p.setBrush(QColor("#F5F7F8"))
            p.drawEllipse(po, 3.5, 3.5)

    def _arrowhead(self, p: QPainter, a: QPointF, b: QPointF, col: QColor):
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = math.hypot(dx, dy)
        if n < 6:
            return
        ux, uy = dx / n, dy / n
        L, W = 12.0, 5.5
        tri = QPolygonF([b, QPointF(b.x() - L * ux + W * uy, b.y() - L * uy - W * ux),
                         QPointF(b.x() - L * ux - W * uy, b.y() - L * uy + W * ux)])
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(tri)

    def _text(self, p: QPainter, pos: QPointF, text: str, col: QColor, size: float = 9.0, bold=False):
        f = QFont(p.font())
        f.setPointSizeF(size)
        f.setBold(bold)
        path = QPainterPath()
        path.addText(pos, f, text)
        p.setPen(QPen(HALO, 3.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPath(path)

    def _draw_labels(self, p: QPainter):
        if self._cam_screen:
            mx = sum(c.x() for c, _ in self._cam_screen) / len(self._cam_screen)
            my = sum(c.y() for c, _ in self._cam_screen) / len(self._cam_screen)
            fm_w = 46
            for c, cam in self._cam_screen:
                dx, dy = c.x() - mx, c.y() - my
                n = math.hypot(dx, dy)
                ux, uy = (dx / n, dy / n) if n > 1 else (0.7, -0.7)
                x = c.x() + 14 * ux + (0 if ux >= 0 else -fm_w)
                y = c.y() + 14 * uy + (12 if uy > 0.3 else (-2 if uy < -0.3 else 4))
                self._text(p, QPointF(x, y), f"Cam {cam.cid}", cam.color, 9.5, True)
        for name, b in getattr(self, "_axis_tips", []):
            self._text(p, QPointF(b.x() + 6, b.y() - 4), name, AXIS[name], 10, True)
        s = self.scene
        x0, x1, y0, y1 = s.glass_xy
        corner = self._pt((x1, y0, s.z_top))
        if corner is not None:
            t = f"glass {s.thickness:g} mm" if s.thickness else "glass"
            self._text(p, QPointF(corner.x() + 6, corner.y() + 14), t, TEXT_DIM, 8.5)

    def _draw_triad(self, p: QPainter):
        """Orientation of X, Y, Z in the bottom-left corner."""
        ox, oy, L = 44.0, self.height() - 40.0, 24.0
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 18, 23, 150))
        p.drawEllipse(QPointF(ox, oy), 33, 33)
        items = []
        for name, d in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
            v = np.array(d, float)
            items.append((float(v @ self._f), name, float(v @ self._r), float(v @ self._u)))
        for _, name, sx, sy in sorted(items, reverse=True):
            b = QPointF(ox + L * sx, oy - L * sy)
            pen = QPen(AXIS[name], 2.0)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(ox, oy), b)
            self._text(p, QPointF(b.x() + (3 if sx >= 0 else -10), b.y() + (4 if sy <= 0 else -2)),
                       name, AXIS[name], 8, True)

    def _draw_legend(self, p: QPainter):
        s = self.scene
        rows = [("cam", "Calibrated camera")]
        if self.show_cones:
            rows.append(("cone", "View cone, footprint on glass"))
        if self.show_gt and any(c.gt is not None for c in s.cameras):
            rows.append(("gt", "True camera (ground truth)"))
        if self.show_particles and len(s.particles):
            rows.append(("pt", f"Particles ({len(s.particles)})"))
        rows.append(("glass", f"Glass, grid {s.grid_step:g} mm"))
        x, y = self.width() - 214.0, 14.0
        h = 12 + 19 * len(rows)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 18, 23, 170))
        p.drawRoundedRect(QRectF(x - 10, y - 4, 214, h), 6, 6)
        f = QFont(p.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        for i, (kind, text) in enumerate(rows):
            cy = y + 12 + 19 * i
            cx = x + 6
            first = s.cameras[0].color
            if kind == "cam":
                p.setPen(QPen(QColor("#0A1217"), 1))
                p.setBrush(first)
                p.drawEllipse(QPointF(cx, cy - 4), 4.5, 4.5)
            elif kind == "cone":
                c = QColor(first)
                c.setAlpha(60)
                p.setPen(QPen(first, 1.2))
                p.setBrush(c)
                p.drawPolygon(QPolygonF([QPointF(cx, cy - 10), QPointF(cx - 6, cy + 1), QPointF(cx + 6, cy + 1)]))
            elif kind == "gt":
                p.setPen(QPen(GT_COLOR, 1.4))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(cx, cy - 4), 5, 5)
            elif kind == "pt":
                p.setPen(Qt.NoPen)
                p.setBrush(PARTICLE)
                p.drawEllipse(QPointF(cx, cy - 4), 2.6, 2.6)
            else:
                p.setPen(QPen(GLASS_EDGE, 1))
                p.setBrush(GLASS_FILL)
                p.drawRect(QRectF(cx - 7, cy - 8, 14, 8))
            p.setPen(TEXT)
            p.drawText(QPointF(cx + 14, cy), text)

    # ------------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        self._drag = (e.position(), e.buttons(), e.modifiers(), self.az, self.el, self.target.copy())
        QToolTip.hideText()

    def mouseMoveEvent(self, e):
        if self._drag is None or not self.scene:
            self._hover(e)
            return
        pos0, btn, mods, az0, el0, tgt0 = self._drag
        dx, dy = e.position().x() - pos0.x(), e.position().y() - pos0.y()
        pan = (btn & (Qt.RightButton | Qt.MiddleButton)) or (mods & Qt.ShiftModifier)
        if pan:
            _, r, u, _ = self._basis()
            k = 2 * self.dist * math.tan(self.fov / 2) / max(self.height(), 1)
            self.target = tgt0 - r * dx * k + u * dy * k
        else:
            self.az = az0 - dx * 0.008
            self.el = max(math.radians(-89.5), min(math.radians(89.5), el0 + dy * 0.008))
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self.set_preset("3D")

    def wheelEvent(self, e):
        if not self.scene:
            return
        f = 0.87 if e.angleDelta().y() > 0 else 1 / 0.87
        self.dist = max(1.0, self.dist * f)
        self.update()

    def _hover(self, e):
        pos = e.position()
        best = None
        for c, cam in self._cam_screen:
            d = math.hypot(c.x() - pos.x(), c.y() - pos.y())
            if d < 14 and (best is None or d < best[0]):
                best = (d, cam)
        if best is None:
            QToolTip.hideText()
            self.setCursor(Qt.ArrowCursor)
            return
        cam = best[1]
        s = self.scene
        X, Y, Z = cam.C
        lines = [f"<b>Camera {cam.cid}</b>",
                 f"Position: X {X:.1f}, Y {Y:.1f}, Z {Z:.1f} mm",
                 f"Height above glass: {Z - s.z_top:.1f} mm",
                 f"Tilt from vertical: {cam.tilt_deg():.1f}°",
                 f"Focal length: {cam.c:.1f} px"]
        if cam.axis[2] < -1e-6:
            hit = cam.C + cam.axis * (s.z_top - Z) / cam.axis[2]
            lines.append(f"Line of sight to glass: {np.linalg.norm(hit - cam.C):.1f} mm")
        if cam.gt is not None:
            dlt = cam.C - cam.gt
            lines.append(f"Offset from true camera: {np.linalg.norm(dlt):.1f} mm "
                         f"(height {dlt[2]:+.1f} mm)")
        self.setCursor(Qt.PointingHandCursor)
        QToolTip.showText(e.globalPosition().toPoint(), "<br>".join(lines), self)


class Rig3DPanel(QWidget):
    """Toolbar + view + one line of scene facts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(0)
        self.view = Rig3DView()
        for name, tip in (("3D", "Perspective from above at an angle"), ("Top", "Look straight down at the glass"),
                          ("Front", "X to the right, Z up"), ("Side", "Y to the right, Z up")):
            b = QPushButton(name)
            b.setObjectName("seg")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, n=name: self.view.set_preset(n))
            bar.addWidget(b)
        bar.addSpacing(16)
        self.boxes = {}
        for key, text in (("show_particles", "Particles"), ("show_cones", "View cones"),
                          ("show_gt", "Ground truth"), ("show_labels", "Labels")):
            cb = QCheckBox(text)
            cb.setChecked(True)
            cb.toggled.connect(lambda on, k=key: (setattr(self.view, k, on), self.view.update()))
            self.boxes[key] = cb
            bar.addWidget(cb)
            bar.addSpacing(10)
        bar.addStretch(1)
        lay.addLayout(bar)
        lay.addWidget(self.view, 1)
        self.facts = QLabel("")
        self.facts.setObjectName("help")
        lay.addWidget(self.facts)

    def load(self, exp_dir: str):
        try:
            s = load_scene(exp_dir)
        except SceneError as e:
            self.view.set_scene(None, str(e))
            self.facts.setText("")
            for cb in self.boxes.values():
                cb.setEnabled(False)
            return
        for cb in self.boxes.values():
            cb.setEnabled(True)
        has_gt = any(c.gt is not None for c in s.cameras)
        self.boxes["show_gt"].setEnabled(has_gt)
        self.boxes["show_particles"].setEnabled(len(s.particles) > 0)
        self.view.set_scene(s)
        parts = [f"{len(s.cameras)} cameras", f"{len(s.particles)} particles",
                 f"glass top at Z = {s.z_top:g} mm" + (f", {s.thickness:g} mm thick" if s.thickness else ""),
                 "origin and axes from the calibration's glass frame"]
        if has_gt:
            parts.append(f"true cameras from {s.gt_source}, placed by rotation about Z and horizontal shift only")
        self.facts.setText("  ·  ".join(parts))
