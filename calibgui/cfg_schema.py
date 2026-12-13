"""
Schema of multicamselfcal.cfg as read by CommonCfgAndIO/CalibrationSystem.py,
the default template, and the config check that runs before a calibration.

Single authority: the form, the default file and the checks all read FIELDS.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .cfg_doc import CfgDoc


@dataclass(frozen=True)
class Field:
    section: str
    key: str
    kind: str                 # str | int | float | bool | ints | floats | choice
    default: str              # value used by the pipeline when the key is absent
    label: str
    help: str = ""
    core: bool = True         # core = written to a new default file; else "advanced"
    choices: tuple = ()
    group: str = ""           # sub-heading inside the section


F = Field
FIELDS: list[Field] = [
    # ---------------------------------------------------------------- Files
    F("Files", "Basename", "str", "", "Camera file base name",
      "Prefix of per-camera files: <basename><n>.rad, <basename><n>.cal"),
    F("Files", "Image-Extension", "str", "jpg", "Image extension", "Without the dot, e.g. tif"),
    # --------------------------------------------------------------- Images
    F("Images", "Subpix", "float", "0.5", "Sub-pixel step", "Legacy point-finding grid step"),
    # ---------------------------------------------------------- Calibration
    F("Calibration", "Num-Cameras", "int", "4", "Number of cameras", group="Cameras"),
    F("Calibration", "Cameras_to_use", "ints", "", "Cameras to use",
      "1-based list, e.g. 1 2 3 4. Empty = all cameras", core=False, group="Cameras"),
    F("Calibration", "Num-Projectors", "int", "0", "Number of projectors", group="Cameras"),
    F("Calibration", "Initial-Tolerance", "float", "10", "RANSAC tolerance (px)", group="Outlier handling"),
    F("Calibration", "Min-Points-Value", "int", "30", "Minimum points per camera", group="Outlier handling"),
    F("Calibration", "N-Tuples", "int", "3", "Minimum cameras per point", group="Outlier handling"),
    F("Calibration", "Num-Cameras-Fill", "int", "4", "Cameras needed to fill a point", group="Outlier handling"),
    F("Calibration", "Use-Nth-Frame", "int", "1", "Use every n-th frame", group="Outlier handling"),
    F("Calibration", "Do-Global-Iterations", "bool", "0", "Global iterations", group="Iterations"),
    F("Calibration", "Global-Iteration-Max", "int", "5", "Maximum iterations", group="Iterations"),
    F("Calibration", "Global-Iteration-Threshold", "float", "0.5", "Iteration threshold (px)", group="Iterations"),
    F("Calibration", "Do-Bundle-Adjustment", "bool", "1", "Bundle adjustment", group="Iterations"),
    F("Calibration", "Undo-Radial", "bool", "0", "Undo lens distortion",
      "Uses the .rad files", group="Lens model"),
    F("Calibration", "Square-Pixels", "bool", "1", "Square pixels", group="Lens model"),
    F("Calibration", "Nonlinear-Parameters", "floats", "50 0 1 0 0 0", "Nonlinear parameters",
      "Six numbers", group="Lens model"),
    F("Calibration", "Nonlinear-Update", "ints", "1 0 1 0 0 0", "Nonlinear update flags",
      "Six 0/1 flags", group="Lens model"),
    F("Calibration", "Selfcal-Radial", "bool", "0", "Estimate lens distortion (RadialBA)",
      "In-air run only: needs no [Multimedia] section and no .rad files in the folder. "
      "Writes <basename>N.selfcal.rad", group="Lens model"),
    F("Calibration", "Selfcal-Radial-Terms", "int", "2", "Radial terms", "2 = k1 and k2",
      core=False, group="Lens model"),
    F("Calibration", "Selfcal-Radial-Centre", "bool", "1", "Estimate the distortion centre",
      core=False, group="Lens model"),
    F("Calibration", "Selfcal-Radial-Method", "choice", "ba", "Distortion method",
      "ba = RadialBA; goradf = the older MATLAB method", choices=("ba", "goradf"), core=False, group="Lens model"),
    F("Calibration", "Align-Existing", "str", "0", "Ground-truth file",
      "File name inside the experiment folder; 0 = none. Diagnostics only, never used by the solver",
      group="Diagnostics"),
    # ----------------------------------------------------------- Multimedia
    F("Multimedia", "N1", "float", "1.0", "n1, camera side (air)", group="Refraction stack"),
    F("Multimedia", "N2", "floats", "1.0", "n2, glass", "One value per glass layer", group="Refraction stack"),
    F("Multimedia", "D", "floats", "0.0", "Glass thickness (mm)", "One value per glass layer", group="Refraction stack"),
    F("Multimedia", "N3", "float", "1.0", "n3, object side (water)", group="Refraction stack"),
    F("Multimedia", "Z-Glass-Top", "float", "0.0", "Z of glass top (mm)", group="Refraction stack"),
    F("Multimedia", "Camera-Glass-Distance", "str", "0", "Camera-glass distance (mm)",
      "A number in mm, or 'auto' to derive it from the line-of-sight distances", group="Metric anchor"),
    F("Multimedia", "LUT-nR", "int", "80", "LUT radial samples", group="Refraction LUT"),
    F("Multimedia", "LUT-nZp", "int", "80", "LUT depth samples", group="Refraction LUT"),
    F("Multimedia", "LUT-R-Max", "float", "0", "LUT max radius (mm)", "0 = legacy: half the image width", group="Refraction LUT"),
    F("Multimedia", "LUT-Zp-Max", "float", "300", "LUT max depth (mm)", group="Refraction LUT"),
    F("Multimedia", "BA-Mode", "choice", "alternate", "Bundle-adjustment mode",
      choices=("alternate", "joint", "camera-then-joint"), group="Bundle adjustment"),
    F("Multimedia", "BA-All-Particles", "bool", "0", "All particles in the BA",
      "With a seed radius: central particles seed, all particles refine", group="Bundle adjustment"),
    F("Multimedia", "BA-Params", "str", "", "Optimised camera parameters",
      "Names from X0 Y0 Z0 omega phi kappa c xh yh. Empty = the 6 exterior parameters",
      core=False, group="Bundle adjustment"),
    F("Multimedia", "Seed-Max-Radius", "float", "0", "Seed radius (px)", "0 = off", group="Seed"),
    F("Multimedia", "Seed-Subset-Fraction", "float", "1.0", "Seed subset fraction", "0.3 to 1.0", group="Seed"),
    F("Multimedia", "Seed-Radius-Schedule", "str", "1.0, 1.0, 1.0, 1.5, 1.75", "Seed radius schedule",
      "Multipliers of the seed radius for successive iterations", core=False, group="Seed"),
    F("Multimedia", "Seed-Twin-Repair", "bool", "1", "Repair mirror-twin seeds", core=False, group="Seed"),
    F("Multimedia", "LOS-Tolerance-Mm", "float", "10", "Line-of-sight tolerance (mm)",
      "Raise it if the hand measurement is poorer than about ±5 mm", group="Checks"),
    F("Multimedia", "Handover-Complete-Frac", "float", "0.99", "Particles the handover must place",
      "Share of all particles; 0 = rule off", core=False, group="Checks"),
    F("Multimedia", "Lens-Distortion-From", "str", "", "Lens distortion from in-air run",
      "Folder of the in-air run with <basename>N.selfcal.rad, absolute or relative to this folder. "
      "Empty = off", group="Intrinsics"),
    F("Multimedia", "Intrinsics", "choice", "rad", "Intrinsics source",
      "rad = from .rad files; estimate = no .rad values used", choices=("rad", "estimate"),
      group="Intrinsics"),
    F("Multimedia", "Focal-Start-Px", "float", "0", "Focal length start (px)", "0 = from the seed", core=False, group="Intrinsics"),
    F("Multimedia", "PP-Prior-Sigma-Px", "float", "8", "Principal-point prior sigma (px)", core=False, group="Intrinsics"),
    F("Multimedia", "Dist-Weight-Final", "float", "40", "Final distance weight (px/mm)", core=False, group="Final stages"),
    F("Multimedia", "Dist-Misfit-Max", "float", "4", "Misfit bound (mm)", core=False, group="Final stages"),
    F("Multimedia", "LOS-Sigma-Final-Mm", "float", "0", "Line-of-sight sigma (mm)", "0 = check only", core=False, group="Final stages"),
    F("Multimedia", "Handover-Max-Reproj-Px", "float", "1", "Handover reprojection limit (px)", core=False, group="Final stages"),
    F("Multimedia", "Derefract-Max-Shift-Px", "float", "0", "De-refraction shift guard (px)", "0 = off", core=False, group="Final stages"),
]

SECTION_TITLES = {
    "Files": "Files",
    "Images": "Images",
    "Calibration": "Calibration",
    "Multimedia": "Refraction (air / glass / water)",
    "CameraGeometry": "Camera geometry",
}

# values written into a NEW default file (override Field.default where they differ)
TEMPLATE_VALUES = {
    ("Files", "Basename"): "cam",
    ("Files", "Image-Extension"): "tif",
    ("Calibration", "Do-Global-Iterations"): "1",
    ("Calibration", "Global-Iteration-Max"): "25",
    ("Calibration", "Num-Cameras-Fill"): "2",
    ("Calibration", "Undo-Radial"): "1",
    ("Multimedia", "N2"): "1.46",
    ("Multimedia", "D"): "5.0",
    ("Multimedia", "N3"): "1.33",
    ("Multimedia", "Camera-Glass-Distance"): "auto",
    ("Multimedia", "LUT-Zp-Max"): "450",
    ("Multimedia", "LUT-nZp"): "240",
    ("Multimedia", "LUT-R-Max"): "900",
    ("Multimedia", "LUT-nR"): "383",
    ("Multimedia", "Seed-Max-Radius"): "150",
    ("Multimedia", "Seed-Subset-Fraction"): "0.8",
    ("Multimedia", "BA-All-Particles"): "1",
    ("Multimedia", "BA-Mode"): "camera-then-joint",
}


def missing_rad_files(exp_dir: str | None, num_cameras: int, basename: str = "cam") -> list[str]:
    """Names of the per-camera .rad files that are NOT in the experiment folder."""
    names = [f"{basename}{i}.rad" for i in range(1, num_cameras + 1)]
    if not exp_dir or not os.path.isdir(exp_dir):
        return names
    return [n for n in names if not _find_file(exp_dir, n)]


AIR_VALUES = {             # in-air RadialBA run: pinhole path, distortion estimated
    ("Calibration", "Selfcal-Radial"): "1",
    ("Calibration", "Undo-Radial"): "0",
    ("Calibration", "Global-Iteration-Max"): "5",
}


def default_text(num_cameras: int = 4, intrinsics: str = "rad", kind: str = "water") -> str:
    """A complete, commented default multicamselfcal.cfg.

    intrinsics: 'rad' (per-camera .rad files exist) or 'estimate' (they do not).
    kind: 'water' (refraction run) or 'air' (in-air lens-distortion run: no
    [Multimedia] / [CameraGeometry], Selfcal-Radial on)."""
    air = kind == "air"
    out, cur = [], None
    for f in FIELDS:
        if not f.core:
            continue
        if air and f.section == "Multimedia":
            continue
        if f.section != cur:
            if out:
                out.append("")
            out.append(f"[{f.section}]")
            cur = f.section
        val = TEMPLATE_VALUES.get((f.section, f.key), f.default)
        if (f.section, f.key) == ("Calibration", "Num-Cameras"):
            val = str(num_cameras)
        if (f.section, f.key) == ("Multimedia", "Intrinsics"):
            val = intrinsics
        if air:
            val = AIR_VALUES.get((f.section, f.key), val)
        sep = ": " if f.section in ("Files", "Images", "Calibration") else " = "
        out.append(f"{f.key}{sep}{val}")
    out += ["", "[CameraGeometry]",
            "# 0-based camera indices. Distances in mm, hand-measured.",
            "# Weight is fixed in code (not read from here).",
            "CyclicOrder = " + ", ".join(str(i) for i in range(num_cameras)),
            "# Dist-i-j = centre-to-centre distance between cameras i and j",
            "# LOS-i    = distance from camera i to the glass along its line of sight"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def parse_value(kind: str, raw: str):
    """Return the parsed value or raise ValueError."""
    raw = raw.strip()
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    if kind == "bool":
        if raw.lower() in _TRUE:
            return True
        if raw.lower() in _FALSE:
            return False
        raise ValueError("expected 0 or 1")
    if kind == "ints":
        return [int(x) for x in raw.split()]
    if kind == "floats":
        return [float(x) for x in raw.split()]
    return raw


def num_cameras(doc: CfgDoc) -> int:
    try:
        return int(doc.get("Calibration", "Num-Cameras", "4"))
    except ValueError:
        return 4


def geometry(doc: CfgDoc):
    """-> (dists {(i,j): str}, los {i: str}, cyclic_order str)."""
    dists, los, order = {}, {}, ""
    for key in doc.keys("CameraGeometry"):
        k = key.lower()
        val = doc.get("CameraGeometry", key, "")
        m = re.fullmatch(r"dist-(\d+)-(\d+)", k)
        if m:
            i, j = sorted((int(m.group(1)), int(m.group(2))))
            dists[(i, j)] = val
        m = re.fullmatch(r"los-(\d+)", k)
        if m:
            los[int(m.group(1))] = val
        if k == "cyclicorder":
            order = val
    return dists, los, order


# ---------------------------------------------------------------------------
# Config check
# ---------------------------------------------------------------------------
ERROR, WARN, INFO, OK = "error", "warning", "info", "ok"


def _find_file(folder: str, name: str):
    """Case-insensitive lookup (Windows semantics on any OS)."""
    try:
        for f in os.listdir(folder):
            if f.lower() == name.lower():
                return os.path.join(folder, f)
    except OSError:
        pass
    return None


def _load_matrix(path: str):
    return np.loadtxt(path, ndmin=2)


def check(doc: CfgDoc, exp_dir: str | None = None) -> list[tuple[str, str]]:
    """Return [(level, message)], most severe problems first."""
    res: list[tuple[str, str]] = []
    add = lambda lvl, msg: res.append((lvl, msg))

    # ---- sections ---------------------------------------------------------
    for sec in ("Files", "Calibration"):
        if not doc.has_section(sec):
            add(ERROR, f"Section [{sec}] is missing.")
    has_mm = doc.has_section("Multimedia")
    if not has_mm:
        if (doc.get("Calibration", "Selfcal-Radial") or "0").strip().lower() in _TRUE:
            add(INFO, "No [Multimedia] section: an in-air run, as Selfcal-Radial needs.")
        else:
            add(WARN, "No [Multimedia] section: the run uses the plain pinhole model, without refraction correction.")

    # ---- value types ------------------------------------------------------
    vals: dict[tuple[str, str], object] = {}
    for f in FIELDS:
        raw = doc.get(f.section, f.key)
        if raw is None or raw.strip() == "":
            continue
        if (f.section, f.key) == ("Multimedia", "Camera-Glass-Distance") and raw.strip().lower() == "auto":
            vals[(f.section, f.key)] = "auto"
            continue
        try:
            kind = "float" if f.key == "Camera-Glass-Distance" else f.kind
            v = parse_value(kind, raw)
        except ValueError:
            add(ERROR, f"[{f.section}] {f.key} = '{raw}' is not a valid {f.kind}.")
            continue
        if f.kind == "choice" and str(v).lower() not in f.choices:
            add(ERROR, f"[{f.section}] {f.key} = '{raw}': allowed values are {', '.join(f.choices)}.")
            continue
        vals[(f.section, f.key)] = v
    g = lambda s, k, d=None: vals.get((s, k), d)

    if not (doc.get("Files", "Basename") or "").strip():
        add(ERROR, "[Files] Basename is empty.")

    M = g("Calibration", "Num-Cameras", 4)
    if isinstance(M, int) and M < 3:
        add(ERROR, f"Num-Cameras = {M}: self-calibration needs at least 3 cameras.")
    cams_used = g("Calibration", "Cameras_to_use") or (list(range(1, M + 1)) if isinstance(M, int) else [])
    n_used = len(cams_used)

    for key, n in (("Nonlinear-Parameters", 6), ("Nonlinear-Update", 6)):
        v = g("Calibration", key)
        if v is not None and len(v) != n:
            add(ERROR, f"[Calibration] {key} needs {n} numbers, found {len(v)}.")
    nt = g("Calibration", "N-Tuples", 3)
    if isinstance(nt, int) and isinstance(M, int) and nt > n_used:
        add(ERROR, f"N-Tuples = {nt} is larger than the number of cameras in use ({n_used}).")

    # ---- multimedia ---------------------------------------------------------
    dists, los, order = geometry(doc)
    if has_mm:
        n2, d = g("Multimedia", "N2", [1.0]), g("Multimedia", "D", [0.0])
        if len(n2) != len(d):
            add(ERROR, f"N2 has {len(n2)} value(s) but D has {len(d)}: one thickness per glass layer.")
        for k in ("N1", "N3"):
            v = g("Multimedia", k, 1.0)
            if v < 1.0:
                add(ERROR, f"[Multimedia] {k} = {v}: a refractive index cannot be below 1.")
        refr = any(abs(x - 1.0) > 1e-9 for x in [g("Multimedia", "N1", 1.0), g("Multimedia", "N3", 1.0), *n2])
        if not refr:
            add(WARN, "All refractive indices are 1.0: refraction correction is switched off.")
        cgd = g("Multimedia", "Camera-Glass-Distance")
        n_los = sum(1 for v in los.values() if _pos(v))
        n_d = sum(1 for v in dists.values() if _pos(v))
        if cgd == "auto":
            if n_los < 3 or n_d < 3:
                add(ERROR, f"Camera-Glass-Distance = auto needs at least 3 LOS-i and 3 Dist-i-j values "
                           f"(found {n_los} and {n_d}).")
        elif refr and (cgd is None or cgd <= 0):
            add(ERROR, "Camera-Glass-Distance is missing: it is the metric anchor (scale, origin, orientation).")
        for k in ("LUT-nR", "LUT-nZp"):
            v = g("Multimedia", k)
            if v is not None and v < 2:
                add(ERROR, f"[Multimedia] {k} = {v}: needs at least 2 samples.")
        frac = g("Multimedia", "Seed-Subset-Fraction")
        if frac is not None and not 0.3 <= frac <= 1.0:
            add(WARN, f"Seed-Subset-Fraction = {frac} is clamped by the pipeline to the range 0.3 to 1.0.")

    if has_mm and g("Calibration", "Selfcal-Radial", False):
        add(WARN, "Selfcal-Radial only runs without [Multimedia] (the in-air run); it is ignored here. "
                  "Use Lens-Distortion-From to bring its result into this water run.")

    # ---- camera geometry ----------------------------------------------------
    if isinstance(M, int) and M >= 2:
        for (i, j), v in dists.items():
            if i >= n_used or j >= n_used:
                add(ERROR, f"Dist-{i}-{j}: camera index out of range (indices are 0 to {n_used - 1}).")
            elif not _pos(v):
                add(WARN, f"Dist-{i}-{j} = '{v}' is not a positive number and is ignored.")
        missing = [f"{i}-{j}" for i, j in combinations(range(n_used), 2) if not _pos(dists.get((i, j), ""))]
        if has_mm and missing:
            lvl = WARN if len(missing) < n_used * (n_used - 1) // 2 else WARN
            add(lvl, "Inter-camera distances missing for pairs: " + ", ".join(missing)
                + ". Without them the camera scale is unconstrained.")
        if order.strip():
            try:
                o = [int(x) for x in re.split(r"[,\s]+", order.strip()) if x]
                if sorted(o) != list(range(n_used)):
                    add(ERROR, f"CyclicOrder = {order}: must list every camera index 0 to {n_used - 1} once.")
            except ValueError:
                add(ERROR, f"CyclicOrder = '{order}' is not a list of integers.")
        elif has_mm and dists:
            add(WARN, "CyclicOrder is empty: mirror-image solutions cannot be detected.")
        miss_los = [str(i) for i in range(n_used) if not _pos(los.get(i, ""))]
        if has_mm and miss_los:
            add(INFO, "No line-of-sight distance for camera(s) " + ", ".join(miss_los)
                + ": the camera-glass validity check skips them.")

    # ---- experiment folder --------------------------------------------------
    if exp_dir:
        if not os.path.isdir(exp_dir):
            add(ERROR, f"Experiment folder does not exist: {exp_dir}")
        else:
            _check_data(add, exp_dir, doc, n_used, cams_used, g, has_mm)

    order_key = {ERROR: 0, WARN: 1, INFO: 2}
    res.sort(key=lambda r: order_key[r[0]])
    if not any(r[0] == ERROR for r in res):
        res.append((OK, "No blocking problems found."))
    return res


def _pos(v) -> bool:
    try:
        return float(v) > 0
    except (TypeError, ValueError):
        return False


def _check_data(add, exp_dir, doc, n_used, cams_used, g, has_mm):
    pts, idm = _find_file(exp_dir, "points.dat"), _find_file(exp_dir, "IdMat.dat")
    if not pts:
        add(ERROR, "points.dat not found in the experiment folder. Run the Points step first.")
    if not idm:
        add(ERROR, "IdMat.dat not found in the experiment folder. Run the Points step first.")
    if pts and idm:
        try:
            P, I = _load_matrix(pts), _load_matrix(idm)
        except Exception as e:                                   # noqa: BLE001
            add(ERROR, f"Cannot read points.dat / IdMat.dat: {e}")
            return
        if P.shape[0] % 3:
            add(ERROR, f"points.dat has {P.shape[0]} rows: must be a multiple of 3.")
        elif P.shape[0] // 3 != n_used:
            add(ERROR, f"points.dat holds {P.shape[0] // 3} cameras but the config uses {n_used}. "
                       f"Set Num-Cameras to {P.shape[0] // 3}.")
        if I.shape[0] != P.shape[0] // 3 or I.shape[1] != P.shape[1]:
            add(ERROR, f"IdMat.dat is {I.shape[0]}x{I.shape[1]} but points.dat implies "
                       f"{P.shape[0] // 3}x{P.shape[1]}.")
        else:
            step = max(int(g("Calibration", "Use-Nth-Frame", 1) or 1), 1)
            cpf = I[:, ::step].sum(axis=0)
            nt = int(g("Calibration", "N-Tuples", 3) or 3)
            usable = int((cpf >= nt).sum())
            per_cam = I[:, ::step].sum(axis=1).astype(int)
            minpts = int(g("Calibration", "Min-Points-Value", 30) or 30)
            add(INFO, f"Data: {I.shape[0]} cameras, {I.shape[1]} frames, {usable} frames seen by at least {nt} cameras.")
            if usable < 100:
                add(WARN, f"Only {usable} usable frames. Calibration quality needs several hundred.")
            low = [f"camera {i + 1} ({n})" for i, n in enumerate(per_cam) if n < minpts]
            if low:
                add(ERROR, "Fewer points than Min-Points-Value in: " + ", ".join(low) + ".")
        res_f = _find_file(exp_dir, "Res.dat")
        if not res_f:
            add(WARN, "Res.dat not found: the pipeline falls back to a 640x480 image size.")
        else:
            try:
                R = _load_matrix(res_f)
                if R.shape != (P.shape[0] // 3, 2):
                    add(ERROR, f"Res.dat is {R.shape[0]}x{R.shape[1]}, expected {P.shape[0] // 3}x2.")
            except Exception as e:                               # noqa: BLE001
                add(ERROR, f"Cannot read Res.dat: {e}")

    base = (doc.get("Files", "Basename") or "").strip()
    mode = str(g("Multimedia", "Intrinsics", "rad")).lower() if has_mm else "rad"
    rad_missing = [f"{base}{c}.rad" for c in cams_used if not _find_file(exp_dir, f"{base}{c}.rad")]
    selfcal = bool(g("Calibration", "Selfcal-Radial", False))
    if selfcal and not has_mm:
        rad_here = [f"{base}{c}.rad" for c in cams_used if _find_file(exp_dir, f"{base}{c}.rad")]
        if rad_here:
            add(ERROR, "Selfcal-Radial is skipped when .rad files are in the folder (" + ", ".join(rad_here)
                + "). Move them out of this in-air folder.")
        else:
            add(INFO, f"In-air lens-distortion run: writes {base}N.selfcal.rad here, for the water run's "
                      "Lens-Distortion-From.")
        rad_missing = []                       # no .rad is exactly what this run needs
    ldf = (doc.get("Multimedia", "Lens-Distortion-From") or "").strip() if has_mm else ""
    if ldf:
        d = os.path.normpath(ldf if os.path.isabs(ldf) else os.path.join(exp_dir, ldf))
        if not os.path.isdir(d):
            add(ERROR, f"Lens-Distortion-From folder not found: {d}")
        else:
            miss = [f"{base}{c}.selfcal.rad" for c in cams_used if not _find_file(d, f"{base}{c}.selfcal.rad")]
            if miss:
                add(ERROR, "Lens-Distortion-From: missing " + ", ".join(miss)
                    + ". Run the in-air calibration with Selfcal-Radial first.")
            else:
                add(INFO, "Lens distortion comes from the in-air run in " + d + ".")
    if mode == "estimate":
        add(INFO, "Intrinsics = estimate: .rad files are not used"
            + ("; lens distortion from the in-air run." if ldf else "; lens distortion is assumed zero."))
    elif rad_missing:
        add(WARN, "Intrinsics come from .rad files, but these are missing: " + ", ".join(rad_missing)
            + ". Set Intrinsics = estimate, or provide the files.")
    if g("Calibration", "Undo-Radial", False) and rad_missing and mode != "estimate":
        add(WARN, "Undo-Radial is on but .rad files are missing: distortion cannot be removed.")

    ae = (doc.get("Calibration", "Align-Existing") or "0").strip()
    if ae.lower() not in ("0", "false", "no", "off", "none", ""):
        if _find_file(exp_dir, ae) or os.path.isfile(ae):
            add(INFO, f"Ground-truth file '{ae}' found: alignment diagnostics will be produced.")
        else:
            add(WARN, f"Align-Existing = {ae}, but that file is not in the experiment folder.")
