"""
Bottom-line summary of a GoCal_derefract run, parsed from its console log.

The pipeline code is untouched; these patterns follow the lines it prints:
    BEST result ...: iteration 6 with misfit=0.41mm reproj=0.68px
    [polish] ACCEPTED: misfit 0.41 -> 0.06 mm, reproj 0.68 -> 0.396 px, ...
    FINAL OUTPUTS for the returned solution (iteration 6, polished):
    All points: mean  0.49 pixels, std is 0.27  |  RMS per axis 0.396 px ...
    [los] ... cam1 481.7 vs 487.4 mm (+5.7) ... -> OK (tolerance +-20 mm)
    RUN VERDICT: CONVERGED - calibration usable
    TOTAL RUNTIME                :   456.98 s   (7.62 min)
"""
from __future__ import annotations

import re

_NUM = r"([-+]?\d+(?:\.\d+)?)"

FIGURES = [
    ("reprerrors.png", "Error per camera (mean, std)"),
    ("reprerrors_bars.png", "Error per camera (bars)"),
    ("reproj_history.png", "Reprojection history"),
    ("alignment_comparison.png", "Ground-truth alignment"),
]


def _last(pattern, text, flags=0):
    hits = list(re.finditer(pattern, text, flags))
    return hits[-1] if hits else None


def parse_log(text: str) -> dict:
    s: dict = {"verdict": None, "finished": False}

    m = _last(r"RUN VERDICT:\s*(NOT CONVERGED|CONVERGED)", text)
    if m:
        s["verdict"] = m.group(1)

    m = _last(r"BEST result.*?iteration (\d+) with misfit=(\S+?)mm reproj=" + _NUM + "px", text)
    if m:
        s["best_iter"] = int(m.group(1))
        s["misfit_mm"] = _f(m.group(2))
        s["reproj_px"] = float(m.group(3))

    m = _last(r"\[polish\] ACCEPTED: misfit \S+ -> " + _NUM + r" mm, reproj \S+ -> " + _NUM + " px", text)
    if m:
        s["polish"] = "accepted"
        s["misfit_mm"] = float(m.group(1))
        s["reproj_px"] = float(m.group(2))
    elif re.search(r"\[polish\] rejected", text):
        s["polish"] = "rejected"
    elif "POLISH PASS" in text:
        s["polish"] = "ran"

    m = _last(r"FINAL OUTPUTS for the returned solution \(iteration (\d+), (\w+)\)", text)
    if m:
        s["best_iter"] = int(m.group(1))
        s["polished"] = m.group(2) == "polished"
        tail = text[m.end():]
        r = re.search(r"All points: mean\s+" + _NUM + r" pixels, std is\s+" + _NUM
                      + r"(?:\s*\|\s*RMS per axis " + _NUM + " px)?", tail)
        if r:
            s["reproj_mean_px"] = float(r.group(1))
            s["reproj_std_px"] = float(r.group(2))
            if r.group(3):
                s["reproj_px"] = float(r.group(3))
    else:
        r = _last(r"All points: mean\s+" + _NUM + r" pixels, std is\s+" + _NUM
                  + r"(?:\s*\|\s*RMS per axis " + _NUM + " px)?", text)
        if r:
            s["reproj_mean_px"] = float(r.group(1))
            s["reproj_std_px"] = float(r.group(2))
            s["reproj_px"] = float(r.group(3)) if r.group(3) else s.get("reproj_px")

    # in-air lens-distortion run (pinhole, Selfcal-Radial: 1)
    if re.search(r"Lens distortion used by the returned iteration \(\{basename\}\{N\}\.selfcal\.rad\)", text):
        s["selfcal_rad"] = True

    m = _last(r"\[los\] camera-glass line of sight.*", text)
    if m:
        line = m.group(0)
        s["los"] = [(int(c), float(a), float(b), float(d)) for c, a, b, d in
                    re.findall(r"cam(\d+) " + _NUM + " vs " + _NUM + r" mm \(" + _NUM + r"\)", line)]
        ok = re.search(r"->\s*(OK|FAIL)", line)
        s["los_ok"] = (ok.group(1) == "OK") if ok else None

    m = _last(r"Calibration completed after (\d+) iteration", text)
    if m:
        s["iterations"] = int(m.group(1))

    m = _last(r"TOTAL RUNTIME\s*:\s*" + _NUM + " s", text)
    if m:
        s["runtime_s"] = float(m.group(1))
        s["finished"] = True

    m = _last(r"\[intrinsics\] ESTIMATED \(final solution\): (.*)", text)
    if m:
        s["intrinsics"] = m.group(1).strip()

    # ground-truth diagnostics (only when a ground-truth file is configured)
    m = _last(r"SHAPE ONLY.*?cameras\s*:\s*RMS\s+" + _NUM + " mm", text, re.S)
    if m:
        s["gt_camera_rms_mm"] = float(m.group(1))

    if "Traceback (most recent call last)" in text and not s["finished"]:
        tb = text[text.rfind("Traceback (most recent call last)"):]
        lines = [ln for ln in tb.strip().splitlines() if ln.strip()]
        s["error"] = lines[-1] if lines else "The run stopped with an error."
    return s


def _f(x):
    try:
        return float(x)
    except ValueError:
        return None


def progress(text: str, max_iter: int | None = None):
    """-> (phase label, fraction 0..1 or None)."""
    if "TOTAL RUNTIME" in text:
        return "Finished", 1.0
    if "FINAL OUTPUTS for the returned solution" in text:
        return "Writing final outputs", 0.97
    if "POLISH PASS" in text:
        return "Polish pass", 0.85
    m = _last(r"\*+ After (\d+) iteration", text)
    if m:
        k = int(m.group(1))
        frac = None
        if max_iter:
            frac = min(0.05 + 0.75 * (k + 1) / max_iter, 0.8)
        return f"Global iteration {k}", frac
    return "Loading data", 0.02
