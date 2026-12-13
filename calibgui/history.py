"""
Run history: every finished calibration is copied into
    <experiment folder>/runs/<YYYY-MM-DD_HHMMSS>/
together with its config and inputs, so any past run can be viewed and
compared later. The experiment folder itself keeps the latest run, as before.

A run folder holds:
    run_info.json          when, which config, the parsed summary
    calibration_log.txt    the full console log
    <config>.cfg           the config the run used
    every file the run wrote into the experiment folder (figures, camera*.json,
    Xe.dat, *.cal, points4cal*.dat, ...), and the inputs it read
    (IdMat.dat, points.dat, Res.dat, *.rad, ground_truth.json)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass

from .results_parse import parse_log

RUNS_DIR = "runs"
LOG_NAME = "calibration_log.txt"
INFO_NAME = "run_info.json"
INPUTS = ("idmat.dat", "points.dat", "res.dat", "ground_truth.json")


@dataclass
class RunInfo:
    path: str            # folder holding the run's files
    created: float       # epoch seconds
    cfg: str             # config file name
    summary: dict        # parse_log() result
    is_latest_folder: bool = False

    def label(self) -> str:
        when = time.strftime("%d %b %Y, %H:%M", time.localtime(self.created)) if self.created else "unknown time"
        s = self.summary or {}
        if s.get("error"):
            state = "error"
        elif not s.get("finished"):
            state = "did not finish"
        elif s.get("verdict") == "CONVERGED":
            state = "converged"
        elif s.get("verdict") == "NOT CONVERGED":
            state = "not converged"
        else:
            state = "finished"
        parts = [when, state]
        if s.get("reproj_px") is not None:
            parts.append(f"{s['reproj_px']:.3f} px")
        if s.get("misfit_mm") is not None:
            parts.append(f"{s['misfit_mm']:.2f} mm")
        if self.cfg:
            parts.append(self.cfg)
        return "  ·  ".join(parts)


def save_run(exp_dir: str, cfg_path: str, t_start: float) -> str | None:
    """Copy the run that just finished into runs/<timestamp>/. Returns its folder."""
    log = os.path.join(exp_dir, LOG_NAME)
    if not os.path.isfile(log):
        return None
    stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(t_start))
    dst = os.path.join(exp_dir, RUNS_DIR, stamp)
    os.makedirs(dst, exist_ok=True)
    cfg_name = os.path.basename(cfg_path) if cfg_path else ""
    for f in os.listdir(exp_dir):
        src = os.path.join(exp_dir, f)
        if not os.path.isfile(src):
            continue                                   # never copy runs/, checks/ ...
        low = f.lower()
        written = os.path.getmtime(src) >= t_start - 2.0
        if written or low in INPUTS or low.endswith(".rad") or f == cfg_name:
            shutil.copy2(src, os.path.join(dst, f))
    if cfg_path and os.path.isfile(cfg_path) and not os.path.isfile(os.path.join(dst, cfg_name)):
        shutil.copy2(cfg_path, os.path.join(dst, cfg_name))     # config kept outside the folder
    with open(log, encoding="utf-8", errors="replace") as fh:
        summary = parse_log(fh.read())
    with open(os.path.join(dst, INFO_NAME), "w", encoding="utf-8") as fh:
        json.dump({"created": os.path.getmtime(log), "started": t_start, "cfg": cfg_name,
                   "summary": summary}, fh, indent=1)
    return dst


def _read_info(folder: str) -> RunInfo | None:
    log = os.path.join(folder, LOG_NAME)
    info = os.path.join(folder, INFO_NAME)
    if os.path.isfile(info):
        try:
            with open(info, encoding="utf-8") as fh:
                d = json.load(fh)
            return RunInfo(folder, float(d.get("created", 0)), d.get("cfg", ""), d.get("summary", {}))
        except (OSError, ValueError):
            pass
    if os.path.isfile(log):
        with open(log, encoding="utf-8", errors="replace") as fh:
            s = parse_log(fh.read())
        cfgs = [f for f in os.listdir(folder) if f.lower().endswith(".cfg")]
        return RunInfo(folder, os.path.getmtime(log), cfgs[0] if cfgs else "", s)
    return None


def list_runs(exp_dir: str) -> list[RunInfo]:
    """Saved runs, newest first."""
    root = os.path.join(exp_dir, RUNS_DIR) if exp_dir else ""
    out = []
    if root and os.path.isdir(root):
        for name in os.listdir(root):
            d = os.path.join(root, name)
            if os.path.isdir(d):
                r = _read_info(d)
                if r:
                    out.append(r)
    out.sort(key=lambda r: r.created, reverse=True)
    return out


def latest_in_folder(exp_dir: str) -> RunInfo | None:
    """The run whose files are in the experiment folder itself (may be one made outside the app)."""
    if not exp_dir or not os.path.isdir(exp_dir):
        return None
    r = _read_info(exp_dir)
    if r is None:
        r = RunInfo(exp_dir, 0.0, "", {})
    r.is_latest_folder = True
    return r
