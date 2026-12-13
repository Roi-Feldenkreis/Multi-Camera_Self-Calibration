"""
Worker entry points. Each runs in its own process (started by widgets.ProcessRunner):

    CalibGUI.exe --worker points   <job.json>      (frozen)
    python -m calibgui --worker points <job.json>  (from source)

Everything printed (stdout, stderr, logging, tracebacks) goes to job["log"].
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback


class Tee:
    """File-backed stdout/stderr replacement (line-flushed, UTF-8)."""

    def __init__(self, fh):
        self.fh = fh

    def write(self, s):
        self.fh.write(s)
        self.fh.flush()
        return len(s)

    def flush(self):
        self.fh.flush()

    def isatty(self):
        return False

    encoding = "utf-8"


def run_worker(name: str, job_path: str) -> int:
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    try:
        os.remove(job_path)
    except OSError:
        pass
    fh = open(job["log"], "a", encoding="utf-8", errors="replace", newline="\n")
    sys.stdout = sys.stderr = Tee(fh)
    code = 0
    try:
        {"points": _points, "pipeline": _pipeline}[name](job)
    except SystemExit as e:
        code = int(e.code or 0) if not isinstance(e.code, str) else 1
    except BaseException:                                   # noqa: BLE001
        traceback.print_exc()
        code = 1
    finally:
        fh.flush()
        # hand the streams back before closing the file: the interpreter flushes
        # sys.stdout at exit, and a closed file there would turn success into exit code 120
        sys.stdout = sys.stderr = open(os.devnull, "w")
        fh.close()
    return code


# ---------------------------------------------------------------------------
def _points(job: dict) -> None:
    from calibgui.im2points_real import DetectionConfig, run
    cfg = DetectionConfig(**job["detection"])
    run(job["cams"], job.get("bgs") or None, job["out_dir"], cfg,
        workers=int(job.get("workers", 1)), checks=True)


def _pipeline(job: dict) -> None:
    """Run GoCal_derefract.main() exactly as the script does, without editing it.

    The pipeline reads 'config_paths.txt' from the current folder, so a private
    temporary folder gets that file and becomes the working directory. All
    results are written by the pipeline into the experiment folder itself.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    root = job.get("pipeline_root")
    if root and root not in sys.path:
        sys.path.insert(0, root)

    exp = os.path.normpath(job["exp_dir"])
    work = tempfile.mkdtemp(prefix="calibgui_run_")
    with open(os.path.join(work, "config_paths.txt"), "w", encoding="utf-8") as f:
        f.write(f"config_file={os.path.normpath(job['cfg'])}\n")
        f.write(f"data_folder={exp}{os.sep}\n")
    os.chdir(work)

    import matplotlib
    matplotlib.use("Agg")
    import GoCal_derefract                     # noqa: E402  (bundled in the exe / on sys.path)
    GoCal_derefract.main()
