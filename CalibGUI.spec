# -*- mode: python ; coding: utf-8 -*-
# PyInstaller recipe for CalibGUI.exe.  Run from the project root (the folder
# that holds GoCal_derefract.py and calibgui/):
#
#     python -m PyInstaller CalibGUI.spec --noconfirm --clean
#
# Result: dist\CalibGUI\CalibGUI.exe  (keep the whole dist\CalibGUI folder together).
# The pipeline code is bundled INSIDE the exe: rebuild after changing the pipeline.
import os
import re

ROOT = os.path.abspath(os.getcwd())
SKIP = {"calibgui", "scripts", "TestSystem", "build", "dist", "Documentation", "__pycache__", "venv", ".venv"}

if not os.path.isfile(os.path.join(ROOT, "GoCal_derefract.py")):
    raise SystemExit("CalibGUI.spec: GoCal_derefract.py not found here. Run PyInstaller from the project root.")

# Every pipeline module, so nothing imported lazily is left out.
hidden = ["GoCal_derefract"]
for name in sorted(os.listdir(ROOT)):
    full = os.path.join(ROOT, name)
    if name.endswith(".py") and name not in ("CalibGUI.py",):
        hidden.append(name[:-3])
    elif os.path.isdir(full) and name not in SKIP and re.fullmatch(r"[A-Za-z_]\w*", name):
        for f in sorted(os.listdir(full)):
            if f.endswith(".py") and f != "__init__.py" and re.fullmatch(r"[A-Za-z_]\w*\.py", f):
                hidden.append(f"{name}.{f[:-3]}")
hidden = [h for h in hidden if h not in ("setup",)]

a = Analysis(
    ["CalibGUI.py"],
    pathex=[ROOT],
    binaries=[],
    datas=[],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    # Anaconda ships other Qt bindings; PyInstaller refuses to mix them with PySide6.
    excludes=["PyQt5", "PyQt6", "PySide2", "tkinter", "IPython", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="CalibGUI",
    console=False,            # no black console window; logs are shown inside the app
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="CalibGUI", upx=False)
