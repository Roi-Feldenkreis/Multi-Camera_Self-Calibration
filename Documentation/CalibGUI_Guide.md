# CalibGUI guide

CalibGUI is the graphical front end of this project. In one window it finds the LED in the
recorded images, writes and checks the calibration config, runs `GoCal_derefract.py`, and
shows the result: the verdict, the error numbers, the figures, an interactive 3D view of the
calibrated rig, and every earlier run for comparison.

Installation is in the main [README](../README.md#installation). In short:

```
conda create -n calibgui python=3.12 -y
conda activate calibgui
pip install -r requirements.txt
python CalibGUI.py
```

The screenshots below come from the synthetic test data in `TestSystem/`.

---

## 1. Starting the program

**From source** (always uses the current pipeline code). In an Anaconda Prompt or Anaconda
PowerShell Prompt, in the project folder:

```
conda activate calibgui
python CalibGUI.py
```

In PyCharm, set the interpreter to the `calibgui` environment (Settings › Project › Python
Interpreter › Add Interpreter › Conda Environment) and run `CalibGUI.py`.

**As a Windows program** (no Python needed to run it):

```
conda activate calibgui
.\build_exe.bat
```

- The build takes a few minutes. Its full log goes to `build_log.txt`; if it fails, the last
  40 lines are printed.
- The program is `dist\CalibGUI\CalibGUI.exe`. Not the `CalibGUI.exe` under `build\`: that is
  an unfinished intermediate and fails with "Failed to load Python DLL".
- Keep the whole `dist\CalibGUI` folder together (the exe needs its `_internal` folder). Copy
  the folder to move the program; make a desktop shortcut to the exe.
- The pipeline is packed into the exe when it is built. After changing pipeline code, run
  `.\build_exe.bat` again.
- Build from the `calibgui` environment, never from Anaconda's `base`.

---

## 2. The experiment folder

The bar at the top of the window holds the **experiment folder**. Every tab works on it:

- point finding writes `IdMat.dat`, `points.dat` and `Res.dat` into it,
- the config `multicamselfcal.cfg` is saved in it,
- the calibration writes all its results into it,
- the Results tab reads from it.

A folder that does not exist is created when you choose it. The app remembers the last folder.

The images are kept separately, **one folder per camera**, for example:

```
D:\exp1\images\
    cam1\   cam2\   cam3\   cam4\      calibration frames of each camera
    bg1\    bg2\    bg3\    bg4\       optional: frames with no LED in view
D:\exp1\calib_water\                   the experiment folder
```

The frame number is the last number in each file name (`cam1_000123.tif` is frame 123);
frames with the same number in different cameras must be taken at the same instant.

---

## 3. The workflow for a real rig

A calibration through glass and water is two recordings with the same cameras:

| Step | Recording | Experiment folder | Result |
|---|---|---|---|
| A | In air, LED moved through the volume, no water and no glass in the view | e.g. `D:\exp1\calib_air` | lens distortion, `camN.selfcal.rad` |
| B | Through the glass into the water | e.g. `D:\exp1\calib_water` | the calibrated rig |

Lens distortion must come from the in-air run: through a flat glass the refraction bends rays
radially and would be mistaken for lens distortion. The LED run cannot give focal length or
principal point; those are taken from `.rad` files or estimated in the water run.

### A. In-air run (lens distortion)

1. Choose the in-air experiment folder at the top.
2. **Points** tab: choose the images folder, check the preview, press **Find points**.
3. **Config** tab: **New default** › *In-air run: lens distortion only (RadialBA)*, check the
   values, **Save**. This config has no `[Multimedia]` section and has
   `Selfcal-Radial: 1`.
4. Make sure the folder holds **no `.rad` files**: RadialBA is skipped when they are there
   (the config check reports it).
5. **Calibration** tab: **Run calibration**.
6. **Results**: "In-air run finished: lens distortion estimated". The folder now holds
   `camN.selfcal.rad` for every camera.

### B. Water run (the calibration)

1. Choose the water experiment folder at the top.
2. **Points**: as in A.
3. **Config**: **New default** › *Water run: through the glass (refraction)*, then fill in
   (section 5 explains each):
   - the refraction stack (glass index and thickness, water index),
   - `Camera-Glass-Distance` (a number in mm, or `auto`),
   - the camera geometry: distances between cameras, line of sight from each camera to the
     glass, and the cyclic order of the cameras around the rig,
   - **Lens distortion from in-air run**: the folder of run A, for example `..\calib_air`.
4. **Calibration**: **Run calibration**.
5. **Results**: the verdict, numbers, figures and the 3D view.

---

## 4. Points tab

![Points tab: camera folders, detection settings and the live preview](images/calibgui/01_points_preview.png)

1. **Images**: choose the folder that holds one sub-folder per camera. Each camera folder
   becomes a row; folders whose name contains `bg` or `back` are matched to their camera as
   background frames. **Add camera…**, **Remove**, **Move up / down** and **Set background…**
   edit the list. **The row order is the camera order of the calibration**: row 1 is camera 1
   in all output files and in the config (index 0 in `Dist-i-j` and `LOS-i`).
2. **Preview**: pick a camera and drag the frame slider. The detected LED is circled, or the
   line under the image says why the frame was rejected (no LED, more than one blob, too
   large, too elongated). **Show difference image** shows what the detector sees. Every
   change of a detection setting updates the preview at once: tune the settings here before
   running.
3. **Detection settings**:

   | Setting | Meaning | When to change it |
   |---|---|---|
   | Minimum peak | LED brightness above background, grey levels | raise if noise is detected as an LED |
   | Noise factor (k·σ) | the peak must exceed k × background noise | lower if a clearly visible LED is rejected |
   | Blob threshold | pixels above this fraction of the peak form the blob | rarely |
   | Minimum / maximum blob area | accepted blob size in pixels | set the maximum to about 4× the LED's area |
   | Maximum eccentricity | 0 = round, 1 = a line | lower to reject more motion blur |
   | Sub-pixel method | 2-D Gaussian fit, or weighted centroid | keep `gauss` |
   | Pixel origin | 1-based (MATLAB) or 0-based pixel coordinates | must match your other calibration data; the default, 1-based, follows MATLAB |
   | Parallel cameras | cameras processed at the same time | up to the number of CPU cores |

4. **Find points** writes `IdMat.dat`, `points.dat`, `Res.dat`, `frame_ids.txt` and
   `detection_config.txt` into the experiment folder, then runs sanity checks.

![Checks after point finding: report and sensor coverage](images/calibgui/02_points_checks.png)

The **Checks** view shows the report (file shapes, detection rate per camera, how many frames
are seen by 3 or more cameras, and a pairwise epipolar RANSAC check), the coverage of each
sensor, and 20 random frames with the detection circled. Aim for detections that fill each
sensor including the corners, at least several hundred frames seen by 3 or more cameras, and
RANSAC inlier ratios above 90 %. A low ratio for one camera pair points to a reflection or a
synchronisation problem.

---

## 5. Config tab

![Config tab: the refraction section of a water run](images/calibgui/03_config_water.png)

The config can be edited as a **Form** or as **Text**; both edit the same file. The form keeps
your comments and any key it does not know. **Show advanced settings** reveals the rarely
changed keys. An empty field uses the default shown in grey.

- **New default** creates a config for the number of cameras in the folder's data and asks
  whether it is for the in-air or the water run. For a water run it looks for `cam1.rad` …
  `camN.rad` in the folder: if any is missing, it says which and sets
  `Intrinsics = estimate` (focal length and principal point estimated from the data).
- **Open…**, **Save**, **Save as…**: the config is normally `multicamselfcal.cfg` in the
  experiment folder.
- **Config check** (right) runs on every save and on **Check now**. ✖ is an error that
  stops the run, ▲ a warning, • information. It checks the values and compares them with the
  folder: camera count against `points.dat`, missing `.rad` or `.selfcal.rad` files, enough
  frames and points, camera distances and lines of sight, and the in-air / water settings.

The water-run values you must supply:

| Field | Key | What to enter |
|---|---|---|
| n1, n2, n3 | `N1`, `N2`, `N3` | refractive index of air (1.0), glass (e.g. 1.46), water (1.33) |
| Glass thickness | `D` | mm; one value per glass layer, matching `N2` |
| Camera-glass distance | `Camera-Glass-Distance` | mean camera height above the glass in mm, or `auto` to derive it from the lines of sight |
| Line-of-sight tolerance | `LOS-Tolerance-Mm` | default 10 mm; raise it if the hand measurements are poorer than about ±5 mm |
| Lens distortion from in-air run | `Lens-Distortion-From` | folder of run A, absolute or relative to this folder |
| Intrinsics source | `Intrinsics` | `rad` (from `.rad` files) or `estimate` |
| Ground-truth file | `Align-Existing` | synthetic tests only; `0` for a real rig |

![Config tab: camera geometry](images/calibgui/04_config_geometry.png)

**Camera geometry** (hand-measured, mm): the distance between each pair of cameras, each
camera's distance to the glass along its line of sight, and the **cyclic order** of the
cameras around the rig (0-based, e.g. `3, 0, 1, 2`). The distances fix the scale; the cyclic
order lets the pipeline reject a mirror-image solution; the lines of sight check the height
above the glass.

---

## 6. Calibration tab

![Calibration tab: check before running and the live log](images/calibgui/05_calibration.png)

- **Config file**: the `.cfg` files in the experiment folder; **Edit** opens it in the
  Config tab.
- **Check before running**: the same config check. The run starts only when there is no ✖.
  Unsaved config changes are offered for saving first.
- **Run calibration** runs `GoCal_derefract.py` on the experiment folder. The progress line
  shows the current global iteration or the polish pass; the log on the right is the
  pipeline's own output, also saved as `calibration_log.txt`. A run takes from a minute to
  several minutes.
- **Stop** ends the run; its partial results are not usable.
- Every run that finishes is also saved in `runs\<date_time>\` (section 7).

---

## 7. Results tab

![Results tab: verdict, numbers and the 3D view of a water run](images/calibgui/06_results_3d.png)

**The bottom line**

| Item | Meaning |
|---|---|
| Banner | *Converged: calibration usable*, *Not converged: calibration unreliable, run again*, *In-air run finished: lens distortion estimated*, or the error that stopped the run |
| Reprojection error | RMS per image axis in pixels, with mean and standard deviation |
| Camera-distance misfit | recovered minus hand-measured distances between cameras |
| Returned solution | which iteration was returned and whether the polish pass was accepted |
| Camera-glass line of sight | OK if every camera's recovered line of sight is within `LOS-Tolerance-Mm` of the measured one; the table on the left lists each camera |
| Runtime | total run time |

**Figures**: the reprojection error per camera (two views), the reprojection history over
the iterations and, for synthetic data with a ground-truth file, the alignment to the truth.
Scroll to zoom, drag to pan, double-click to fit.

![Figures of a run](images/calibgui/07_results_figures.png)

**3D view**: the calibrated rig in the calibration's own frame, with the glass top at Z = 0.

- Cameras in their own colour with a small body pointing where they look; each camera's
  **view cone** down to its footprint on the glass, the optical axis dashed.
- The **glass** slab at its real thickness with a 100 mm grid, sized to cover the scene.
- The **origin** with the X (red), Y (green) and Z (blue) axes, always drawn on top, and a
  small orientation marker in the corner.
- The reconstructed **particles** below the glass.
- With a ground-truth file, the **true cameras** as white rings (placed by a rotation about Z
  and a horizontal shift only, so height and tilt errors stay visible).

| Action | Mouse |
|---|---|
| Rotate | left-drag |
| Pan | right-drag, or Shift + left-drag |
| Zoom | scroll |
| Reset | double-click |
| Preset views | **3D**, **Top**, **Front**, **Side** |
| Camera details | hover over a camera: position, height above the glass, tilt from vertical, focal length, line of sight, offset from the true camera |

The check boxes above the view show or hide particles, view cones, ground truth and labels.
An in-air run has no 3D view: it has no glass and no refraction frame.

![Results of an in-air run](images/calibgui/08_results_inair.png)

**Run history, loading and comparing results**

- **Run**: the list holds the latest run in the experiment folder and every saved run in
  `runs\`, newest first, with its verdict, reprojection error, misfit and config. The
  summary, figures and 3D view follow the selection.
- **Open results…**: open any experiment folder, or one saved run folder inside `runs\`. The
  whole program switches to that experiment.
- **Compare runs…**: two runs side by side.
- **Open folder**, **Open log**: open the run's folder or its log.

![Comparing two runs](images/calibgui/09_compare_runs.png)

The comparison lists the result numbers (the better value in green where lower is better),
each camera's line of sight, height above the glass, tilt and focal length, and **every config
setting that differs** between the two runs. **Copy table** copies it tab-separated, ready to
paste into Excel or a report table. To delete a saved run, delete its folder in `runs\`.

---

## 8. Files the program writes

In the experiment folder:

| File | Written by | Content |
|---|---|---|
| `IdMat.dat`, `points.dat`, `Res.dat` | Points | detections per camera and frame, image sizes |
| `frame_ids.txt`, `detection_config.txt`, `points_log.txt` | Points | frame number of each column, settings used, log |
| `checks\` | Points | report, coverage plot, overlay images |
| `multicamselfcal.cfg` | Config | the calibration config |
| `calibration_log.txt` | Calibration | the pipeline's full output |
| `camN.cal`, `camN.Pmat.cal`, `Cst.dat`, `Pst.dat`, `Pmats.dat` | Calibration | camera calibration (Svoboda format) |
| `cameraN.json`, `multimedia_params.json` | Calibration (water run) | camera position, angles and intrinsics in the glass frame; refraction stack |
| `Xe.dat`, `points4calN.dat` | Calibration | reconstructed particles, 3-D/2-D correspondences |
| `camN.selfcal.rad` | Calibration (in-air run) | lens distortion for the water run |
| `*.png`, `alignment_report.txt` | Calibration | figures and ground-truth report |
| `runs\<date_time>\` | Calibration | a copy of each finished run with its config and inputs |

---

## 9. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `DLL load failed while importing QtWidgets` | PySide6 is installed into Anaconda's `base`, whose own Qt clashes with it. Uninstall it there (`pip uninstall PySide6-Essentials shiboken6`) and use the `calibgui` environment |
| `Cannot uninstall scipy … no RECORD file` | `pip install -r requirements.txt` was run in an environment where conda installed SciPy. Use a new environment |
| `build_exe.bat` "is not recognized" in PowerShell | Write `.\build_exe.bat` |
| "Failed to load Python DLL … build\CalibGUI\_internal\python312.dll" | The exe under `build\` was started. Use `dist\CalibGUI\CalibGUI.exe` |
| Crash in `depth_estimation.py` with complex values | NumPy 2 is installed. Use the pinned NumPy 1.26 from `requirements.txt` |
| In-air run gives no `.selfcal.rad` | `.rad` files are in the in-air folder, or the config has a `[Multimedia]` section. The config check names the cause |
| "Lens-Distortion-From: missing camN.selfcal.rad" | Run the in-air calibration first, or correct the folder path |
| *Not converged* | Run again with more global iterations (`Global-Iteration-Max` 25 or more); check point coverage and the camera geometry; steep camera tilts (over about 35°) are outside the tested range |
| Many frames rejected as "more than one blob" | A reflection of the LED (glass, water surface). Darken the scene, or lower the exposure |
| The summary tiles are empty for a run made outside the GUI | The command-line pipeline does not save its console output. Figures and the 3D view still work; run it from the GUI for the summary |
