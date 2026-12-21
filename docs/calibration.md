# Wrist camera lens calibration

`vision/calibrate.py` runs the preview and capture controls. `vision/calibration.py`
detects the target, manages sessions and fits intrinsics and distortion only.
This does **not** locate the paddle,
drive the arm, or change the trained policy. Keep the arm powered off. Leave the
paddle taped in place; for an unobstructed view you can detach the camera with
its bracket. Do not turn the lens barrel. Use the same focus, crop, resolution
and camera mode for later tracking. Disable autofocus and digital stabilization
in the camera controls if available; the tool does not change those settings.

## Selected InnoMaker calibration — December 22, 2026

Use [the versioned fit](../configs/vision/innomaker-1920x1080.json) for the current
lens and 1920 × 1080 capture mode. It is a copy of the second session's
`intrinsics.json`, **not** a MuJoCo arm profile. The camera index `0` was local
to capture; it is not a device identifier. The raw PNGs are local, not needed to
read the calibration. Do not point `--resume` or `--solve` at `configs/vision/`.

| Local session under `outputs/calibration/` | Views | Corners | Coverage | RMS (px) | Review |
|---|---:|---:|---:|---:|---|
| `20261222-004005` | 30 | 1,190 | 23/24 | 0.287 | Missing bottom-right cell |
| `20261222-004527` | 30 | 1,200 | 24/24 | 0.281 | Selected, no warnings |

Both used the nominal 28 mm square pitch and OpenCV 5.1.0. The selected fit has
`fx=1240.43`, `fy=1243.59`, `cx=957.93`, `cy=523.07` pixels. Use the full precision
matrix and all five distortion coefficients from JSON. Focal lengths differed by
less than 0.24% between runs. The second session's median per-view RMS was 0.238 px.
Views 7 and 18 were the highest (0.541 and 0.648 px). Omitting them dropped the
fit RMS to 0.243 px but barely changed the first-session check (0.299 to 0.297 px),
so all 30 were retained. The estimated board tilts ranged from 1.8° to 30.6°
(median 9.5°); if recapturing, include more oblique views on both axes.

To reproduce the cross-session check locally, keep the selected intrinsics fixed,
estimate only board pose per earlier image, and pool squared 2D pixel distances.
This checks repeatability on the same target, not physical ball-position accuracy.
Run from the repository root; this reads the earlier session without changing it:

```sh
uv run --locked --extra vision python - <<'PY'
import json
from pathlib import Path

import cv2
import numpy as np

from vision.calibration import Session

fit = json.loads(Path('configs/vision/innomaker-1920x1080.json').read_text())
session = Session.load(Path('outputs/calibration/20261222-004005'))
assert tuple(fit['size']) == session.size and fit['target'] == session.target.spec
matrix, distortion = np.array(fit['matrix']), np.array(fit['distortion'])
errors = []
for view in session.views:
    points = session.target.objects[view.ids].astype(float)
    pixels = view.points.astype(float)
    ok, rotation, translation = cv2.solvePnP(points, pixels, matrix, distortion)
    assert ok
    projected, _ = cv2.projectPoints(points, rotation, translation, matrix, distortion)
    errors.extend(np.sum((projected.reshape(-1, 2) - pixels)**2, axis=1))
print(f'{len(errors)} corners, RMS {np.sqrt(np.mean(errors)):.3f} px')
PY
```

Expected: `1190 corners, RMS 0.299 px`. Both saved sessions also reproduced their
original JSON byte for byte when refitted offline on the capture machine.

## Start a new calibration

1. Lay **PRINT-1_charuco-board_A4-landscape.pdf** flat on rigid backing under
   even light. It has 9 x 6 squares, 40 internal corners, 28 mm squares and
   21 mm markers (`DICT_5X5_100`). A plain checkerboard will not work.
2. Check the 100 mm rule and the 252 x 168 mm pattern with a ruler. If uniformly
   scaled, pass the measured pattern width divided by 9 as `--square-mm`.
   Reprint at actual size if the two directions have different scales.
3. Close other camera apps. From the repository root run:

```sh
uv run --locked --extra vision python -m vision.calibrate --camera 0
```

Allow camera access for the launching application on macOS. Confirm you see the
wrist camera, not the laptop camera. Press **Q** and try `--camera 1` or another
index if needed. No images are saved until capture. The requested resolution is
1920 x 1080; a mismatch stops the session rather than silently changing the fit.
Use `--size WIDTH HEIGHT` only if that is the mode you intend to track with.

## Capture

Click the preview to give it keyboard focus. **A** toggles auto capture. Move the camera over
the stationary board, then hold still for about half a second. The bar fills when
the same corners stay steady. The tool checks for at least 12 corners, sufficient
board area, sharpness and a pose different from earlier captures. Partial views
are fine. **Space** saves one ready view manually; **U** deletes the last image
and pauses auto capture. **Q** or **Esc** exits, keeping images already saved.

Start centered, vary distance, then tilt 20–40 degrees in both directions on
each axis. Move detected corners into the darker cells of the coverage map,
including the four image corners. The grid counts views with internal corners
in each cell, not the area of paper. Aim for 30 distinct shots. Avoid glare,
bending the paper, motion blur and capturing many nearly identical views.

## Fit and review

Auto mode fits at view 30. **C** fits on demand with at least 12 views. Inspect
the undistorted preview for straight lines. Aim for RMS reprojection error below
0.5 pixels, broad coverage and no warnings. RMS is measured on the fitted images,
not independent validation or a guarantee of millimeter accuracy. If prompted,
press **R** to return, add different views, then **C** to refit. **Q** finishes.

The terminal prints the session path under `outputs/calibration/`. Each folder
contains `session.json`, unannotated `view-*.png` images and, after fitting,
`intrinsics.json`. This includes `size` (width, height), `matrix` (3 x 3 in
pixels), `distortion` (OpenCV pinhole k1, k2, p1, p2, k3), `rms_px`, per-image
errors in capture order, coverage and warnings. Review warnings before using
the file. Adding or undoing a view moves the old fit to `intrinsics.previous.json`.

Use the printed session directory in place of `SESSION` below. `--solve` replaces
that session's `intrinsics.json`; use a copy if preserving an earlier fit. Resume only with
the same physical camera and settings; camera indices can change after reconnecting.
Use a fresh session if these differ. Offline solving opens no camera.

```sh
uv run --locked --extra vision python -m vision.calibrate --resume outputs/calibration/SESSION
uv run --locked --extra vision python -m vision.calibrate --solve outputs/calibration/SESSION
```

After remounting, independently measure the camera-to-paddle transform and verify
ball positions at known offsets. Lens calibration alone cannot supply that transform.
