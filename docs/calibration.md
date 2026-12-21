# Wrist camera lens calibration

`vision/calibrate.py` runs the preview and capture controls. `vision/calibration.py`
detects the target, manages sessions and fits intrinsics and distortion only.
This does **not** locate the paddle,
drive the arm, or change the trained policy. Keep the arm powered off. Leave the
paddle taped in place; for an unobstructed view you can detach the camera with
its bracket. Do not turn the lens barrel. Use the same focus, crop, resolution
and camera mode for later tracking. Disable autofocus and digital stabilization
in the camera controls if available; the tool does not change those settings.

## Start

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
