# Wrist camera and follower calibration

## Reusing the follower motor calibration

For the same physical follower with unchanged motors, horn indexing and motor
settings, start with the existing LeRobot file. No calibration sweep is needed
just because the gripper is excluded. The default path on the capture Mac is
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`.
Use `uv run --locked python -m hardware.calibration --file PATH` for another
location. This checks the file only, not the attached robot.

`load_arm_calibration` selects shoulder pan, shoulder lift, elbow flex, wrist
flex and wrist roll in that order, requiring IDs 1–5. Keep the original file
intact. Exclude ID 6 from reads, writes, configuration and torque operations;
do not use a six-motor connection or broadcast commands. Skipping a gripper
action alone is insufficient. The taped jaw must stay clear without actuation.

Before motion, verify the five stored offsets and ranges against the actual
motors with a read-only check. Stop on a mismatch rather than writing the
file back automatically. The saved ticks do not establish MuJoCo joint zeros,
directions, the level paddle pose or safe travel with the taped assembly.

### Read-only arm check

This is a separate opt-in tool, not the camera workflow. Support the arm
mechanically, remove the ball, keep the jaw clear and close other motor
programs. Do not rely on servo torque for support. Verify the follower adapter
serial number against your setup. Listing USB adapters does not open them:

```sh
uv run --locked --extra hardware python -m serial.tools.list_ports -v
uv run --locked --extra hardware python -m hardware.check_arm --serial USB_SERIAL
```

Replace `USB_SERIAL` with the follower's `SER=` value, not a port name.
The checker requires one matching `1A86:55D3` adapter. It uses individual
STS3215 register reads at 1 Mbaud on IDs 1–5 only. It never calls LeRobot's
six-motor connect/configure routine, scans the servo bus, enables or disables
torque, writes registers or sends motion commands. It checks model, ID,
torque off, position mode, homing offset and both position limits before and
after 21 position samples. Drive direction is not verified by those reads.
On a mismatch or device error it stops without trying to repair the arm.

The December 22 run `outputs/hardware/20261222-134655-746377-observation.json`
matched all five motors. Median ticks in arm order were 1851, 942, 3094,
2151, 2913 with zero spread. Elbow flex was 3094 against a saved maximum of
3096. **This is an observation, not a home pose or a command.** A saved range
boundary need not be a mechanical stop. Do not drive toward it.

The subsequent supported pose is in
`outputs/hardware/20261222-135026-438434-observation.json`. All 21 samples
read [1902, 1732, 2340, 2060, 2967] ticks in arm order. The smallest margin
was 756 ticks at the elbow. All five calibrations matched and torque was off
at both checks. The operator subsequently reported a phone level reading of
**0°**. Keep this as the working reference for offline comparisons. The app
axes, precision and exact pose at measurement were not recorded, so this is
not a synchronized two-axis level candidate. Leave the original report intact.
There is no need to keep holding or recreate this pose for offline work.

### Offline comparison with the retaped model

```sh
uv run --locked python -m sim.check_pose outputs/hardware/20261222-135026-438434-observation.json --episodes 40
```

Omit `--episodes` for geometry and static loads only. This rechecks the saved samples and
calibration without opening a port. It assumes direct joint signs, zero at
each saved range midpoint and 360° per 4095 ticks. The recorded positions
already include the motor offsets. This convention is **not** a measured
mapping to the model. It predicts −11.73° across and −10.99° along (16.18°
total) for the second observation, outside the simulator's 2° home check.
Do not use these angles to adjust the arm. A disagreement with a physical
level can reflect joint zeros, directions, base alignment or the taped mount.

The optional paired test uses the frozen recovery policy **only on two level
simulations**. The proxy keeps the inferred pan, lift and elbow, with simulated
wrist flex and roll chosen to preserve the nominal blade level. No profile is
written. Across seeds 63000–63039, delays 0–4 ticks, 10 seconds and no pushes,
the retaped home succeeded 194/200 times and the leveled proxy 195/200, with
no numerical instability. This tests the change in arm posture, not operation
at the inferred tilt, camera feedback or real motor response.

At rest without ball contact, the model estimates shoulder lift and elbow
gravity loads of 0.61 and 0.85 N·m at retaped home versus 0.79 and 0.93 N·m
at the leveled proxy. The nominal simulation pose has lower modeled loads,
but neither is a verified hardware target. These are absolute gravity moments
using the reference payload, not measured servo loads or available torque.

### Recording a level candidate

With power disconnected and the assembly supported, use a comfortable
mid-travel pose away from the joint ends. Never force a joint or disturb the
taped grip. Secure the support before restoring power for readback. Use an
independent inclinometer on the black face in both directions: across the
blade and along the handle-to-tip axis. The wrist camera moves with the
paddle and cannot verify level relative to gravity from the paddle alone.
Keep the pose unchanged while recording. Looking from the handle toward the
tip with the black face up, use positive across when the right edge is higher
and positive along when the tip is higher. Use actual signed readings, not
guesses or the simulated home:

```sh
uv run --locked --extra hardware python -m hardware.check_arm --serial USB_SERIAL \
  --level-deg ACROSS_DEG ALONG_DEG
```

Without the two measurements the tool saves only an observation. It also
rejects a candidate if either tilt exceeds 0.5° in magnitude, any joint spans
more than 4 ticks, or any sample is less than 60 ticks inside either saved
boundary (including the wrist wrap). These are conservative screening rules,
not validated safety limits. Each report goes to a new file in
`outputs/hardware/`; no calibration or simulation configuration is updated.
A candidate is only a physical reference. Check axis signs, clearances,
servo response and safe limits separately before any powered motion.

### Offline direction check

`hardware.check_direction` consumes **three new** `hardware.check_arm` reports
with the same adapter serial, in order: supported start, one independently
observed joint displacement, supported return. Do not use the two historical
poses: several joints changed and the first was too close to a boundary. No
need to recreate the saved reference. Only reposition with power disconnected,
the arm securely supported and the taped assembly clear. Skip any axis that
cannot be isolated safely. Use the read-only procedure above for each stationary
snapshot. No ball or gripper movement is involved.

```sh
uv run --locked python -m hardware.check_direction wrist_roll positive BEFORE.json CHANGED.json RETURNED.json
```

`positive` describes the **observed physical direction in the model**, not a
guess from tick changes. Around the nominal level, extended configuration,
positive pan is clockwise seen from above. Positive lift, elbow and wrist flex
each pitch the tip down with the other joints fixed. Positive roll raises the
right edge looking from handle to tip. Use `negative` for the opposite.
The tool checks stability, calibration, range margin, time order and return;
it rejects other joint shifts over 4 ticks and compares displacements of
12–120 ticks only. These are data quality screens, not travel instructions.
The provisional sign depends on the operator's direction label. It does not
establish zeros, safe limits, servo response or clearance. No physical signs
have been confirmed yet. These checks cannot write to motors or automatically
home the arm. The separate [wrist test](hardware.md#supervised-wrist-test) does
not supply direction or level evidence.

Keep the original reports for the [offline evidence check](hardware.md#arm-verification-handoff).
No ball is needed to verify the level reference or joint directions.

## Camera-to-paddle pose

Use this after the final remount, **not** the lens workflow below. Keep the
arm supported, level and powered off, with paddle and camera secured. Keep the
selected InnoMaker focus, field of view and native 1920 × 1080 mode. No robot
interface is opened. If the mount slips, start a new session.

**No ball is required to measure the camera pose.** The known printed corner
locations and the selected lens calibration determine the transform. Repeating
the placement checks consistency, but cannot reveal a common alignment error.

### Preview an existing fit

Use only a session captured **after the last remount**. The
current one is `20261231-192400`; earlier sessions predate the December 31 remount. Remove the paper, close any old camera
window with **Q**, and replace `SESSION` with the new folder name:

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --preview outputs/extrinsics/SESSION
```

The default read-only preview replays the saved target images and uses the live camera
to overlay the rim and axes. Put the orange ball anywhere on the bare blade.
Compare the top-down dot with its approximate location: right is +X, toward
the tip is +Y. No marks, key presses or measurements are needed. Only a ball
resting on the blade has the assumed center height. This checks gross errors,
not absolute accuracy. The displayed diameter comes from the measured outline
and estimated distance, not a second distance measurement. **Q** exits without
changing the session. To opt in to saving arbitrary steady placements to a
separate folder, see [wrist comparison](history/phase2.md#real-vs-simulated-wrist-views).
For timestamped XY, velocity and dropout logs on the unchanged retaped mount,
use [read-only tracking](history/phase2.md#read-only-tracking) instead of preview.

### Print and align

1. Print [PADDLE-1](../output/pdf/so101-paddle-1-a4.pdf) on flat matte white A4,
   actual size, no fit or borderless expansion. Both rules must measure 100 mm
   and black marker sides 26 mm. Reprint if scaled. Cut around the thin outline,
   including the straight edge toward the handle. Avoid curled edges or glare.
2. Measure the **total** rubber-to-ink height in mm, including backing and any
   adhesive under the target. Keep it uniform. Do not include blade thickness.
3. Set the cross on the handle centerline, 73 mm back from the tip. Measure from
   the tip: the older 178 mm from the butt assumes the original handle length. Use small tabs of removable tape at the edges
   if needed to keep the paper flat, clear of the markers. The +Y arrow
   points away from the handle to the tip; +X is right looking from handle to
   tip with the black face up. Check side ticks against the edges. The 146 mm
   circle approximates the 147 × 146 mm blade, not the exact neck contour.

### Capture and check

Replace `HEIGHT_MM` with the measured number. Confirm the preview is the wrist
camera; quit and change the index if not. The tool rejects other frame sizes.

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --camera 0 --thickness-mm HEIGHT_MM
```

- Once physically aligned, press **Space once** to queue one capture, even during
  `Hold still` or a fit warning. `QUEUED` waits for a steady frame within limits;
  you don't need to catch `Ready`. **C** cancels. After each save, remove the
  paper or ball until the clear prompt goes away. Reposition and press Space
  again. **U** deletes the last capture. **Q / Esc** exits; saved work persists.
- Fit error is not a measurement of paper flatness. If it stays high, check
  even lighting, paper curl and tape near marker corners without turning the
  lens. **D** saves the unannotated full-resolution frame as `diagnostic-*.png`
  in the session folder for inspection; it does not count as a capture or
  cancel a queued shot. The software cannot verify your physical alignment.
- Capture **three independent seatings**. Lift and realign the target each time,
  without moving the camera or paddle. Inspect numbered outlines, face axes and
  nominal rim at both ends. The rim intentionally extends past the flat neck.
  Check focus, lighting and flatness for high errors. If reseating disagrees,
  realign; undo an earlier bad seat rather than forcing a fit.
- The full transform is saved after the second accepted placement. A third
  placement completes the target workflow and automatically opens free preview.
  Remove the target; quit with **Q** or try a ball anywhere. There is no need
  to save ball images.

The printed folder under `outputs/extrinsics/` contains settings, raw
`capture-NN.png` frames (first three target, optional next ten ball), and `extrinsics.json`
after capture. `--resume` uses the same camera index and requires the **unchanged**
mount. `--solve` re-detects from PNGs and prints JSON without writing or opening
a camera. Both check the saved lens parameters against the selected fit.

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --resume outputs/extrinsics/SESSION
uv run --locked --extra vision python -m vision.calibrate_paddle --solve outputs/extrinsics/SESSION
```

### Interpreting the result

`status` progresses from `incomplete` to `provisional` after two placements and
`candidate` after three. Only the optional measured checks can change it to
`validated` or `failed`. Review the physical setup and images too. No session
is automatically installed into `configs/`, MuJoCo or the frozen controller.

- `p_camera_m = R @ p_blade_m + t_m` uses the [blade mid-plane frame](simulation.md#custom-profile-conventions)
  and OpenCV right/down/forward axes. Camera center in blade coordinates is
  `-R.T @ t_m`. The rubber is at Z = 4.75 mm, printed corners at 4.75 mm plus
  the measured height and resting sphere centers at 24.75 mm.
- Eight unique `DICT_4X4_50` markers share geometry with the PDF generator.
  The detector stretches the shallow view, maps corners back to native pixels
  and refines there. At least five IDs spanning both ends and sides are required.
  IPPE candidates are refined with fixed intrinsics and distortion. Require
  positive depths and a camera above the ball plane on the handle side. Per-seat
  limits: RMS ≤1.5 px, worst corner ≤3 px. The pooled pose uses all accepted
  corners. Reseating spread compares the same rays at center and ±50 mm on both
  axes on the ball-center plane; limits are 2 mm X and 3 mm Y.

### Optional independent accuracy check

Skip this unless you have independently known ball locations, e.g. a measured
jig that leaves the ball resting on the bare rubber. With three target frames,
run `--resume outputs/extrinsics/SESSION --check-ball`. The prompts expect center,
left, right, handle and tip at the saved offset (default 40 mm), twice. Lift the
ball between checks. Do not use estimated locations or the overlay as ground
truth. The ball checks never adjust the camera transform.

- The orange silhouette's undistorted unit rays form a cone. Its axis intersects
  the resting plane at the estimated center XY. Shape, size and position checks
  reject implausible candidates. Ball frames do **not** fit the transform.
  `validation` reports `[X, Y]` in mm: measured minus expected bias, population
  standard deviation and worst absolute error. Require worst X **<3 mm** and
  worst Y **<5 mm**. This is a stationary check, not motion or latency validation.

To regenerate the versioned vector PDF from the shared geometry (ReportLab is
not required for capture):

```sh
uv run --locked --extra vision --with reportlab python -m vision.paddle_target
```

## Lens calibration (optional)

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
