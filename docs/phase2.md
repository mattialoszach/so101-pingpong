# Phase 2 handoff — December 22, 2026

**Next task: calibrate the final wrist-camera pose relative to the paddle.**
Lens calibration is done. Confirm the InnoMaker is securely remounted with the
same focus and 1920 × 1080 mode before recording any new pose data. Keep the
arm supported and powered off for this step. No motor commands are needed.

| Item | Status |
|---|---|
| Lens and distortion | [Selected JSON](../configs/vision/innomaker-1920x1080.json), 0.281 px fit, 0.299 px on the earlier session. [Procedure and verification](calibration.md). |
| Paddle visibility | Five stationary ball images checked before the camera was removed. No measured ball coordinates or motion test yet. |
| Physical grip | Quarter-turn relative to Phase 1; transfer tested with an approximate level pose only. |
| MuJoCo | State-based simulator. Reference camera bodies carry mass; snapshot meshes are illustrative. No calibrated wrist image stream. |
| Controller | Keep `weights/taped-recovery-100.pt` frozen. No real servo calibration, robot deployment or measured closed-loop success. |

## Physical setup

The target is a 12 V SO-101 follower, taped wooden paddle, 40 mm orange ball and
wrist-mounted InnoMaker. The old nearly edge-on view hid most of the rubber. In
the revised grip the camera looks over the handle at the **black face**. All five
sample ball outlines were visible, including near the handle. The view is still
shallow: check longitudinal error separately. Lighting was darker on the right.

- The paddle is approximately 147 × 146 × 9.5 mm, 112 g, with a 105 × 34 × 20 mm
  handle and balance point 140 mm from its butt. The modeled center is 178 mm
  from the butt. See [Phase 1 measurements](simulation.md#taped-paddle).
- The handle was seated against the inner end of the gripper. The user measured
  **69 mm from the butt to the upper contact of the fixed jaw**. Confirm this is
  the same jaw-tip datum as Phase 1 before treating the derived distances as exact.
  If so, 36 mm of handle remains beyond that contact and the blade center is
  109 mm beyond it. The prior profile uses 66 mm and 112 mm respectively.
- The grip appears rotated about 90°. The jaw span is now approximately the handle
  width (34 mm), not its thickness (20 mm). Neither the actual pitch/roll nor
  tape slip, camera/bracket mass or jaw opening was measured. The 35 g wrist load
  is still a reference proxy. Don't count it twice when adding a camera.

### Local evidence (not in Git)

| Location on the capture Mac | Contents |
|---|---|
| `~/Desktop/Pingpong_Photos_3/` | `IMG_7432.HEIC` through `IMG_7439.HEIC` show the mount; `IMG_7438.HEIC` is the side view. `wristcam-1.png` through `wristcam-5.png` are the later ball frames, not an empty-blade reference. |
| `outputs/wristcam-five-positions.jpg` | Annotated ball detections from the five stills. |
| `~/Desktop/SO101-camera-calibration/PRINT-1_charuco-board_A4-landscape.pdf` | Actual lens target. The local `output/pdf/so101-checkerboard-15mm.pdf` is an unused plain checkerboard, not compatible with the ChArUco tool. |
| `outputs/calibration/20261222-004527/` | Selected raw session; `20261222-004005` is the earlier comparison session. Keep both. |

## Preliminary grip transfer

This was an **in-memory experiment**; no new arm profile or weights were saved.
Start from the recovery checkpoint's embedded profile. Compared with the
[Phase 1 benchmark](experiments.md#selected-phase-1-controller), the only changes
were the estimated grip geometry and compensating roll at home:

| Simulation quantity | Phase 1 | Exploratory level grip |
|---|---|---|
| Blade center in `gripper`, mm | `[2.1, 0, -217]` | `[9.1, 0, -214]` |
| Blade quaternion, `wxyz` | `[0.5, -0.5, 0.5, -0.5]` | `[sqrt(0.5), -sqrt(0.5), 0, 0]` |
| Wrist roll home | Phase 1 home | Phase 1 home minus π/2 |

The estimated lateral offset is `-7.9 + 34/2` mm; depth is `105 + 178 - 69` mm.
The mount rotation is +90° about gripper Z, canceled by the simulated home roll
so the world blade axes stay unchanged. **These are not robot joint targets.**
Changing only `jaw_tip_from_butt_mm` will not reproduce this: `measured_paddle`
in `sim/model.py` assumes a thickness-based grip. Preserve `configs/taped.json`
and the checkpoint baseline when implementing a separate revised profile.

`sim.eval_policy.evaluate` ran the same frozen policy, seeds 63000–63039 and
delays 0–4, for 10 seconds per trial. No unstable accelerations were reported.

| State-only result | Phase 1 | Exploratory level grip |
|---|---:|---:|
| Normal | 194/200 | 194/200 |
| Two scheduled pushes | 151/200 | 152/200 |
| Normal mean center distance | 12.35 mm | 12.33 mm |

These are paired starts reused at five delays, not independent hardware trials.
The one-trial difference is not evidence of improvement. A prior +1.5° pitch
stress test reduced normal success to 62% before re-leveling. Verify level, then
evaluate measured perception and dynamics before deciding on fine-tuning.

## Ball detection and resize check

An exploratory OpenCV check (not yet a shipped tracker) thresholded the full
frame in HSV from `(3, 105, 70)` to `(33, 255, 255)`, applied a 5 × 5 opening,
then fit an ellipse to the largest external contour. Mean fitted diameters at
1080p, in file order: center 226 px, near handle 312, far tip 171, left 197,
right 208. These were approximate placements, **not** known millimeter offsets.
The ball can project above the blade outline; do not restrict detection to black
rubber pixels. Reject distractors and missing detections before using live data.

| Processing size | Detected | Diameter range | Max center difference vs 1080p |
|---|---:|---:|---:|
| 1920 × 1080 | 5/5 | 171–312 px | Reference |
| 960 × 540 | 5/5 | 85–156 px | 0.21 original px |
| 640 × 360 | 5/5 | 56–103 px | 0.36 original px |

Start with 1080p acquisition and 960 × 540 software processing. The check used
`cv2.INTER_AREA` and mapped each detected coordinate back with
`original = (resized + 0.5) * (original_size / resized_size) - 0.5` per axis.
Add the crop origin if using a region of interest. Then use the original camera
matrix and distortion once, not a second scaled matrix. Verify field of view and
pixel mapping before changing native capture mode. No moving-ball accuracy,
throughput or latency has been measured. Software resizing does not reduce USB
capture time.

## Next steps, in order

1. **Measure the mount.** Make a flat, printable, paddle-sized fiducial target
   with known center, handle axis, scale check and asymmetric IDs. Align it with
   the actual blade; measure paper/backing thickness. Check marker readability
   at the shallow angle. Use the selected intrinsics and known 3D-to-image
   correspondences to solve pose. Reject flipped planar solutions using the
   visible side and physical camera location. Check repeatability after reseating
   the target. Don't reuse the detached lens board's per-image poses.
2. **Define and validate coordinates.** Use the [simulation axes](simulation.md#custom-profile-conventions):
   blade mid-plane center, X across, +Y toward tip, +Z out of the black face.
   In meters, the face is at `z=0.00475`; a resting ball center is at `z=0.02475`.
   Save the transform direction explicitly, e.g. `p_camera = R @ p_blade + t`
   in OpenCV axes (right, down, forward). Validate with a live overlay and
   separate, measured ball placements at center and offsets along both axes.
   Report bias, spread and worst error by axis. Initial goals: under 3 mm across
   and 5 mm along the blade; these are goals, not achieved results.
3. **Reproduce the view.** Add the new grip separately and attach a fixed camera
   to the moving assembly. Invert the measured pose and convert OpenCV axes to
   MuJoCo camera axes (right, up, backward). Match pixel projections and lens
   distortion against real frames, including the near edge and far tip. Do not
   apply lens distortion twice. Keep headless state-only training available.
4. **Test the same estimator in simulation and on recorded frames.** Compare
   true state, training noise and camera-derived positions on paired seeds. Keep
   the [30 Hz observation and velocity filter](simulation.md#control-loop) in
   meters, including reset behavior. Measure frame age, jitter, dropouts, motion
   blur and end-to-end latency separately from simulated command delay. Benchmark
   processing sizes before choosing one. Calibrate actual servo response, home
   and safe limits separately before any powered balancing attempt.
