# Phase 2 handoff — December 22, 2026

**Retaped grip: three-placement repeatability passed.** The [candidate profile](../configs/wrist-retaped.json)
uses session `20261222-125323` and the same reported 69 mm grip measurement.
The [16 resting-ball pairs](#record-balls-on-the-retaped-mount) show a median
5.93% larger rendered diameter. Next, test read-only tracking with the arm
supported, level and powered off. Do not mix in pre-retape session `20261222-014730`.

| Item | Status |
|---|---|
| Lens and distortion | [Selected JSON](../configs/vision/innomaker-1920x1080.json), 0.281 px fit, 0.299 px on the earlier session. [Procedure and verification](calibration.md). |
| Extrinsics | Retaped [PADDLE-1](../output/pdf/so101-paddle-1-a4.pdf): three placements with 8 IDs each, assumed 0.10 mm paper. Camera center `[+1.8, −215.1, +60.6]` mm in blade axes. |
| Paddle visibility | Compared 16 saved stationary ball images on the retaped mount. No measured ball coordinates or motion test yet. |
| Physical grip | Taped to the fixed right jaw only, moving left jaw fully open. Simulated level pose; not a robot command. |
| MuJoCo | Opt-in retaped profile with a fixed wrist camera and offline lens warp. State-only control, no camera feedback. |
| Controller | Keep `weights/taped-recovery-100.pt` frozen. No real servo calibration, robot deployment or measured closed-loop success. |

## Resume on the current mount

**No new calibration or static captures are needed if the mount is unchanged.**
The [gallery](gallery.md) shows the current grip and tapered handle. Use
`--profile configs/wrist-retaped.json` explicitly: `sim.wrist` defaults to the
older provisional mount. The profile, lens fit, printable target and selected
gallery images are in Git. `outputs/` is local to the capture Mac.

From the repository root, replay the fit without opening the camera:

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle --solve outputs/extrinsics/20261222-125323
```

Expect `candidate`, three placements and 2.46 px pooled RMS. Replace `--solve`
with `--preview` for the live, read-only XY overlay. Both commands require the
original session including its PNGs. On a fresh clone without those files,
[render the committed profile offline](../README.md#phase-2--wrist-camera-and-perception)
instead. Do not use gallery JPEGs as calibration input.

**Next implementation:** build a read-only tracker around `detect_ball` in
`vision/extrinsics.py` and the camera loop in `vision/calibrate_paddle.py`.
Log timestamps, XY, velocity and missed detections. Measure stationary jitter
and dropouts before trying slow rolls. Reset velocity on lost tracking rather
than differentiating across gaps. Compare against the [30 Hz simulation
filter](simulation.md#control-loop) without changing the frozen policy.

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
- Looking from handle to tip with the black face up, the fixed jaw is on the
  **right** of the 34 mm wide handle. The moving jaw is parked fully left,
  outside the tape. The handle is not clamped between two jaws. The physical
  angle, tape slip and camera/bracket mass were not measured; the simulated
  opening uses the model limit and the 35 g wrist load is a proxy.

### Local evidence (not in Git)

| Location on the capture Mac | Contents |
|---|---|
| `outputs/extrinsics/20261222-125323/` | Current mount: session settings, three target PNGs and `extrinsics.json`. Keep the whole folder for replay and preview. |
| `outputs/wrist-balls-retaped/` | 16 raw PNGs on bare rubber, freely placed, not measured XY. |
| `outputs/wrist-retaped/`, `outputs/wrist-ball-check-retaped/` | Rendered pairs and `comparison.json` for targets and balls respectively. The second folder also contains `handle-comparison.jpg` (real, old box, tapered neck). |
| `~/Desktop/Pingpong_Photos_4/` | Retaped mount: `IMG_7456.HEIC` through `IMG_7460.HEIC`, plus `wristcam-1.png` (1920 × 1080 empty blade). Not a calibration target capture. |
| `~/Desktop/Pingpong_Photos_3/` | `IMG_7432.HEIC` through `IMG_7439.HEIC` show the mount; `IMG_7438.HEIC` is the side view. `wristcam-1.png` through `wristcam-5.png` are the later ball frames, not an empty-blade reference. |
| `outputs/wristcam-five-positions.jpg` | Annotated ball detections from the five stills. |
| `~/Desktop/SO101-camera-calibration/PRINT-1_charuco-board_A4-landscape.pdf` | Actual lens target. The local `output/pdf/so101-checkerboard-15mm.pdf` is an unused plain checkerboard, not compatible with the ChArUco tool. |
| `outputs/calibration/20261222-004527/` | Selected raw session; `20261222-004005` is the earlier comparison session. Keep both. |

## Preliminary grip transfer

The table below is historical, not the corrected right-jaw mount. The retaped
profile uses the opposite roll compensation and an open moving jaw. It passed
a separate state-only smoke check (seeds 63000–63001, delays 0–4, 10/10).

The initial in-memory experiment is now reproducible with `--profile configs/wrist-provisional.json`.
Compared with the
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
`jaw_model.grip_axis: width` selects the handle width, rotated mount and
compensated home. Leaving it unset preserves the thickness grip. `configs/taped.json`
and the checkpoint baseline are unchanged.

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

## Real vs simulated wrist views

### Retaped candidate

Replay of all three native frames reproduced the saved fit. Each seating passed
the individual limits (RMS 1.41, 1.45, 1.38 px; worst corner 2.67 px). The pooled
fit is 2.46 px RMS, 5.05 px worst. Maximum disagreement on ball-plane probes was
1.46 mm X and 2.77 mm Y (limits 2 and 3 mm). These measure repeatability, not
absolute accuracy. The earlier incomplete `20261222-124600` attempt is excluded.

```sh
uv run --locked --extra vision python -m sim.wrist --profile configs/wrist-retaped.json \
  --output outputs/wrist-retaped --targets outputs/extrinsics/20261222-125323/capture-0[123].png
```

At 1920 × 1080 the projected vs rendered target RMS was 0.27 px. Render vs
real RMS was 3.08, 2.32 and 1.77 px respectively (32 corners per fit image).
The nine synthetic ball probes described below gave worst absolute errors of
0.12 mm X and 0.63 mm Y. No measured real ball positions were saved.

### Pre-retape reference

The provisional profile freezes the two-placement fit, not a final calibration.
Reproduce the comparison on the capture Mac (omit `--targets` for simulation
alone). No camera or robot connection is needed for rendering:

```sh
uv run --locked --extra vision python -m sim.wrist --xy-mm 3.9 -23.8 \
  --targets outputs/extrinsics/20261222-014730/capture-0[12].png
```

`outputs/wrist/` contains `target.png`, `ball.png`, paired JPEGs and
`comparison.json`. The example ball XY comes from the free-preview screenshot,
not an independent measurement. The target geometry uses the same marker IDs,
sizes and placement as the PDF, without its text and alignment graphics.

| Full-resolution corner comparison | All RMS | Handle RMS | Tip RMS | Worst |
|---|---:|---:|---:|---:|
| MuJoCo projection vs rendered target (32 corners) | 0.31 px | 0.25 px | 0.27 px | 0.68 px |
| Rendered vs real placement 1 (28 shared corners) | 2.58 px | 2.83 px | 2.63 px | 4.65 px |
| Rendered vs real placement 2 (28 shared corners) | 2.58 px | 2.70 px | 2.33 px | 4.09 px |

These are **fit images**, not held-out evidence. Seven markers were detected in
each real image, eight in simulation. The blade is a disk, not an exact model
of the neck, tape, gripper opening or actual background. The same detector
recovered nine synthetic resting locations (center, ±50 mm axes, ±35 mm diagonals)
with maximum absolute errors of 0.13 mm X and 0.45 mm Y. That checks software
consistency, not physical accuracy or moving-ball performance.

### Record balls on the retaped mount

The December 22 run in `outputs/wrist-balls-retaped` yielded 16 saved frames.
The detector found a ball in each frame and its corresponding render. The
old box handle obscured part of the simulated ball in [frame 15](gallery.md#from-markers-to-a-ball);
the tapered neck resolved that miss without changing the detector. Rendered
diameters were 3.37–7.42% larger (median 5.93%). The median apparent diameter
in the real images was 37.61 mm for a nominal 40 mm ball. The cause of the
size difference is not established. Use fresh directory names for another run.

Keep the **same mount** and level, powered-off arm. Remove
the paper, use a new recording directory and pause the orange ball at any few
locations. No marks or timed key presses. **Q** finishes recording.

```sh
uv run --locked --extra vision python -m vision.calibrate_paddle \
  --preview outputs/extrinsics/20261222-125323 --record-balls outputs/wrist-balls-retaped
uv run --locked --extra vision python -m sim.wrist --profile configs/wrist-retaped.json \
  --output outputs/wrist-ball-check-retaped --balls outputs/wrist-balls-retaped/ball-*.png
```

Recording accepts a new or empty folder. It saves up to 16 unannotated PNGs,
≥15 mm apart by estimated XY and steady for 0.45 s. If the orange outline never
appears, press **D** during recording to save a raw `diagnostic-*.png` even
without a detection. These files do not count as samples or enter calibration.
The detector accepts a paler orange rim under bright lights but still requires
an orange interior and checks the sphere geometry and apparent size. The comparison
renders a 40 mm sphere at each inferred XY and reports signed diameter differences
in percent (rendered minus observed, divided by observed). This tests size
consistency, not XY ground truth. The detector already rejects implausible sizes
(more than about 6 mm from 40 mm), so retained frames cannot measure failure rate.
Do not use the pre-remount stills or screenshots as raw inputs.

## Historical ball detection and resize check (pre-retape)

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

1. **[Implement read-only tracking](#resume-on-the-current-mount).** Check the
   diameter discrepancy before relying on metric estimates. Recalibrate if the
   mount changes.
2. **Validate coordinates independently.** Use the [simulation axes](simulation.md#custom-profile-conventions):
   blade mid-plane center, X across, +Y toward tip, +Z out of the black face.
   In meters, the face is at `z=0.00475`; a resting ball center is at `z=0.02475`.
   The saved transform is `p_camera_m = R @ p_blade_m + t_m` in OpenCV axes
   (right, down, forward). A live overlay is a visual check only. For a metric
   accuracy claim, use [independently measured ball placements](calibration.md#optional-independent-accuracy-check).
   Report bias, spread and worst error by axis. Initial goals: under 3 mm across
   and 5 mm along the blade; these are goals, not achieved results.
3. **Keep the simulation provisional.** Review the raw captures, independent
   accuracy results and 69 mm jaw datum before selecting a final pose. The
   profile is a snapshot; a new calibration does not overwrite it automatically.
4. **Test the same estimator in simulation and on recorded frames.** Compare
   true state, training noise and camera-derived positions on paired seeds. Keep
   the [30 Hz observation and velocity filter](simulation.md#control-loop) in
   meters, including reset behavior. Measure frame age, jitter, dropouts, motion
   blur and end-to-end latency separately from simulated command delay. Benchmark
   processing sizes before choosing one. Calibrate actual servo response, home
   and safe limits separately before any powered balancing attempt.
