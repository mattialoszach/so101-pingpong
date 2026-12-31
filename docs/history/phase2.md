# Phase 2 handoff — December 22, 2026

> Earlier work, kept for reference. See the [current plan](../plan.md).

**Retaped grip: three-placement repeatability passed.** The [candidate profile](../../configs/wrist-retaped.json)
uses session `20261222-125323` and the same reported 69 mm grip measurement.
The [16 resting-ball pairs](#record-balls-on-the-retaped-mount) show a median
5.93% larger rendered diameter. The [hand-assisted replay](#hand-assisted-replay)
completed the initial camera checks. No further hand-rolling trials are needed.
Keep the arm supported, level and powered off. Do not mix in pre-retape session `20261222-014730`.

| Item | Status |
|---|---|
| Lens and distortion | [Selected JSON](../../configs/vision/innomaker-1920x1080.json), 0.281 px fit, 0.299 px on the earlier session. [Procedure and verification](../calibration.md). |
| Extrinsics | Retaped [PADDLE-1](../../output/pdf/so101-paddle-1-a4.pdf): three placements with 8 IDs each, assumed 0.10 mm paper. Camera center `[+1.8, −215.1, +60.6]` mm in blade axes. |
| Perception | 16 static pairs audited; 141 simulated motion frames checked; stationary and hand-assisted roll logs plus a 148-frame replay. No independently measured real coordinates or latency yet. |
| Physical grip | Taped to the fixed right jaw only, moving left jaw fully open. Simulated level pose; not a robot command. |
| MuJoCo | [Rendered camera feedback](#neural-estimator-and-camera-feedback) with the retaped profile, lens warp and frozen actor. The state-only benchmark is unchanged. |
| Controller | Keep `weights/taped-recovery-100.pt` frozen. [Five encoder calibrations verified](../calibration.md#read-only-arm-check); no verified level reference, servo response measurement or robot deployment. |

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
[render the committed profile offline](#retaped-candidate)
instead. Do not use gallery JPEGs as calibration input.

### Neural estimator and camera feedback

The [upstream design](https://github.com/zecice/so101-pingpong-balance/blob/a2e6f88b50e97b93e492debe4279d6047add6716/perception/estimator.py)
inspired the three-detection MLP, auxiliary velocity loss and runtime finite
differences. Our detector keeps the native HSV, silhouette and geometric gates.
Each accepted observation supplies the undistorted cone axis ratios X/Z and Y/Z,
sine of angular radius and a validity bit. Missing history is zero-padded. A
12 → 96 → 96 → 96 → 4 SiLU network predicts normalized blade XY and auxiliary
filtered velocity. **Only XY** enters the timestamp-aware velocity filter.
Both histories reset on loss, ambiguity, invalid time or gaps over 50 ms.
Nonfinite estimates and positions at or beyond 75 mm are rejected, not clamped.

```sh
uv run --locked --extra vision python -m sim.train_estimator --output outputs/new-estimator.pt
uv run --locked --extra vision python -m sim.check_tracking --estimator weights/retaped-estimator.pt
uv run --locked --extra vision python -m sim.eval_camera --episodes 4 --json outputs/nominal.json
uv run --locked --extra vision python -m sim.eval_camera --episodes 2 --visual-scale 0.944 --camera-delay 1 --drop-every 37 --json outputs/stress.json
uv run --locked --extra vision python -m sim.eval_camera --method neural --episodes 3 --seed 82000 --nudges 2 --json outputs/pushes.json
```

The trainer uses a randomly initialized network, seed 765432, 40 epochs of
AdamW, batches of 512 and a 0.025 auxiliary loss weight. It drives randomized
MuJoCo episodes with the checksum-verified frozen policy, noisy actions, wider
starts and occasional pushes. **Training uses analytic sphere observations**
from simulated XYZ and the calibrated transform, not 80,000 rendered images.
Augmentations include shared and per-frame center noise, angular scale 0.91–1.04
plus jitter, and truncated histories. No real coordinates, policy gradients or
upstream estimator weights are used. Camera and profile hashes must match on
load. Use new output paths; existing checkpoints and reports are not replaced.

December 22 run: 80,000 training samples (438 episodes), 8,000 validation
samples (43 separate episodes). Epoch 40 had the lowest validation RMS:
0.283 mm X, 2.666 mm Y. A second local run reproduced the checkpoint hash.
On the [same 141 rendered frames](#motion-check-without-hardware), neural XY
RMS was 0.109 / 1.318 mm and filtered velocity RMS 0.00089 / 0.01356 m/s.
Worst Y error was 7.50 mm versus 21.69 mm for geometry. Geometry remained
better on the 101 settled frames (0.033 / 0.342 vs 0.115 / 0.463 mm XY RMS).

**Closed loop:** each tick renders a native, lens-warped wrist image at the
current simulated blade-relative ball XYZ. The actor receives four camera values
plus the original 25 joint and action-history entries, never simulated ball
state. Missing or not-yet-delivered observations give a zero **increment** in
simulation; previously queued commands can still execute. This is not a robot
stop mechanism. Success uses the unchanged 300-tick/60 mm criterion.

| 10 s trials, each start repeated at command delays 0–4 | Neural | Geometry |
|---|---:|---:|
| Nominal, seeds 81000–81003 | 20/20 | 17/20 |
| Smaller visual outline + one sensor tick delay + every 37th frame dropped, seeds 81000–81001 | 8/10 | 5/10 |
| Two scheduled pushes, seeds 82000–82002 | 14/15 | Not run |

No unstable accelerations. The nominal neural run accepted all 6,000 frames.
The two neural stress failures occurred at command delays 3 and 4. The 0.944
visual multiplier approximates 1/1.0593; physics still uses a 40 mm ball. The
combined stress case is not a measurement of the real sensor delay or the cause
of the size gap. Closed-loop trajectories diverge; compare estimation errors
on the identical zero-action rolls instead. These small paired tests are not a
hardware qualification. Local reports: `outputs/camera-paired.json`,
`outputs/camera-stress.json`, `outputs/camera-pushes.json`.

**Read-only real replay** (no camera or arm connection):

```sh
uv run --locked --extra vision python -m vision.check_estimator --stills outputs/wrist-balls-retaped
uv run --locked --extra vision python -m vision.track_ball --replay outputs/tracking/20261222-133950-165052 --estimator weights/retaped-estimator.pt
```

The 16 independent real stills each start with empty history. Neural minus
geometry RMS was 0.50 / 1.31 mm, **not absolute accuracy**. The 148-frame
hand-assisted replay accepted 38 frames with 33 velocity samples. At frame
140, the neural center was 75.99 mm from center versus 73.14 for geometry;
the additional range check rejected it and reacquired at 141. Neither estimate
is a label. For actual error use `vision.check_estimator --measured FOLDER`
on a completed [independent check](../calibration.md#optional-independent-accuracy-check)
made on a copy of the same fit, not the freely placed stills.

### Read-only tracking

`vision.track_ball` reads the committed retaped transform and lens directly.
It does not need the capture Mac's `outputs/`, refit anything, load the policy
or connect to the arm. **Only use it on the unchanged mount.** After a slip or
remount, stop and [measure a new pose](../calibration.md#camera-to-paddle-pose);
the tracker does not automatically adopt a new session.

Support and level the **powered-off** arm. Remove PADDLE-1, keep the native
1920 × 1080 camera mode and close other camera windows. Run one command at a
time, changing the index if necessary. Add `--estimator weights/retaped-estimator.pt`
to use neural estimates in preview and logging; otherwise geometry is used.
Confirm the face, rim and orientation
before pressing **Space**. The preview does not count toward the trial.
**Q / Esc** or closing the window finishes early.

```sh
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial empty --seconds 5
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial stationary --seconds 20
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial roll --seconds 10
```

1. **Empty:** expect zero detections and no read errors. Check lighting and
   orange distractors instead of relaxing detector thresholds.
2. **Stationary:** repeat near center, handle and tip. Keep hands clear and
   the whole outline visible. Inspect `std_xy_mm` separately by axis, RMS
   velocity, speed p95, missed frames, longest dropout and timing gaps. These
   are repeatability checks, not accuracy. If the ball drifts, re-level and
   repeat. Investigate repeated losses or resets before rolling.
3. **Roll:** start slowly across X, then along Y, without lifting the ball.
   Right is +X and tip is +Y in the inset. The white arrow shows velocity
   direction (length capped). Check the signs, then remove and replace the
   ball to check reset behavior in a separate run. Do not interpret deliberate
   removals as ordinary dropouts, or motion spread as jitter.

Each run creates `outputs/tracking/TIMESTAMP/` or a **new** `--output DIR`.
`session.json` records the source and settings, `frames.csv` records every
read attempt, and `summary.json` separates detections from usable velocity
samples. Empty trials instead report false positives among received frames.
For `missing` rows, `rejection` records the largest candidate's first failed
check or `no_candidate` if no orange contour reaches the area threshold.
`summary.json` aggregates these under `rejections`. These are detector checks,
not labels for hand contact, physical support or absence of the ball.
Five consecutive failed reads stop the run. A wrong resolution is fatal.
No images are saved unless requested. For a short lossless replay, use a
fresh directory and leave about 1 GB free for 5 s at 30 Hz:

```sh
uv run --locked --extra vision python -m vision.track_ball --camera 0 --trial roll \
  --save-frames --seconds 5 --output outputs/tracking/roll-01
uv run --locked --extra vision python -m vision.track_ball --replay outputs/tracking/roll-01
```

Replay re-detects from native BMPs at the **logged timestamps**, not disk speed,
and writes a separate run. Frame saving can disturb cadence; use logs alone
for timing trials. The 16 independent stills are not a velocity sequence.

**Timing and units.** `timestamp_s` is monotonic host time immediately after
`camera.read()`, not exposure time. After the first trial, `read_ms` times that
call and `between_reads_ms` covers the previous read's return to this read's
start, including processing, display and logging. Compare `regular_median_ms`
with `gap_median_ms` to locate stalls. Replay retains original read timings
when available and remeasures processing. `processing_ms` covers detection and filter,
not capture, display or disk writes. Intervals include loop stalls; gaps are
not counts of lost USB frames. Neither number measures frame age or end-to-end
latency. XY is logged in mm; the filter uses metres and seconds. At 30 Hz it
matches [FdVel](../simulation.md#control-loop); off cadence it uses actual `dt`
and `alpha = 1 - 0.5 ** (30 * dt)`. Missing, ambiguous and failed reads leave
XY and velocity blank and clear history. First detections, reacquisition,
nonpositive intervals and gaps over 50 ms initialize velocity to zero. Only
`tracking` rows contribute to velocity statistics. A zero at reset is **not**
a measured stop.

### First live stationary trial

`outputs/tracking/20261222-133315-395133` (December 22, 20 s, camera 0,
1920 × 1080): **591/591 detections**, 29.50 Hz, 574 valid velocities. Mean
estimated XY was [−8.17, −24.12] mm, with population standard deviations
[0.009, 0.169] mm. Mean Y moved −0.51 mm between the first and last two
seconds; after removing a linear trend, Y spread was 0.044 mm. These data
cannot distinguish physical drift from imaging effects. Speed p95 was
1.42 mm/s. Median apparent diameter was 38.09 mm, not an independent size check.

Median frame interval was 33.02 ms, p95 33.98 ms. **16 intervals of 64.7–67.2 ms**
recurred every 36–37 frames, resetting velocity. Detection and filtering took
2.94 ms median, 4.00 ms maximum. The original log cannot separate camera waits
from display or other loop stalls. Keep reset rows out of motion estimates;
do not relax the 50 ms cutoff or treat a reset as a physical stop.

### First live roll

`outputs/tracking/20261222-133653-166596` (December 22, 20 s, 29.50 Hz):
115/591 frames with positions, 104 velocity samples. Six contiguous detection
stretches lasted 20, 21, 10, 2, 43 and 19 frames. All six started at zero
velocity; five further resets occurred during timing gaps. The longest stretch
ran from 11.91 to 13.36 s. Median tracked speed was 0.126 m/s, p95 0.235 m/s.
At frame 192, estimated Y jumped 35 mm in 32.5 ms just before detection ended;
the resulting 0.708 m/s peak is unverified. Median apparent diameter was 37.75 mm.

The 476 frames without estimates formed seven blocks, including the start and
end. **80.54% is not a measured detector failure rate.** No images were saved,
so off-paddle time, hand occlusion and missed visible balls cannot be separated.

All 16 long intervals recurred 36–37 frames apart. Median `camera.read()` time
rose from 13.78 to 46.70 ms while time between calls stayed at 19.24 vs 19.17 ms.
The extra wait is inside capture; this does not identify its hardware or driver
cause, count dropped sensor frames or establish exposure-to-host latency.

### Hand-assisted replay

`outputs/tracking/20261222-133950-165052` (December 22, 5 s): the operator
used a hand to keep the ball from falling. This is a visibility and reacquisition
check, not a free-roll benchmark. Replay matched all 148 original statuses and
estimates. Frames 1–98 cover the empty blade, entry and placement. Detections
ran from 99–117, 121–131 and 140–148. A finger overlapped the ball at 118–120;
at 132–139 the orange mask joined the wooden neck. A stricter saturation check
(115 instead of 45) put those eight centers about 79–84 mm from the blade
center, outside the 75 mm gate under the resting-plane assumption. Keep the
original gates and reset on loss. The 39 positions and 34 velocity samples
do not measure free-roll accuracy. The four timing gaps remain unexplained
inside camera reads. Do not repeat this difficult manual task to raise the
detection count; use the saved footage for further software checks.

### Motion check without hardware

```sh
uv run --locked --extra vision python -m sim.check_tracking
```

This replays zero-action `BalanceEnv` rolls (seeds 63000–63004, up to two
seconds each, stopping before terminal frames). It renders the ball at its
simulated blade XYZ in the wrist scene, including the initial 3 mm lift.
Neither estimator feeds back. The reference is true XY and **FdVel of true XY**,
not instantaneous world velocity. The check also compares the tracker's
velocity with `FdVel` on the same detected positions every tick.

| Paired measurements | Frames | RMS XY (mm) | RMS velocity XY (m/s) |
|---|---:|---:|---:|
| Camera, all | 141 | 0.156, 3.979 | 0.00220, 0.06108 |
| Training noise, all | 141 | 1.983, 7.469 | 0.00716, 0.01806 |
| Camera, settled | 101 | 0.033, 0.342 | 0.00012, 0.00093 |
| Training noise, settled | 101 | 1.994, 7.233 | 0.00723, 0.01783 |

Settled means tick ≥8 and center height within 0.5 mm of the resting plane.
All 141 frames were detected, **including** eight off-plane frames with up to
21.69 mm Y error. A plausible orange outline does not prove contact. These
ideal renders have no camera buffering, exposure blur or physical pose error.

## Physical setup

The target is a 12 V SO-101 follower, taped wooden paddle, 40 mm orange ball and
wrist-mounted InnoMaker. The old nearly edge-on view hid most of the rubber. In
the revised grip the camera looks over the handle at the **black face**. All five
sample ball outlines were visible, including near the handle. The view is still
shallow: check longitudinal error separately. Lighting was darker on the right.

- The paddle is approximately 147 × 146 × 9.5 mm, 112 g, with a 105 × 34 × 20 mm
  handle and balance point 140 mm from its butt. The modeled center is 178 mm
  from the butt. See [Phase 1 measurements](../simulation.md#taped-paddle).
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
| `outputs/tracking/` | New read-only trials, separate from calibration. Raw BMPs only with `--save-frames`. |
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

### Diameter investigation

On the capture Mac, run `uv run --locked --extra vision python -m vision.ball_size`.
It checks the original retaped target images, raw ball PNGs and matching
`comparison.json` and prints per-pair results and medians without writing to
any session. All percentages below are medians of paired ratios, not ratios of
medians. No ball observation entered the pose fit.

| Check on the same 16 images | Result |
|---|---|
| Rendered vs observed mean ellipse diameter | +5.93% (range +3.37 to +7.42%) |
| Rendered vs analytic distorted 40 mm sphere at the same estimated XY | −0.35% (range −0.40 to −0.30%) |
| Analytic sphere vs observed | +6.32% |
| Apparent diameter, pooled pose vs three individual fits | 37.61 mm vs 37.75, 37.53, 37.52 mm |
| Alternative colour-gradient edge instead of HSV outline | +4.07 px diameter, −2.66 mm Y, apparent 37.81 mm |
| Analytic sphere at the new XY vs gradient edge | +5.78% |

The analytic check projects the sphere's tangent circle through the selected
lens without MuJoCo. The edge check searches ±10 px around the fitted ellipse
on 360 radii; it can pick up shadows or background edges. It is a sensitivity
check, **not** ground truth. The renderer is slightly smaller than the analytic
prediction. Neither this rendering difference, choice of seating nor the tested
edge change explains the gap. They do not rule out a common pose or contour bias.

**37.61 mm is not a caliper measurement.** It assumes a center 20 mm above the
rubber. Let `H` be camera height above rubber, `d` the downward component of the
unit center ray and `s` the sine of the angular radius. For a resting sphere,
`r = H*s/(d+s)`. If pose and outline were exact, solving for both height of the
ball center and radius would give a median **38.43 mm** diameter and shift
estimated Y **+4.32 mm**. Alternatively, fixing diameter at 40 mm and holding
ray orientation fixed would require **2.28 mm more** camera-to-face height.
These are competing explanations, not corrections. Do not scale XY by 5.93%.

Measure this ball across several axes without compressing it, verify that it
rests directly on bare rubber, recheck the printed rules and target stack
height, then use independently measured positions. Preserve the original fit
and run any new validation captures on a **copy** of the session. Until then,
the physical cause and absolute XY accuracy remain open.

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

The initial proposal was 1080p acquisition and 960 × 540 processing. The check used
`cv2.INTER_AREA` and mapped each detected coordinate back with
`original = (resized + 0.5) * (original_size / resized_size) - 0.5` per axis.
Add the crop origin if using a region of interest. Then use the original camera
matrix and distortion once, not a second scaled matrix. Verify field of view and
pixel mapping before changing native capture mode. Software resizing does not
reduce USB capture time.

**Current choice: native 1920 × 1080.** On the capture Mac, replaying the 16
retaped PNGs from memory 12 times took about 1.8 ms median for native detection
vs 0.6 ms for a half-size trial (3 × 3 opening, quarter area threshold). Both
found all 16. The largest coordinate differences were 0.09 mm X and 0.50 mm Y;
median apparent diameter dropped another 0.15 mm at half size. Keep the same
native detector as calibration. These timings exclude capture, display and I/O.

## Next steps, in order

1. **Use the saved replay for diagnostics.** Check the
   [diameter hypotheses](#diameter-investigation)
   before relying on metric estimates. Recalibrate if the mount changes.
2. **Validate coordinates independently.** Use the [simulation axes](../simulation.md#custom-profile-conventions):
   blade mid-plane center, X across, +Y toward tip, +Z out of the black face.
   In meters, the face is at `z=0.00475`; a resting ball center is at `z=0.02475`.
   The saved transform is `p_camera_m = R @ p_blade_m + t_m` in OpenCV axes
   (right, down, forward). A live overlay is a visual check only. For a metric
   accuracy claim, use [independently measured ball placements](../calibration.md#optional-independent-accuracy-check).
   Report bias, spread and worst error by axis. Initial goals: under 3 mm across
   and 5 mm along the blade; these are goals, not achieved results.
3. **Keep the simulation provisional.** Review the raw captures, independent
   accuracy results and 69 mm jaw datum before selecting a final pose. The
   profile is a snapshot; a new calibration does not overwrite it automatically.
4. **Measure latency.** The real replay and synthetic feedback tests are complete.
   For a motor-free timing check, keep the arm supported and powered off. If a
   display can be placed in the wrist view **without moving the mount**, run
   `uv run --locked --extra vision python -m vision.check_delay --camera 0`.
   Show the entire marker including its white border. Q cancels. Marker zero is
   warmup. The next 30 transitions measure display request to first matching
   camera read, including display scheduling and host polling. This is neither
   pure exposure latency nor motor response. No physical delay run is recorded.
   Measure frame age, jitter, dropouts,
   motion blur and end-to-end latency separately from simulated command delay.
   Calibrate actual servo response, home and safe limits separately before any
   powered balancing attempt. The frozen policy is not a hardware controller.
