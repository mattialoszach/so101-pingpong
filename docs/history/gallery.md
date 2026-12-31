# Phase 2 · Retaped grip and wrist camera

> Earlier work, kept for reference. See the [current plan](../plan.md).

## Matching the hardware

![Real and simulated paddles with the handle taped to the fixed right jaw and the left jaw open](../../assets/report/phase2-grip.jpg)

**Hardware at left, MuJoCo at right.** Only the fixed right jaw supports the
handle. The moving jaw stays clear of the tape. The model uses the reported
69 mm grip depth and approximates the opening with the simulated joint limit.

## Measuring the wrist camera pose

![Eight numbered markers on the paddle, with the fitted blade rim and coordinate axes overlaid](../../assets/report/phase2-markers.jpg)

The wrist camera sees the paddle at a shallow angle. The eight printed markers
give it known points across the face. The green outline is the modeled rim;
the arrows show the fitted blade axes. This is placement 2 of 3 from the
[retaped calibration](phase2.md#retaped-candidate), December 22, 2026.

![Real wrist capture alongside the same marker pattern rendered using the fitted camera pose](../../assets/report/phase2-wrist-pair.jpg)

The 32 corresponding corners in this pair differ by **2.32 pixels RMS** at
1920 × 1080. This image contributed to the fit. It checks the rendering, not
the accuracy of a real ball's estimated position.

## From markers to a ball

![MuJoCo wrist view of an orange ball resting at the center of the black paddle](../../assets/report/phase2-sim-ball.jpg)

The same [camera profile](../../configs/wrist-retaped.json) now looks at a
simulated 40 mm ball placed at the blade center. Unlike a freely placed real
ball, its position is known exactly, so we can measure the detector's error.

![Real and simulated wrist views of a ball near the tapered handle](../../assets/report/phase2-ball-pair.jpg)

**Near the handle, placement 15 of 16.** The real wrist view is on the left.
On the right, the simulated neck now tapers beneath the rubber instead of
blocking the bottom of the ball. Across the 16 saved pairs, the rendered ball
was **5.93% larger in diameter** at the median. Each render uses the position
estimated from its real image, so this is a size comparison, not an XY accuracy test.
The [diameter investigation](phase2.md#diameter-investigation) compares those
same outlines with an analytic projection and all three target placements.

---

Keep only new views that document a change or result for this setup. Label real
and simulated views and note the run or calibration session. Leave raw recordings,
earlier mounts and intermediate renders out of the gallery.
