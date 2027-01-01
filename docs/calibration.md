# Calibration

Three things have to be known: the lens, where the camera sits relative to the paddle, and the arm.

## Lens

Only needed once per camera, or if somebody turned the lens. Our result is in
[innomaker-1920x1080.json](../configs/vision/innomaker-1920x1080.json) (0.28 px error). For another camera,
print a ChArUco board with 9 × 6 squares of 28 mm and 21 mm markers (`DICT_5X5_100`), lay it flat and run

```sh
uv run python -m vision.calibrate --camera 0
```

Move the camera around the board until the coverage map is filled, about 30 pictures. **A** switches
automatic capture on and off, **C** fits, **Q** quits.

The program sets shutter, gain and white balance from
[camera-settings.json](../configs/vision/camera-settings.json), which needs `brew install libusb`.
`python -m vision.camera` shows the current values, `--apply` and `--reset` change them. If the picture has
strange colours and the ball is not found, this is the first thing to check.

## Camera to paddle

Needed every time the paddle or the camera was moved. The motors stay off.

1. Print the [marker sheet](paddle-target.pdf) at 100 % and check that both rulers are 100 mm long. Cut it out.
2. Lay it on the black rubber. The cross goes on the centre line, 73 mm from the tip, with the arrow
   towards the tip.
3. Run `uv run python -m vision.calibrate_paddle --camera 0 --thickness-mm 0.1` (0.1 mm is plain paper) and
   press **Space** for a picture. Lift the sheet, place it again and repeat until there are three pictures.
4. Afterwards a live view opens. Put the ball anywhere and compare it with the drawn position.

The result is saved as `extrinsics.json` under `outputs/extrinsics/`. Copy `R`, `t_m` and the session name
into `wrist_camera` in [mount.json](../configs/mount.json). Then retrain the position net, it only fits one
camera pose:

```sh
uv run python -m sim.train_estimator --output outputs/estimator.pt
```

Copy it to `weights/estimator.pt` and update its line in `weights/SHA256SUMS`, otherwise the arm program
refuses to start.

## Arm

We use the normal LeRobot calibration of the follower arm. On top of that the program needs to know in which
direction each joint turns. This is checked once by moving every joint a few degrees by hand, with the
torque off:

```sh
uv run python -m hardware.reference --serial USB_SERIAL
```

It prints the next step each time. Positive pan is clockwise seen from above. Positive shoulder, elbow and
wrist flex lower the tip of the paddle. Positive roll lifts the right edge, looking from the handle to the tip.
`--set-default` saves the finished session as the one to use.

The level position is measured again at the start of every run. The window asks for two angles from a phone or
spirit level, along and across the paddle, and both have to be within 0.5°.
