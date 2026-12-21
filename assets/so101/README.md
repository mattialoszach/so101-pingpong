# Model provenance

The ten collision STLs are unmodified SO-101 assets from TheRobotStudio/SO-ARM100,
`Simulation/SO101`, via `zecice/so101-pingpong-balance` at
`a2e6f88b50e97b93e492debe4279d6047add6716`. See `LICENSE` (Apache-2.0) and
`../../LICENSE.reference` (MIT, reference additions).

`arm.xml` is a modified, headless merge of that revision's `so101_new_calib_paddle.xml`
and `scene_balance.xml`. The original arm was generated with onshape-to-robot.
The reference widened joint ranges to fit a particular follower's calibration and used
STS3215 simulation defaults derived upstream from Open Duck Mini. These are not
12 V identification data or safe limits for another arm.

Local changes: remove visual meshes, materials, camera sensor, background and lighting;
retain arm collision meshes, the floor, the reference wrist payload inertials and the
40 mm, 2.7 g hollow ball. Set 480 Hz and move the fixed paddle body and controlled
servo parameters to `sim/model.py`, where they are applied before compilation.
No visual paddle mesh is distributed. The XML alone is not the complete environment.

The five additional STLs in `visual/` are unmodified base and wrist parts from the
same revision and license. Only `sim/snapshots.py` loads them for external views,
using the upstream visual transforms. They are not part of the training model.
