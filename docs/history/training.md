# Training and evaluation

> Earlier work, kept for reference. See the [current plan](../plan.md).

Run commands from the repository root after `uv sync --locked`. Local runs use the
host CPU. Modal commands use a separately installed, authenticated Modal CLI and
consume credits. No cloud account is needed to evaluate the bundled weights locally.

## Train and resume

`sim/vec_env.py` batches four environments per spawned worker. `sim/ppo.py` uses
separate 2×256 tanh actor and critic networks, a Gaussian policy with learned log std,
GAE (0.99, 0.95), PPO clip 0.2, up to 10 epochs × 8 minibatches, KL stop 0.03,
gradient norm cap 0.5, reward scaling 0.1 and Adam with linear decay from 0.0003.
`sim/train_controller.py` defaults to 6 workers × 4 environments × 128 steps × 9,500
updates = **29,184,000 transitions**. CPU training keeps the same batch and network on
macOS and Linux. To use less RAM try `--workers 3 --envs-per-worker 4 --steps 256`.

```sh
uv run --locked python -m sim.train_controller --name trial --stop-at 10
uv run --locked python -m sim.train_controller --name trial --resume --stop-at 20
uv run --locked python -m sim.eval_policy --controller outputs/controller/trial/last.pt
```

Omit `--stop-at` for a full run. It pauses at an absolute iteration without shortening
the learning-rate schedule. Use a new name for each fresh run. `config.json` records
the resolved profile and training settings. `log.csv` contains PPO diagnostics and
rolling training statistics from the last 200 completed episodes. `last.pt` saves the
optimizer, model, Torch RNG and settings; `best.pt` tracks highest rolling training
success at save points after at least 100 episodes. Evaluate both on fixed seeds;
training success includes exploration and is not a benchmark. Resume restores the
saved settings and profile, not CLI overrides, and starts newly seeded simulation
episodes. It is not bitwise identical to uninterrupted training.

## Modal

Use an authenticated Modal CLI (tested with 1.7.0). The launcher uses the same lockfile,
8 CPU cores, 8 GiB of RAM and no GPU. Simulation code, model assets, the baseline
checkpoint and `configs/` are mounted as project inputs. Runs consume credits. The default
stop is 200 updates; use `--stop-at 9500` explicitly to finish. Never run two writers
with the same name. Checkpoints live on the `so101-pingpong-runs` volume.

```sh
modal run modal_train.py --name trial-cloud --profile taped --stop-at 200
modal run --detach modal_train.py --name trial-cloud --resume --stop-at 9500
modal volume get so101-pingpong-runs trial-cloud/last.pt outputs/trial-cloud.pt
uv run --locked python -m sim.eval_policy --controller outputs/trial-cloud.pt
```

### Simulation snapshots

Run `modal run modal_snapshots.py --name taped-seed0 --seed 10000` to render a separate
randomized evaluation on Modal. It reads the most recently committed `last.pt` from
the training volume in read-only mode. No robot, camera feed or local simulation is
involved. The three PNGs in `outputs/snapshots/<run>/<update>-<seed>/` show the full
arm at 1 s, a close-up at 5 s and a top view at 10 s. If the episode ends early, the
command reports the failure rather than substituting another episode.

The render scene copies joint and free-ball poses from the headless simulation. The
handle, tape, colors and reference camera housing are illustrative; they are not used
for contact, state estimation or training. Snapshot jobs use separate Modal compute.

## Recovery experiment

To reproduce the **baseline schedule** on Modal under a fresh name, run the
following. The original first 200 updates ran locally. Moving them to Modal or
changing the resume boundary can change the learned weights. For the recorded
recovery experiment, skip this step and use the bundled `weights/taped-1050.pt`.

```sh
modal run modal_train.py --name my-baseline --seed 0 --stop-at 200
modal run modal_train.py --name my-baseline --resume --stop-at 1050
modal volume get so101-pingpong-runs my-baseline/last.pt outputs/my-baseline-1050.pt
```

`weights/taped-1050.pt` is the frozen seed-0 baseline, not a resumed optimizer.
`--recovery` starts a separate 100-update run from those weights with a fresh Adam
optimizer, learning rate 5e-5 decaying linearly, snapshots every 25 updates and
the original 3,072 transitions per update. The original run remains untouched.
Half the resets in expectation retain ordinary balancing. In the other half, one
or two world-XY velocity increments are scheduled at ticks 30–279. The speed
ramps from zero to a random 0.10–0.25 m/s over 30 updates, sampled at reset.
The reward, 29 inputs, five actions, physics and sensor randomization are unchanged.
Baseline training has no pushes unless `--push-ramp` is positive.

```sh
modal run modal_train.py --name my-recovery --recovery --seed 7
modal run modal_eval.py::benchmark --run my-recovery --trials 20 --seed 41000
modal run modal_eval.py::benchmark --run my-recovery --iterations 100 --holdout --seed 63000 --trials 40
```

Compare the baseline and snapshots on matched validation seeds across delays 0–4.
Prefer two-push success while checking that normal balancing, one-push recovery
and motion remain competitive. The last command evaluates the chosen update on
separate seeds. The 40 starts are reused across the five delays, not 200 unique starts.
The holdout adds 60 s without pushes, and ±1.5° longitudinal pitch about the jaw
tip both before and after a simulated wrist-flex home correction. These offsets
are stress tests, not measured mounting angles. No policy receives the pitch.
JSON records are in `outputs/<run>/evaluation-<seed>.json`.

Each trial uses a deterministic mean action with noisy observations. Push tests
use a separate RNG (seed + 777) and fixed 0.25 m/s kicks as in the reference.
Counts refer to scheduled kicks: an early fall is a failure even before a kick;
equal ticks collapse to one kick. Distance is the mean true blade-plane error
over executed ticks. Motion statistics are per-episode RMS across five joints
at 30 Hz, with acceleration estimated from sampled velocity differences. These
are simulation diagnostics, not servo safety limits. Trial means include failures.

## Evaluate without retraining

```sh
uv run --locked python -m sim.eval_policy --controller weights/taped-recovery-100.pt --seed 63000 --seconds 60 --json outputs/long.json
uv run --locked python -m sim.eval_policy --controller weights/taped-recovery-100.pt --seed 63000 --pitch 1.5 --level --json outputs/leveled.json
```

Omit `--level` to test uncompensated pitch. Use `--nudges 1` or `--nudges 2` for
pushes. The per-episode JSON includes delay, true center distance, joint motion,
applied push count, termination length, success and instability flags. See the
[experiment record](experiments.md) for the distinction between runs and seeds.

`modal_eval.py` reads `iter-<update>.pt` from the named recovery run on the volume;
it does not upload local recovery weights. The frozen baseline is always included.
The JSON path depends on run and seed, so change either to keep repeated reports.
For interrupted training, resume only if a complete `last.pt` exists. Otherwise use
a fresh run name. Do not pass `--init` when resuming. A frozen policy has no Adam
state and cannot substitute for `last.pt`.
