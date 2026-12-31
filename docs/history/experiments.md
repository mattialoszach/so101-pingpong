# Phase 1 experiment record

> Earlier work, kept for reference. See the [current plan](../plan.md).

## Run history

1. Check the released controller in the reference simulation, then evaluate it on
   the measured paddle. These are transfer checks, not training initializations.
2. Train `taped-seed0` from scratch locally to update 200, then resume on Modal.
   Freeze update 1,050. Stop at 3,350 of 9,500 (10,291,200 transitions) because
   rolling success was no longer a useful proxy for recovery. The upstream release
   contains update 9,350; its learning curve was not available. Tied rolling success
   replaces `best.pt`, so the saved iteration does not establish when learning peaked.
3. Warm-start a distinct recovery run from 1,050, not from 3,350. The first attempt
   was preempted before a checkpoint. `recovery-v2` finished 100 updates (307,200
   additional transitions, seed 7). Use the [training guide](training.md#recovery-experiment)
   for the exact commands. The update numbers below are relative to each run.

### Exploratory push checks

Seeds 30000–30039, five delays, 200 trials per cell. This set informed the decision
to fine-tune and is **not** the final holdout. The upstream controller used its
own state-only model, so it is not a controlled comparison on the same paddle.

| Checkpoint | Normal | One push | Two pushes |
|---|---:|---:|---:|
| Taped 1,050 | 97.5% | 90.5% | 79.0% |
| Taped 3,050 | 96.5% | 77.0% | 49.5% |
| Taped 3,150 | 97.5% | 73.0% | 41.0% |
| Taped 3,300 | 98.5% | 64.0% | 35.5% |
| Taped 3,350 | 98.5% | 59.0% | 34.5% |
| Upstream 9,350 | 99.0% | 74.0% | 38.5% |

The deterioration on these trials motivated the experiment. It does not prove
that further training always causes overfitting. Recovery also changed the learning
rate, seed and optimizer state; this was not an ablation isolating pushes alone.

## Selected Phase 1 controller

Use `weights/taped-recovery-100.pt` for state-only simulation on a level paddle.
Keep `weights/taped-1050.pt` as the comparison policy. The recovery run on Modal
(`recovery-v2`) selected update 100 from 25/50/75/100: two-push validation scores
were 77/77/77/78% versus 74% for the baseline (seeds 41000–41019, five delays).

Held-out results, seeds 63000–63039, 200 trials per cell:

| Scenario | Frozen 1050 | Recovery 100 |
|---|---:|---:|
| 10 s normal | 97.5% | 97.0% |
| 60 s normal | 97.0% | 96.5% |
| One push | 75.5% | 78.0% |
| Two pushes | 67.5% | 75.5% |
| −1.5° / +1.5° pitch | 88.5% / 67.0% | 85.5% / 62.0% |
| Same offsets, home leveled | 97.5% / 97.5% | 97.0% / 97.0% |

Normal 10 s mean center error was 12.57 vs 12.36 mm; mean joint RMS speed
0.0775 vs 0.0663 rad/s and RMS acceleration 3.22 vs 2.43 rad/s². No bad
accelerations were flagged by MuJoCo in 3,200 trials. These are paired sample
results, not guarantees. Recovery traded one normal success per 200 trials for
better disturbance recovery. Verify actual pitch and level before hardware use;
feedback alone did not compensate reliably. No perception or real servo tests yet.

```sh
uv run --locked python -m sim.eval_policy --controller weights/taped-recovery-100.pt --seed 63000 --nudges 2
```

The 1,500 validation trials used seeds 41000–41019. The final 3,200 used disjoint
seeds 63000–63039, repeated across delays and conditions. Do not pool those with
exploratory results. In the two-push holdout the baseline succeeded 32/31/28/26/18
times out of 40 at delays 0 through 4; recovery succeeded 34/34/34/29/20 times.
High latency remains a limitation. A future policy comparison needs fresh seeds.

## Early taped baseline

Run from the project root with `uv`. The local seed-0 baseline started from scratch
and paused at update 200 (614,400 transitions) on the original 9,500-update schedule.
`weights/taped-200.pt` is that policy, not the released model. The first two commands
evaluate it without training; the third reproduces the run under a fresh name.

```sh
uv sync --locked
uv run --locked python -m sim.eval_policy --controller weights/taped-200.pt
uv run --locked python -m sim.eval_policy --controller weights/taped-200.pt --seed 20000
uv run --locked python -m sim.train_controller --name taped-repro --profile configs/taped.json --stop-at 200
```

| Taped simulation, 40 starts per delay | 0 frames | 1 | 2 | 3 | 4 | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Hold targets, seeds 10000–10039 | 0 | 0 | 0 | 0 | 0 | 0/200 |
| Released policy, same seeds | 40 | 39 | 39 | 37 | 37 | 192/200 |
| Taped PPO, same seeds | 39 | 39 | 39 | 39 | 39 | 195/200 |
| Taped PPO, seeds 20000–20039 | 40 | 40 | 40 | 40 | 38 | 198/200 |

The 393/400 result uses **80 unique starts** across five delays, not 400 independent
starts. All five first-set failures were seed 10003. At delay 2 the observation reported
about −21 mm along the blade when the actual offset was −63 mm. This illustrates why
the next phase must validate the estimator, not just the controller. The randomized
noise model is unchanged. These results do not establish hardware success.

`--controller` defaults to the upstream checkpoint for regression checks. To test that
policy or `--zero` on the taped paddle, pass `--profile configs/taped.json` explicitly.

## Reproduce the reference benchmark

Run from the repository root with `uv` (Python 3.12, MuJoCo 3.17.0, PyTorch 2.11.0).

```sh
uv sync --locked
uv run --locked python -m sim.eval_policy --zero --json outputs/zero.json
uv run --locked python -m sim.eval_policy --json outputs/reference.json
```

Each command runs 40 starts (seeds 10000–10039), each repeated at five fixed command
delays. All other randomization stays on. The policy uses its mean action, not a sample.
Success requires remaining on the blade for all 300 steps **and** finishing within
60 mm of center. A zero command holds the initial servo targets; it does not freeze the arm.

| Local evaluation, reference profile | 0 frames | 1 | 2 | 3 | 4 | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Hold targets | 0/40 | 0/40 | 0/40 | 0/40 | 0/40 | 0/200 |
| Released PPO | 40/40 | 40/40 | 40/40 | 40/40 | 39/40 | 199/200 |

These are local simulation results, not a new training result or an estimate of real
performance. The 200 cases are paired across delays, not 200 independent initial states.
The upstream evaluation uses a different random stream, including image randomization.
This implementation removes those draws and refreshes MuJoCo's derived constants after
mass changes. Nominal dynamics and rewards were also compared to the pinned source over
322 control steps across 12 starts (maximum absolute reward difference below 2e-14).

## Handoff to later phases

**Update:** [Phase 2](phase2.md) records the completed lens calibration, revised
physical grip and preliminary transfer check. The following is the original Phase 1 plan.

Keep the controller frozen while validating perception. Calibrate the InnoMaker
intrinsics and distortion, check CAD-derived extrinsics against real images, and
validate estimated blade-plane positions against known points. Keep the same metre
units, axes, reset behavior and EMA filter as [the simulation](../simulation.md#control-loop).
Test the complete pipeline in simulation before hardware use. Measure actual mount
pitch, servo response and end-to-end latency rather than treating the stress-test
angles or reference parameters as measurements. No real-world success rate follows
from these trials.
