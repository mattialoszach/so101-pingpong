"""One measured, bounded correction between support removal and camera startup.

The STS3215 position loop has no integral action and the gearbox has static
friction, so a pitch joint can stay several ticks off its goal without moving.
The correction therefore closes the loop in software: it nudges each sagging
pitch goal by one tick every third period while the joint is stuck, waits while it is
moving, and leaves it once it is within one tick of level. It pushes back only
after an overshoot of more than three ticks, or to reduce a combined paddle
pitch error above two ticks, since smaller reversals make the
stuck joints hunt. It ends once all pitch joints have stayed still and settled
for eight periods. Total trim, goal-to-encoder gap, overshoot, per-period motion and
deadlines are bounded.
"""
from collections import deque
import json

import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.check_arm import MAX_SPREAD, read
from hardware.control import LIMITS, PERIOD, Stop
from hardware.start_panel import at_start, errors


MAX_TRIM = 26                       # total goal change per pitch joint, ticks
MAX_GOAL_GAP = MAX_TRIM + MAX_SPREAD
PITCH = ("shoulder_lift", "elbow_flex", "wrist_flex")
SAMPLES = 15
MAX_STEP = 8                        # motion per period allowed on a joint being corrected (breakaway)
TRIM_S = 4.0                        # closed-loop budget
NUDGE_PERIODS = 3                   # >= command latency: let each nudge reach the joint before the next
DONE_TICKS = 1                      # stop nudging a joint this close to level from its sag side
OVERSHOOT_TICKS = 3                 # push back only past this; smaller reversals make stick-slip hunt
HELD = 8                            # consecutive settled periods before trimming ends


def close_to_level(ticks, evidence):
    delta = errors(ticks, evidence.home)
    pitch = sum(evidence.signs[name] * (ticks[name] - evidence.home[name]) for name in PITCH)
    return at_start(delta, MAX_SPREAD) and abs(pitch) <= MAX_SPREAD


def correct_sag(follower, initial, clock, display, log, totals, *, feedback=None):
    evidence = follower.evidence
    home = evidence.home
    goal = initial.copy()
    last = None
    history = deque(maxlen=SAMPLES)
    totals["trim_steps"] = 0
    totals["trim_wait_samples"] = 0

    def sample(phase, delayed=None, moving=()):
        nonlocal last
        if last is not None:
            clock.sleep(max(0, last + PERIOD - clock.now()))
        started = clock.now()
        if last is not None and started - last > LIMITS.max_age_s:
            raise Stop("Sag check missed its deadline")
        last = started
        ticks, _ = follower.sample(1)
        read_s = clock.now() - started                   # only the encoder read must be fresh
        delta = errors(ticks, home)
        record = dict(state=phase, time_s=started, ticks=ticks, goal_ticks=goal.copy())
        try:
            for index, name in enumerate(ARM_JOINTS):
                gap = abs(ticks[name] - goal[name])
                if abs(delta[index]) > MAX_TRIM:
                    raise Stop(f"{name}: {delta[index]:+d} ticks from level (limit {MAX_TRIM})")
                if gap > MAX_GOAL_GAP:
                    raise Stop(f"{name}: {gap} ticks from motor target (limit {MAX_GOAL_GAP})")
                if history:
                    step = delta[index] - history[-1][index]
                    toward = name in moving and step * history[-1][index] <= 0
                    if abs(step) > (MAX_STEP if toward else MAX_SPREAD):
                        raise Stop(f"{name}: unexpected movement during sag check")
            if display:
                display(phase, ticks)
            if delayed:
                record["delayed_joint"] = delayed
            if feedback:
                joint = delayed or max(PITCH, key=lambda name: abs(ticks[name] - goal[name]))
                record["feedback_joint"] = joint
                record["feedback"] = feedback(joint)
        except Exception as error:
            record["reason"] = str(error)
            raise
        finally:
            log.write(json.dumps(record) + "\n")
        if read_s > PERIOD:
            raise Stop(f"Stale encoder reading during sag check ({1000 * read_s:.0f} ms)")
        history.append(delta)
        return ticks

    def stable(phase):
        for _ in range(SAMPLES):
            ticks = sample(phase)
        if np.any(np.ptp(history, axis=0) > MAX_SPREAD):
            raise Stop("Arm is still drifting; no further correction")
        return ticks

    def send(proposed, deadline):
        offsets = [evidence.signs[name] * (proposed[name] - home[name]) for name in ARM_JOINTS]
        checked = evidence.preview_ticks(offsets)
        for motor_id, name in enumerate(ARM_JOINTS, 1):
            if checked[name] != goal[name]:
                if clock.now() > deadline:
                    raise Stop("Sag command deadline exceeded")
                follower.write(motor_id, "goal_position", checked[name])
                if read(follower.bus, motor_id, "goal_position", retries=0) != checked[name]:
                    raise Stop(f"{name}: sag goal not acknowledged")
                goal[name] = checked[name]

    before = stable("Measuring sag")
    totals["sag_before_ticks"] = errors(before, home).tolist()
    offset = np.median(history, axis=0).astype(int)
    if not close_to_level(before, evidence):
        if abs(offset[0]) > MAX_SPREAD or abs(offset[4]) > MAX_SPREAD:
            raise Stop("Pan or roll shifted; check the support and mount")
        sag = {name: before[name] - home[name] for name in PITCH}
        active = tuple(name for name in PITCH if abs(sag[name]) > DONE_TICKS)
        previous = before
        held = 0
        for period in range(round(TRIM_S / PERIOD)):
            worst = max(active, key=lambda name: abs(previous[name] - home[name]))
            ticks = sample("Correcting sag", worst, moving=active)
            residual = {name: ticks[name] - home[name] for name in active}
            for name in active:
                side = (sag[name] > 0) - (sag[name] < 0)
                if residual[name] * side > abs(sag[name]) + MAX_SPREAD:
                    raise Stop(f"{name}: sag increased during correction")
                if residual[name] * side < -MAX_SPREAD:
                    raise Stop(f"{name}: overshot the sag correction")
            pitch = sum(evidence.signs[name] * residual[name] for name in active)
            still = all(abs(ticks[name] - previous[name]) <= 1 for name in active)
            settled = still and all(abs(value) <= OVERSHOOT_TICKS for value in residual.values()) and abs(pitch) <= 2
            tilt = (pitch > 0) - (pitch < 0) if abs(pitch) > 2 else 0
            held = held + 1 if settled else 0
            if held >= HELD:
                break
            proposed = goal.copy()
            for name in active:
                toward = residual[name] * ((sag[name] > 0) - (sag[name] < 0))
                tilting = tilt and abs(residual[name]) > DONE_TICKS and evidence.signs[name] * residual[name] * tilt > 0
                if -OVERSHOOT_TICKS <= toward <= DONE_TICKS and not tilting:
                    continue
                side = (residual[name] > 0) - (residual[name] < 0)
                if (previous[name] - ticks[name]) * side > 0:
                    continue                                   # still moving toward level: let it run
                nudged = goal[name] - side
                if abs(nudged - initial[name]) <= MAX_TRIM and abs(nudged - ticks[name]) <= MAX_GOAL_GAP:
                    proposed[name] = nudged
            if period % NUDGE_PERIODS:
                proposed = goal.copy()
            if proposed != goal:
                send(proposed, last + PERIOD)
                totals["trim_steps"] += 1
            else:
                totals["trim_wait_samples"] += 1
            previous = ticks
        else:
            name = max(active, key=lambda joint: abs(ticks[joint] - home[joint]))
            requested, moved = goal[name] - initial[name], ticks[name] - before[name]
            totals["trim_timeout"] = dict(joint=name, requested_ticks=requested, moved_ticks=moved)
            raise Stop(f"{name}: requested {requested:+d} ticks, moved {moved:+d} within {TRIM_S} s; "
                       "check load and clearance")
    after = stable("Checking level pose")
    totals["sag_after_ticks"] = errors(after, home).tolist()
    if not close_to_level(after, evidence) or np.any(np.abs(history) > MAX_SPREAD):
        raise Stop("Could not restore the measured level pose; check the load and mount")
    totals["corrected_goal_ticks"] = goal.copy()
    return goal
