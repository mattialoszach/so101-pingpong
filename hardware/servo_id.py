"""Small goal steps on one joint at a time, sampled as fast as the bus allows.

Runs inside a powered session after the sag check: support removed, ball off, the
arm holding its level goal. Each joint steps +A, 0, -A, 0 for every amplitude A
and holds each goal for HOLD_S. Every sample reads the five positions; the other
joints must stay put. The raw samples go to ticks.jsonl ("Step test") so the
simulation's servo model can be fitted to them. Not a stopping guarantee.
"""
import json

import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.check_arm import MIN_MARGIN, read
from hardware.control import LIMITS, TICK_RAD, Stop

AMPLITUDES = (8, 16)          # ticks; 16 ticks ~ 1.4 degrees
HOLD_S = 0.5
SAMPLE_S = 0.004              # pacing target; the bus sets the real rate
ORDER = ("wrist_roll", "wrist_flex", "shoulder_pan", "elbow_flex", "shoulder_lift")
MAX_GAP = 30                  # tested joint: ticks beyond its resting goal gap
MAX_DRIFT = 8                 # other joints: ticks from where they rested when the joint's test began


def positions(follower):
    return {joint: read(follower.bus, motor_id, "present_position", retries=0)
            for motor_id, joint in enumerate(ARM_JOINTS, 1)}


def metrics(times, values, previous_goal, target):
    """Response to one commanded change: delay, 10-90% rise, overshoot, final shortfall (s, ticks)."""
    step = target - previous_goal
    if not step:
        return None
    values = np.asarray(values, float)
    progress = (values - values[0]) / step              # fraction of the commanded change achieved
    times = np.asarray(times) - times[0]

    def first(level):
        hit = np.nonzero(progress >= level)[0]
        return float(times[hit[0]]) if hit.size else None

    t10, t90 = first(0.1), first(0.9)
    tail = progress[times >= times[-1] - 0.1]
    return dict(step_ticks=int(step), delay_s=first(min(1.0, 2 / abs(step))),
                rise_s=None if t10 is None or t90 is None else t90 - t10,
                peak_fraction=float(progress.max()), final_fraction=float(tail.mean()), samples=len(values))


def step_test(follower, goal, clock, log, display=None, joints=ORDER, amplitudes=AMPLITUDES, settings=None):
    """Without `settings`: the session's gains. With [(P, D), ...]: each setting in turn (one 16-tick
    step pair per joint), then the session P and the original D are put back while holding."""
    if not settings:
        return single_test(follower, goal, clock, log, display, joints, amplitudes, None)
    summary = {}
    start = positions(follower)
    base = {joint: start[joint] - goal[joint] for joint in ARM_JOINTS}     # resting offset at the session gain
    try:
        for p, d in settings:
            for joint in ARM_JOINTS:
                follower.set_pd(joint, p, d)
            settle_until = clock.now() + 0.5
            while clock.now() < settle_until:                # a softer gain sags a little more; bound it
                ticks = positions(follower)
                for joint in ARM_JOINTS:
                    shift = ticks[joint] - goal[joint] - base[joint]
                    if abs(shift) > MAX_GAP:
                        raise Stop(f"{joint}: {shift:+d} ticks after switching to P={p}, D={d}")
                clock.sleep(SAMPLE_S)
            goal, result = single_test(follower, goal, clock, log, display, joints, (16,), (p, d))
            summary[f"P{p}/D{d}"] = result
    finally:
        for joint in list(follower.damping):
            follower.set_pd(joint, follower.gain, follower.damping[joint])
    return goal, summary


def single_test(follower, goal, clock, log, display, joints, amplitudes, setting):
    evidence = follower.evidence
    goal = dict(goal)
    summary = {}
    for joint in joints:
        motor_id = ARM_JOINTS.index(joint) + 1
        base = goal[joint]
        calibration = evidence.arm[joint]
        sequence = [base + sign * amplitude for amplitude in amplitudes for sign in (1, 0, -1, 0)]
        if not all(calibration.range_min + MIN_MARGIN <= value <= calibration.range_max - MIN_MARGIN for value in sequence):
            raise Stop(f"{joint}: step test would leave the range margin")
        rest = positions(follower)                         # sag-corrected goals sit off the resting encoders
        offset = {other: rest[other] - goal[other] for other in ARM_JOINTS}
        results = []
        for target in sequence:
            previous = goal[joint]
            follower.write(motor_id, "goal_position", target, retries=1)
            if read(follower.bus, motor_id, "goal_position", retries=0) != target:
                raise Stop(f"{joint}: step goal not acknowledged")
            goal[joint] = target
            started = clock.now()
            times, values = [], []
            while clock.now() - started < HOLD_S:
                tick = clock.now()
                ticks = positions(follower)
                times.append(tick)
                values.append(ticks[joint])
                for other in ARM_JOINTS:
                    if other == joint:
                        gap = ticks[other] - goal[other] - offset[other]
                        if abs(gap) > MAX_GAP:
                            raise Stop(f"{joint}: {gap:+d} ticks from its step goal")
                    elif abs(ticks[other] - rest[other]) > MAX_DRIFT:
                        raise Stop(f"{other}: moved {ticks[other] - rest[other]:+d} ticks during the {joint} step test")
                    angle = evidence.signs[other] * (ticks[other] - evidence.home[other]) * TICK_RAD
                    if abs(angle) > LIMITS.offset_rad:
                        raise Stop(f"{other}: outside the joint envelope during the step test")
                log.write(json.dumps(dict(state="Step test", joint=joint, setting=setting, time_s=tick, ticks=ticks,
                                          goal_ticks=goal)) + "\n")
                clock.sleep(max(0.0, tick + SAMPLE_S - clock.now()))
            if display:
                display(f"Step test  {joint}", ticks)
            if read(follower.bus, motor_id, "torque_enable", retries=0) != 1:
                raise Stop(f"{joint}: torque changed during the step test")
            result = metrics(times, values, previous, target)
            if result:
                result["rate_hz"] = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                results.append(result)
        summary[joint] = results
    return goal, summary


def motion_test(follower, goal, clock, log, settings, substeps, amplitude=20, frequency=1.0, seconds=3.0):
    """One windowed sine per joint, with goals updated at 30 Hz as jumps and then split into substeps."""
    from hardware.deploy import glide

    goal, summary = dict(goal), {}
    try:
        for p, d in settings or [(follower.gain, None)]:
            if d is not None:
                for joint in ARM_JOINTS:
                    follower.set_pd(joint, p, d)
            clock.sleep(0.5)
            for joint in ORDER:
                for parts in (1, substeps):
                    result = sine(follower, goal, clock, log, joint, (p, d), parts, amplitude, frequency, seconds, glide)
                    summary.setdefault(f"P{p}/D{d}", {}).setdefault(joint, {})[f"{parts} per period"] = result
    finally:
        for joint in list(follower.damping):
            follower.set_pd(joint, follower.gain, follower.damping[joint])
    return goal, summary


def sine(follower, goal, clock, log, joint, setting, parts, amplitude, frequency, seconds, glide):
    evidence, motor_id = follower.evidence, ARM_JOINTS.index(joint) + 1
    base, calibration = goal[joint], evidence.arm[joint]
    if not calibration.range_min + MIN_MARGIN <= base - amplitude < base + amplitude <= calibration.range_max - MIN_MARGIN:
        raise Stop(f"{joint}: motion test would leave the range margin")
    rest = positions(follower)
    resting = rest[joint] - base
    started, times, values = clock.now(), [], []
    period = 1 / 30
    for tick in range(round((seconds + 0.3) / period)):
        t = min((tick + 1) * period, seconds)
        target = base + round(amplitude * np.sin(np.pi * t / seconds) ** 2 * np.sin(2 * np.pi * frequency * t))
        for index, part in enumerate(glide({joint: goal[joint]}, {joint: target}, parts)):
            due = started + (tick + index / parts) * period
            until = started + (tick + (index + 1) / parts) * period
            clock.sleep(max(0.0, due - clock.now()))
            if part[joint] != goal[joint]:
                follower.write(motor_id, "goal_position", part[joint])
                goal[joint] = part[joint]
            while clock.now() < until:
                now = clock.now()
                ticks = positions(follower)
                if abs(ticks[joint] - goal[joint] - resting) > MAX_GAP:
                    raise Stop(f"{joint}: not following the motion test")
                for other in ARM_JOINTS:
                    if other != joint and abs(ticks[other] - rest[other]) > MAX_DRIFT:
                        raise Stop(f"{other}: moved during the {joint} motion test")
                    if abs(ticks[other] - evidence.home[other]) * TICK_RAD > LIMITS.offset_rad:
                        raise Stop(f"{other}: outside the joint envelope during the motion test")
                times.append(now - started)
                values.append(ticks[joint])
                log.write(json.dumps(dict(state="Motion test", joint=joint, setting=setting, substeps=parts, time_s=now,
                                          ticks=ticks, goal_ticks=goal)) + "\n")
                clock.sleep(max(0.0, min(now + SAMPLE_S, until) - clock.now()))
    if read(follower.bus, motor_id, "torque_enable", retries=0) != 1:
        raise Stop(f"{joint}: torque changed during the motion test")
    return roughness(times, values)


def roughness(times, values):
    """Speed variation at the 30 Hz goal rate (27-33 Hz) relative to the slow motion (below 5 Hz)."""
    grid = np.arange(times[0], times[-1], 0.004)
    position = np.interp(grid, times, values)
    spectrum = np.fft.rfft((position - position.mean()) * np.hanning(len(grid)))
    frequency = np.fft.rfftfreq(len(grid), 0.004)
    speed = np.abs(spectrum * frequency) ** 2
    steps = speed[(frequency >= 27) & (frequency <= 33)].sum()
    slow = speed[frequency < 5].sum()
    return dict(ripple=float(np.sqrt(steps / max(slow, 1e-12))), samples=len(values))
