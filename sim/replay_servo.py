"""Replay the recorded wrist step tests in simulation and compare with the encoders.

Needs the local logs of December 24 (outputs/deploy, not in Git) and the mount of that day.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from hardware.calibration import ARM_JOINTS
from sim.env import TICK_RAD, BalanceEnv
from sim.model import PHYSICS_HZ, ROOT, load_profile
from sim.wrist_env import PROFILE

LOG = ROOT / "outputs/deploy/20261224-114548-071779-arm/ticks.jsonl"


def steps(path, joint, setting):
    """Consecutive held goals: [(goal, times, ticks), ...] in encoder ticks."""
    found = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("state") != "Step test" or row["joint"] != joint or row["setting"] != setting:
            continue
        goal = row["goal_ticks"][joint]
        if not found or found[-1][0] != goal:
            found.append((goal, [], []))
        found[-1][1].append(row["time_s"])
        found[-1][2].append(row["ticks"][joint])
    return [(goal, np.array(times) - times[0], np.array(ticks)) for goal, times, ticks in found]


def simulate(env, index, servo, recorded):
    model, data = env.model, env.data
    joint, actuator, dof = env.joints[index], env.actuators[index], env.dofs[index]
    wrist = index - 3
    model.actuator_gainprm[env.actuators, 0] = 0.5175 * 96
    model.actuator_biasprm[env.actuators, 1] = -0.5175 * 96
    model.actuator_gainprm[actuator, 0] = servo["kp"][wrist]
    model.actuator_biasprm[actuator, 1:3] = -servo["kp"][wrist], -servo["kv"][wrist]
    model.dof_frictionloss[dof], model.dof_armature[dof] = servo["friction_nm"][wrist], servo["armature"][wrist]
    model.dof_damping[dof] = 0
    model.dof_solref[dof, 0], model.dof_solimp[dof, :2] = 2 / PHYSICS_HZ, 0.999
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    data.qpos[env.joints] = data.ctrl[env.actuators] = env.home
    center = recorded[1][0]                                 # +A, 0, -A, 0
    data.qpos[joint] += (recorded[0][2][0] - center) * TICK_RAD
    ball, previous, errors = data.joint("ball_joint"), 0.0, []
    for goal, times, ticks in recorded:
        target = (goal - center) * TICK_RAD
        trace = []
        for substep in range(round(0.5 * PHYSICS_HZ)):
            data.ctrl[actuator] = env.home[index] + (target if substep / PHYSICS_HZ >= servo["dead_time_s"] else previous)
            ball.qpos[2], ball.qvel[:] = -5, 0
            mujoco.mj_step(model, data)
            trace.append((data.qpos[joint] - env.home[index]) / TICK_RAD)
        moment = (np.arange(len(trace)) + 1) / PHYSICS_HZ
        errors.append(np.interp(times, moment, trace) - (ticks - center))
        previous = target
    return np.concatenate(errors)


def main():
    servo = load_profile(PROFILE)["balance"]["wrist_servo"]
    env = BalanceEnv(load_profile(ROOT / "configs/real-retaped.json"), domain_rand=False)
    for index in (3, 4):
        error = simulate(env, index, servo, steps(LOG, ARM_JOINTS[index], [64, 32]))
        print(f"{ARM_JOINTS[index]:11} P=64 D=32: {np.sqrt(np.mean(error**2)):.2f} ticks RMS, "
              f"{np.abs(error).max():.1f} largest (1 tick = 0.09 deg)")


if __name__ == "__main__":
    main()
