"""Watch a controller balance in the MuJoCo viewer. On macOS run with mjpython, not python."""
import argparse
from queue import Empty, SimpleQueue
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

from hardware.wrist_session import CONTROLLERS
from sim.eval_wrist import controller_for
from sim.model import CONTROL_HZ, SIM, load_profile
from sim.visual import visual_tree
from sim.wrist_env import WristEnv


ENTER, SPACE = 257, 32
HELP = "ENTER  new run     SPACE  pause     N  push the ball     Q  quit"


def run(viewer, env, controller, keys, rng):
    def restart():
        sample, _ = env.reset(seed=int(rng.integers(1 << 31)))
        return sample, controller()

    sample, act = restart()
    paused, status = False, "balancing"
    deadline = time.monotonic()
    while viewer.is_running():
        try:
            key = keys.get_nowait()
        except Empty:
            key = None
        if key == ENTER:
            (sample, act), status, paused = restart(), "balancing", False
        elif key == SPACE:
            paused = not paused
        elif key == ord("N"):
            heading = rng.uniform(0, 2 * np.pi)
            env.pushes[env.steps] = 0.15 * np.array([np.cos(heading), np.sin(heading)])
        elif key == ord("Q"):
            return
        if status == "balancing" and not paused:
            sample, _, lost, done, _ = env.step(act(sample))
            status = "ball lost" if lost else "time limit" if done else status
        with viewer.lock():
            viewer.d.qpos[:] = env.data.qpos
            mujoco.mj_forward(viewer.m, viewer.d)
        label = f"{env.steps / CONTROL_HZ:5.1f} s   {'paused' if paused else status}"
        viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, ""),
                          (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, HELP, "")])
        viewer.sync()
        deadline = max(deadline + 1 / CONTROL_HZ, time.monotonic())
        time.sleep(max(0, deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=tuple(CONTROLLERS), default="rl-fast")
    parser.add_argument("--lean", type=float, help="paddle lean in degrees (default: 0-2)")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    env = WristEnv(load_profile(SIM), args.seconds, args.lean, fast=args.controller == "rl-fast")
    controller = controller_for(env, args.controller)
    model = mujoco.MjModel.from_xml_string(ET.tostring(visual_tree(env.profile).getroot(), encoding="unicode"))
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(model, mujoco.MjData(model), key_callback=keys.put, show_left_ui=False,
                                      show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.22, 0, 0.19]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.88, 115, -21
        run(viewer, env, controller, keys, np.random.default_rng(args.seed))


if __name__ == "__main__":
    main()
