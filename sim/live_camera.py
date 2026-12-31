"""Interactive MuJoCo wrist-camera demo. On macOS run with mjpython, not python."""
import argparse
from queue import Empty, SimpleQueue
import time

import cv2
import glfw
import mujoco
import mujoco.viewer
import numpy as np
import torch

from sim.env import BalanceEnv, push_schedule
from sim.eval_camera import CameraPolicy
from sim.model import CONTROL_HZ, load_profile
from sim.snapshots import visual_model
from pathlib import Path

from sim.train_estimator import POLICY, frozen_actor
from sim.wrist import distortion_map, render, scene
from vision.estimator import load_estimator
from vision.tracking import PROFILE


def inset(viewer, image):
    viewport = viewer.viewport
    if viewport is None:
        return
    scale = min(32, viewport.width // 52, viewport.height // 32)
    if scale < 4:
        viewer.clear_images()
        return
    width, height = 16 * scale, 9 * scale
    preview = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.putText(preview, "WRIST  /  SIM", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.3, width / 850), (255, 255, 255), 1, cv2.LINE_AA)
    rect = mujoco.MjrRect(viewport.left + viewport.width - width - 12, viewport.bottom + 12, width, height)
    viewer.set_images((rect, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))


def run(viewer, env, capture, actor, estimator, keys, args):
    rng = np.random.default_rng(args.seed)
    with viewer.lock():
        viewer.cam.lookat[:] = [0.22, 0, 0.19]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.88, 115, -21
    completed = successes = number = 0
    running = paused = False
    status = "READY  |  Press Enter to start"
    state, _ = env.reset(seed=0)
    position, height, _ = env.ball_state()
    image = capture(position, height)
    measurement = f"Neural XY  /  filtered velocity  /  {args.policy.name}"
    push_count = 0
    flash_until = 0
    seed = None
    deadline = time.monotonic()
    while viewer.is_running():
        while True:
            try:
                key = keys.get_nowait()
            except Empty:
                break
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                seed = int(rng.integers(1 << 31))
                state, _ = env.reset(seed=seed)
                env.pushes = push_schedule(np.random.default_rng(seed + 777), args.nudges)
                policy = CameraPolicy(actor, estimator, env.radius, args.camera_delay)
                running, paused = True, False
                number += 1
                push_count = flash_until = 0
                deadline = time.monotonic()
                print(f"Episode {number}: seed {seed}, command delay {env.latency} ticks, "
                      f"camera delay {args.camera_delay} frames", flush=True)
            elif key == glfw.KEY_SPACE and running:
                paused = not paused
                deadline = time.monotonic()
            elif key == glfw.KEY_N and running:
                angle = rng.uniform(0, 2 * np.pi)
                env.pushes[env.steps] = 0.25 * np.array([np.cos(angle), np.sin(angle)])
            elif key == glfw.KEY_Q:
                return
        if running and not paused:
            position, height, _ = env.ball_state()
            image = capture(position, height)
            ball, row, action = policy.step(image, env.steps, state[4:])
            if ball is None:
                measurement = "No detection  |  zero target increment"
            else:
                speed = np.hypot(row['vx_m_s'], row['vy_m_s'])
                measurement = f"Neural XY  {row['x_mm']:+.1f}, {row['y_mm']:+.1f} mm  |  {speed:.3f} m/s"
            if env.steps in env.pushes:
                push_count += 1
                flash_until = env.steps + CONTROL_HZ // 2
            state, _, terminated, truncated, info = env.step(np.zeros(5) if action is None else action)
            status = "PUSH" if env.steps < flash_until else "BALANCING"
            if terminated or truncated:
                completed += 1
                successes += int(info['is_success'])
                running = False
                status = "BALANCED" if info['is_success'] else "FAILED"
                print(f"{status}: {env.steps / CONTROL_HZ:.2f} s, {successes}/{completed} completed runs balanced", flush=True)
        header = f"SO-101   /   {'PAUSED' if paused else status}"
        if seed is not None:
            header += (f"\nEpisode {number}   /   {env.steps / CONTROL_HZ:.2f} s   /   {env.latency} ticks delay"
                       f"\nSeed {seed}   /   {push_count} pushes   /   {successes} of {completed} balanced")
        with viewer.lock():
            viewer.d.qpos[:] = env.data.qpos
            viewer.d.qvel[:] = env.data.qvel
            viewer.d.time = env.data.time
            mujoco.mj_forward(viewer.m, viewer.d)
        viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           header + "\n" + measurement, ""),
                          (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                           "ENTER  New episode     SPACE  Pause\nN  Nudge ball                  Q  Quit", "")])
        inset(viewer, image)
        viewer.sync()
        deadline = max(deadline + 1 / CONTROL_HZ, time.monotonic())
        time.sleep(max(0, deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="repeatable sequence of randomized episodes")
    parser.add_argument("--nudges", type=int, choices=(0, 1, 2), default=2, help="scheduled pushes per episode")
    parser.add_argument("--policy", type=Path, default=POLICY, help="checksummed policy in weights/")
    parser.add_argument("--profile", type=Path, default=PROFILE,
                        help="physics profile, e.g. configs/real-20261231.json for the measured arm")
    parser.add_argument("--camera-delay", type=int, default=0, help="frames of camera age (3 = ~100 ms, as measured)")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    torch.set_num_threads(1)
    actor, estimator = frozen_actor(args.policy), load_estimator()
    profile = load_profile(args.profile)
    env = BalanceEnv(profile)
    visual = visual_model(profile)
    data = mujoco.MjData(visual)
    size = (3200, 1800)
    sensor, sensor_data = scene(profile, size)
    mapping = distortion_map(size)
    keys = SimpleQueue()
    try:
        with mujoco.Renderer(sensor, width=size[0], height=size[1]) as renderer:
            def capture(position, height):
                return render(renderer, sensor_data, mapping, position * 1000, height_m=height)

            with mujoco.viewer.launch_passive(visual, data, key_callback=keys.put,
                                              show_left_ui=False, show_right_ui=False) as viewer:
                print("Simulation only. Enter: new episode | Space: pause | N: nudge | Q: quit", flush=True)
                run(viewer, env, capture, actor, estimator, keys, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
