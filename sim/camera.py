"""Render what the wrist camera sees, including its lens distortion."""
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from sim.model import JOINTS, set_gripper_home
from sim.visual import visual_tree
from vision.extrinsics import DISTORTION, MATRIX, SIZE

RENDER_SIZE = (3200, 1800)      # wider than the sensor: the distortion pulls in pixels from outside


def distortion_map(render_size=RENDER_SIZE):
    """Map raw sensor pixels back into the overscanned pinhole image; mask non-invertible edges."""
    width, height = SIZE
    offset = (np.array(render_size) - SIZE) / 2
    mapping = np.empty((height, width, 2), np.float32)
    for start in range(0, height, 64):
        end = min(start + 64, height)
        pixels = np.mgrid[start:end, :width][::-1].reshape(2, -1).T.astype(np.float64, order="C")
        rays = cv2.undistortPoints(pixels, MATRIX, DISTORTION, criteria=(3, 40, 1e-5)).reshape(-1, 2)
        points = np.column_stack((rays, np.ones(len(rays))))
        projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, DISTORTION)
        error = np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)
        source = rays * MATRIX.diagonal()[:2] + MATRIX[:2, 2] + offset
        source[~(error < 0.05)] = -1
        mapping[start:end] = source.reshape(end - start, width, 2)
    return mapping


def scene(profile, render_size=RENDER_SIZE):
    tree = visual_tree(profile)
    settings = tree.find("visual/global")
    settings.set("offwidth", str(render_size[0]))
    settings.set("offheight", str(render_size[1]))
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    data = mujoco.MjData(model)
    for joint, angle in zip(JOINTS, profile["home_rad"]):
        data.joint(joint).qpos[0] = angle
    set_gripper_home(data, profile)
    mujoco.mj_forward(model, data)
    return model, data


def render(renderer, data, mapping, xy_mm=None, *, height_m=None):
    """The raw wrist image with the ball at `xy_mm` on the blade, or without a ball."""
    model = renderer.model
    blade = data.body("paddle")
    ball = data.joint("ball_joint").qpos[:3]
    if xy_mm is None:
        ball[:] = [0, 0, -1]
    else:
        if height_m is None:
            height_m = model.geom("paddle_blade").size[1] + model.geom("ball_geom").size[0]
        ball[:] = blade.xpos + blade.xmat.reshape(3, 3) @ np.r_[np.array(xy_mm) / 1000, height_m]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="wrist")
    for camera in renderer.scene.camera:
        extra = (camera.frustum_top - camera.frustum_bottom) * (renderer.height / SIZE[1] - 1) / 2
        camera.frustum_top += extra
        camera.frustum_bottom -= extra
        camera.frustum_width *= renderer.width / SIZE[0]
    raw = cv2.remap(renderer.render(), mapping, None, cv2.INTER_LINEAR)
    return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
