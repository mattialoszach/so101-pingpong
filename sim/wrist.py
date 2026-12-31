"""Render a wrist camera profile and compare raw PADDLE-1 or ball frames offline."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from sim.model import JOINTS, WRIST, load_profile, set_gripper_home
from sim.snapshots import visual_tree
from vision.calibration import save_json
from vision.extrinsics import DISTORTION, MATRIX, SIZE, Pose, detect_ball, detect_target
from vision.paddle_target import CENTERS_MM, DICTIONARY, NECK_MM, RADIUS_MM, SIDE_MM, corners_mm


def add_target(tree, height):
    blade = tree.find(".//body[@name='paddle']")
    angle = np.arcsin(NECK_MM / RADIUS_MM)
    angles = np.linspace(-angle, np.pi + angle, 96)
    vertices = [[RADIUS_MM * np.cos(theta) / 1000, RADIUS_MM * np.sin(theta) / 1000, level]
                for level in (-0.00006, -0.000015) for theta in angles]
    ET.SubElement(tree.find("asset"), "mesh", name="paper", vertex=" ".join(map(str, np.ravel(vertices))))
    visual = dict(contype="0", conaffinity="0", mass="0", group="2")
    ET.SubElement(blade, "geom", type="mesh", mesh="paper", pos=f"0 0 {height}", rgba="0.95 0.95 0.95 1", **visual)
    pitch = SIDE_MM / 6000
    for marker in CENTERS_MM:
        left, top = corners_mm(marker)[0] / 1000
        cells = cv2.aruco.generateImageMarker(DICTIONARY, marker, 6)
        for row, column in np.argwhere(cells == 0):
            across, along = left + (column + 0.5) * pitch, top - (row + 0.5) * pitch
            ET.SubElement(blade, "geom", type="box", size=f"{pitch / 2} {pitch / 2} 0.000005",
                          pos=f"{across} {along} {height - 0.000005}", rgba="0.025 0.025 0.025 1", **visual)


def camera_pose(data):
    """Recover blade-to-OpenCV coordinates from the actual moving MuJoCo frames."""
    camera, blade = data.camera("wrist"), data.body("paddle")
    world_to_cv = np.diag([1., -1., -1.]) @ camera.xmat.reshape(3, 3).T
    return Pose(world_to_cv @ blade.xmat.reshape(3, 3), world_to_cv @ (blade.xpos - camera.xpos), 0, 0)


def distortion_map(render_size):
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


def scene(profile, render_size):
    tree = visual_tree(profile)
    height = profile["paddle"]["thickness_m"] / 2 + profile["wrist_camera"]["thickness_mm"] / 1000
    add_target(tree, height)
    settings = tree.find("visual/global")
    settings.set("offwidth", str(render_size[0]))
    settings.set("offheight", str(render_size[1]))
    tree.find("visual/quality").set("numslices", "96")
    tree.find("visual/quality").set("numstacks", "48")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    data = mujoco.MjData(model)
    for joint, angle in zip(JOINTS, profile["home_rad"]):
        data.joint(joint).qpos[0] = angle
    set_gripper_home(model, data, profile)
    mujoco.mj_forward(model, data)
    return model, data


def render(renderer, data, mapping, xy_mm=None, *, height_m=None, show_target=True):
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
    options = mujoco.MjvOption()
    options.geomgroup[2] = int(xy_mm is None and show_target)
    renderer.update_scene(data, camera="wrist", scene_option=options)
    for camera in renderer.scene.camera:
        extra = (camera.frustum_top - camera.frustum_bottom) * (renderer.height / SIZE[1] - 1) / 2
        camera.frustum_top += extra
        camera.frustum_bottom -= extra
        camera.frustum_width *= renderer.width / SIZE[0]
    raw = cv2.remap(renderer.render(), mapping, None, cv2.INTER_LINEAR)
    return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)


def marker_errors(observation, pose, rendered=None):
    if rendered is None:
        ids = observation.ids
        delta = pose.project(observation.points) - observation.pixels
    else:
        ids, first, second = np.intersect1d(rendered.ids, observation.ids, return_indices=True)
        if not len(ids):
            raise ValueError("No common marker IDs")
        ids = ids.tolist()
        delta = (rendered.pixels.reshape(-1, 4, 2)[first] - observation.pixels.reshape(-1, 4, 2)[second]).reshape(-1, 2)
    errors = np.linalg.norm(delta, axis=1)
    rows = np.repeat([CENTERS_MM[marker][1] for marker in ids], 4)
    result = dict(ids=ids, rms_px=float(np.sqrt(np.mean(errors**2))), max_px=float(errors.max()))
    for name, group in [("handle", rows < 0), ("middle", rows == 0), ("tip", rows > 0)]:
        if group.any():
            result[name] = dict(rms_px=float(np.sqrt(np.mean(errors[group]**2))),
                                predicted_minus_observed_px=delta[group].mean(axis=0).tolist())
    return result


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def comparison(real, simulated, label, camera):
    panels = []
    title_sim = f"MUJOCO  /  {camera['status']} wrist  /  {camera['session']}"
    for image, title in [(real, "REAL  /  " + label), (simulated, title_sim)]:
        panel = cv2.resize(image, (800, 450), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(panel, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(36, 28, 21))
        cv2.putText(panel, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (182, 228, 87), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def run(output: Path, targets, balls, xy_mm, profile_path=WRIST):
    profile = load_profile(profile_path)
    if "wrist_camera" not in profile:
        raise ValueError("Select a profile with a wrist_camera")
    camera = profile["wrist_camera"]
    if (tuple(camera["size"]) != SIZE or not np.array_equal(camera["matrix"], MATRIX)
            or not np.array_equal(camera["distortion"], DISTORTION)):
        raise ValueError("Wrist profile and detector must use the same lens")
    output.mkdir(parents=True, exist_ok=True)
    render_size = (3200, 1800)
    model, data = scene(profile, render_size)
    pose = camera_pose(data)
    if not (np.allclose(pose.rotation, camera["R"], atol=1e-8) and np.allclose(pose.translation, camera["t_m"], atol=1e-8)):
        raise ValueError("MuJoCo and OpenCV camera frames do not match")
    mapping = distortion_map(render_size)
    report = dict(profile=profile_path.name, status=camera["status"], session=camera["session"],
                  camera_center_blade_m=pose.center.tolist(), real_targets=[], balls=[])
    with mujoco.Renderer(model, width=render_size[0], height=render_size[1]) as renderer:
        target = render(renderer, data, mapping)
        write_image(output / "target.png", target)
        synthetic = detect_target(target, camera["thickness_mm"])
        if synthetic is None:
            raise ValueError("No markers detected on the rendered target")
        report["rendered_target"] = marker_errors(synthetic, pose)
        if report["rendered_target"]["rms_px"] > 1 or len(synthetic.ids) != len(CENTERS_MM):
            raise ValueError("Rendered target does not match the calibrated projection; inspect target.png")
        for index, path in enumerate(targets, 1):
            image = read_frame(path)
            seat = detect_target(image, camera["thickness_mm"])
            if seat is None:
                raise ValueError(f"No target in {path}")
            stats = marker_errors(seat, pose, synthetic)
            report["real_targets"].append(dict(frame=path.name, rendered_vs_real=stats,
                                               projection_vs_real=marker_errors(seat, pose)))
            label = f"{path.name}    {stats['rms_px']:.2f} px RMS"
            write_image(output / f"target-pair-{index:02d}.jpg", comparison(image, target, label, camera))
        simulated = render(renderer, data, mapping, xy_mm)
        write_image(output / "ball.png", simulated)
        estimate = detect_ball(simulated, pose)
        report["rendered_ball"] = dict(requested_mm=xy_mm, detected_mm=estimate.xy_mm.tolist() if estimate else None,
                                       diameter_px=float(np.mean(cv2.fitEllipse(estimate.contour)[1])) if estimate else None)
        for index, path in enumerate(balls, 1):
            image = read_frame(path)
            try:
                ball = detect_ball(image, pose)
            except ValueError as error:
                report["balls"].append(dict(frame=path.name, detected=False, issue=str(error)))
                continue
            if ball is None:
                report["balls"].append(dict(frame=path.name, detected=False))
                continue
            simulated = render(renderer, data, mapping, ball.xy_mm)
            observed_px = float(np.mean(cv2.fitEllipse(ball.contour)[1]))
            entry = dict(frame=path.name, detected=True, estimated_mm=ball.xy_mm.tolist(),
                         inferred_diameter_mm=ball.inferred_diameter_mm, observed_px=observed_px)
            report["balls"].append(entry)
            try:
                predicted = detect_ball(simulated, pose)
            except ValueError as error:
                predicted = None
                entry["issue"] = str(error)
            entry["rendered_detected"] = predicted is not None
            if predicted is None:
                label = f"{path.name}    no simulated match"
            else:
                simulated_px = float(np.mean(cv2.fitEllipse(predicted.contour)[1]))
                entry.update(rendered_px=simulated_px, diameter_difference_pct=100 * (simulated_px / observed_px - 1))
                label = f"{path.name}    {observed_px:.1f} vs {simulated_px:.1f} px diameter"
            write_image(output / f"ball-pair-{index:02d}.jpg", comparison(image, simulated, label, camera))
    save_json(output / "comparison.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


def read_frame(path):
    image = cv2.imread(str(path))
    if image is None or image.shape[1::-1] != SIZE:
        raise ValueError(f"Expected an original {SIZE[0]} x {SIZE[1]} frame: {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=WRIST, help="wrist profile (default: pre-retape provisional)")
    parser.add_argument("--targets", type=Path, nargs="+", default=[], help="raw PADDLE-1 PNGs")
    parser.add_argument("--balls", type=Path, nargs="+", default=[], help="raw resting ball PNGs from the same mount")
    parser.add_argument("--xy-mm", type=float, nargs=2, default=[0., 0.], help="render a ball at blade X Y in mm")
    parser.add_argument("--output", type=Path, default=Path("outputs/wrist"))
    args = parser.parse_args()
    if not np.isfinite(args.xy_mm).all() or np.linalg.norm(args.xy_mm) > 73:
        parser.error("use a point on the 73 mm blade disk")
    try:
        run(args.output, args.targets, args.balls, args.xy_mm, args.profile)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Wrist comparison: {error}\n")


if __name__ == "__main__":
    main()
