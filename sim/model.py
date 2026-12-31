"""Build the headless SO-101 model from a measured profile or the reference proxy."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/reference.json"
TAPED = ROOT / "configs/taped.json"
WRIST = ROOT / "configs/mount-20261231.json"
ARM = ROOT / "assets/so101/arm.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PHYSICS_HZ = 480
CONTROL_HZ = 30


def load_profile(path=REFERENCE):
    profile = json.loads(Path(path).read_text())
    while str(profile.get("base", "")).endswith(".json"):   # another profile plus changed or added keys
        parent = json.loads((Path(path).parent / profile["base"]).read_text())
        profile = {**parent, **profile, "base": parent.get("base")}
    if profile.get("base") == "reference":
        profile = {**json.loads(REFERENCE.read_text()), **profile}
        measured = profile["measurements"]
        if not all(np.isfinite(value) and value > 0 for value in measured.values()):
            raise ValueError("measurements must be finite and positive")
        jaw = profile["jaw_model"]
        profile["paddle"].update(measured_paddle(measured, jaw))
        if "mount" in profile:                              # blade pose measured through the wrist camera
            profile["paddle"].update(profile["mount"]["paddle"])
        elif jaw.get("grip_axis") == "width":
            right = jaw.get("fixed_side", "left") == "right"
            profile["home_rad"][JOINTS.index("wrist_roll")] += np.pi / 2 if right else -np.pi / 2
            half = np.sqrt(0.5)
            profile["paddle"]["quat_in_gripper_wxyz"] = [0, 0, -half, half] if right else [half, -half, 0, 0]
        profile["ball"] = {"radius_m": measured["ball_diameter_mm"] / 2000,
                           "mass_kg": measured["ball_mass_g"] / 1000}
    if "wrist_camera" in profile:
        camera = profile["wrist_camera"]
        lens = json.loads((Path(path).parent / "vision" / camera["lens"]).read_text())
        camera.update({key: lens[key] for key in ("size", "matrix", "distortion")})
    validate(profile)
    return profile


def measured_paddle(measured, jaw):
    """Fit a uniform elliptical blade and oval handle to total mass and longitudinal COM."""
    width = measured["blade_width_mm"] / 1000
    length = measured["blade_length_mm"] / 1000
    thickness = measured["blade_thickness_mm"] / 1000
    handle = measured["handle_length_mm"] / 1000
    handle_width = measured["handle_width_mm"] / 1000
    handle_thickness = measured["handle_thickness_mm"] / 1000
    mass = measured["paddle_mass_g"] / 1000
    balance = measured["balance_from_butt_mm"] / 1000
    contact = measured["jaw_tip_from_butt_mm"] / 1000
    blade_center, handle_center = handle + length / 2, handle / 2
    if not handle_center < balance < blade_center or not 0 < contact <= handle:
        raise ValueError("check balance point and jaw tip distances from the handle butt")
    blade_mass = mass * (balance - handle_center) / (blade_center - handle_center)
    handle_mass = mass - blade_mass
    spread_x = blade_mass * width**2 / 16 + handle_mass * handle_width**2 / 16
    spread_y = (blade_mass * (length**2 / 16 + (blade_center - balance)**2)
                + handle_mass * (handle**2 / 12 + (handle_center - balance)**2))
    spread_z = blade_mass * thickness**2 / 12 + handle_mass * handle_thickness**2 / 16
    depth = jaw["tip_depth_mm"] / 1000 + blade_center - contact
    grip = jaw.get("grip_axis", "thickness")
    if grip not in ("width", "thickness"):
        raise ValueError("grip_axis must be width or thickness")
    span = handle_width if grip == "width" else handle_thickness
    midplane = jaw["fixed_inner_x_mm"] / 1000 + span / 2
    return {
        "radius_m": min(width, length) / 2,
        "thickness_m": thickness,
        "mass_kg": mass,
        "com_m": [0, balance - blade_center, 0],
        "inertia_kg_m2": [spread_y + spread_z, spread_x + spread_z, spread_x + spread_y, 0, 0, 0],
        "center_in_gripper_m": [midplane, 0, -depth],
    }


def validate(profile):
    def vector(values, size, name):
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"{name} must have {size} finite numbers")
        return array

    if not isinstance(profile["source"], str) or not profile["source"].strip():
        raise ValueError("describe the source of this profile")
    if not isinstance(profile.get("include_reference_wrist_payload", True), bool):
        raise ValueError("include_reference_wrist_payload must be a boolean")
    jaw = profile.get("jaw_model", {})
    if "fixed_side" in jaw and (jaw.get("grip_axis") != "width" or jaw["fixed_side"] not in ("left", "right")):
        raise ValueError("fixed_side must be left or right for a width grip")
    if not isinstance(jaw.get("park_open", False), bool):
        raise ValueError("park_open must be a boolean")
    if "wrist_camera" in profile:
        camera = profile["wrist_camera"]
        rotation = np.asarray(camera["R"], dtype=float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(rotation), 1)):
            raise ValueError("wrist_camera R must be a proper rotation")
        center = -rotation.T @ vector(camera["t_m"], 3, "camera translation")
        if center[1] >= 0 or center[2] <= 0:
            raise ValueError("expected a camera above the black face on the handle side")
        size = vector(camera["size"], 2, "camera resolution")
        matrix = np.asarray(camera["matrix"], dtype=float)
        if (min(size) <= 0 or not np.array_equal(size, size.astype(int)) or matrix.shape != (3, 3)
                or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0
                or not np.array_equal(matrix[2], [0, 0, 1]) or matrix[0, 1] or matrix[1, 0]):
            raise ValueError("invalid wrist camera intrinsics")
        vector(camera["distortion"], 5, "camera distortion")
    if "ball" in profile:
        for key in ("radius_m", "mass_kg"):
            if not np.isfinite(profile["ball"][key]) or profile["ball"][key] <= 0:
                raise ValueError(f"ball {key} must be positive")
    paddle = profile["paddle"]
    vector(profile["home_rad"], 5, "home_rad")
    for key in ("radius_m", "thickness_m", "mass_kg"):
        if not np.isfinite(paddle[key]) or paddle[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("com_m", "center_in_gripper_m"):
        vector(paddle[key], 3, key)
    if (vector(paddle["friction"], 3, "friction") < 0).any():
        raise ValueError("friction cannot be negative")
    quat = vector(paddle["quat_in_gripper_wxyz"], 4, "mount quaternion")
    if not np.isclose(np.linalg.norm(quat), 1):
        raise ValueError("mount quaternion must have unit norm")
    xx, yy, zz, xy, xz, yz = vector(paddle["inertia_kg_m2"], 6, "inertia_kg_m2")
    moments = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if moments[0] <= 0 or moments[2] > moments[0] + moments[1]:
        raise ValueError("invalid inertia about the paddle assembly COM")
    for key in ("kp", "kv", "torque_limit_nm"):
        if (vector(profile["servo"][key], 5, key) <= 0).any():
            raise ValueError(f"{key} must be positive")
    ranges = profile["randomization"]
    if not isinstance(ranges["max_latency"], int) or ranges["max_latency"] < 0:
        raise ValueError("max_latency must be a nonnegative integer")
    if not np.isfinite(ranges["ball_noise"]) or ranges["ball_noise"] < 0:
        raise ValueError("invalid ball_noise scale")
    for key in ("ball_mass_scale", "friction_scale", "kp_scale", "kv_scale", "torque_scale"):
        low, high = vector(ranges[key], 2, key)
        if not 0 < low <= high:
            raise ValueError(f"invalid {key} interval")


def model_tree(profile):
    validate(profile)
    tree = ET.parse(ARM)
    tree.find("compiler").set("meshdir", str(ARM.parent / "assets"))
    tree.find("option").set("timestep", str(1 / PHYSICS_HZ))
    if "ball" in profile:
        radius, mass = profile["ball"]["radius_m"], profile["ball"]["mass_kg"]
        ball = tree.find(".//body[@name='ball']")
        ball.find("geom").set("size", str(radius))
        ball.find("inertial").set("mass", str(mass))
        moment = 2 * mass * radius**2 / 3
        ball.find("inertial").set("diaginertia", f"{moment} {moment} {moment}")
    gripper = tree.find(".//body[@name='gripper']")
    if not profile.get("include_reference_wrist_payload", True):
        gripper.remove(gripper.find("body[@name='wrist_camera_mount']"))
    paddle = profile["paddle"]

    def fields(key):
        return " ".join(map(str, paddle[key]))

    blade = ET.SubElement(gripper, "body", name="paddle", pos=fields("center_in_gripper_m"),
                          quat=fields("quat_in_gripper_wxyz"))
    ET.SubElement(blade, "inertial", mass=str(paddle["mass_kg"]), pos=fields("com_m"),
                  fullinertia=fields("inertia_kg_m2"))
    ET.SubElement(blade, "geom", name="paddle_blade", type="cylinder", group="3",
                  size=f"{paddle['radius_m']} {paddle['thickness_m'] / 2}",
                  friction=fields("friction"), condim="4", solref="0.004 1")
    if "wrist_camera" in profile:
        camera = profile["wrist_camera"]
        rotation = np.array(camera["R"])
        center = -rotation.T @ camera["t_m"]
        matrix = np.array(camera["matrix"])
        size = np.array(camera["size"], dtype=int)
        principal = (size - 1) / 2 - matrix[:2, 2]
        ET.SubElement(blade, "camera", name="wrist", mode="fixed", ipd="0",
                      pos=" ".join(map(str, center)), xyaxes=" ".join(map(str, np.r_[rotation[0], -rotation[1]])),
                      resolution=" ".join(map(str, size)), sensorsize=" ".join(map(str, size / 1000)),
                      focalpixel=f"{matrix[0, 0]} {matrix[1, 1]}", principalpixel=f"{principal[0]} {principal[1]}")
    servo = profile["servo"]
    for index, joint in enumerate(JOINTS):
        actuator = tree.find(f"actuator/position[@name='{joint}']")
        limit = servo["torque_limit_nm"][index]
        actuator.set("forcerange", f"{-limit} {limit}")
        for gain in ("kp", "kv"):
            actuator.set(gain, str(servo[gain][index]))
    return tree


def set_gripper_home(model, data, profile):
    jaw = profile.get("jaw_model", {})
    if jaw.get("park_open", False) or "gripper_rad" in jaw:
        opening = jaw.get("gripper_rad", model.joint("gripper").range[1])
        data.joint("gripper").qpos[0] = opening
        data.actuator("gripper").ctrl[0] = opening


def build_model(profile):
    return mujoco.MjModel.from_xml_string(ET.tostring(model_tree(profile).getroot(), encoding="unicode"))
