"""Build the SO-101 model with paddle, ball and wrist camera from a profile in configs/."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOUNT = ROOT / "configs/mount.json"
SIM = ROOT / "configs/sim.json"
GAINS = ROOT / "configs/wrist-gains.json"
ARM = ROOT / "assets/so101/arm.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PHYSICS_HZ = 480
CONTROL_HZ = 30


def load_profile(path=MOUNT):
    """`base` names another profile; the keys given here replace its keys."""
    profile = json.loads(Path(path).read_text())
    if "base" in profile:
        profile = {**json.loads((Path(path).parent / profile.pop("base")).read_text()), **profile}
    measured = profile["measurements"]
    if not all(np.isfinite(value) and value > 0 for value in measured.values()):
        raise ValueError("measurements must be finite and positive")
    profile["paddle"] = {**measured_paddle(measured), **profile["paddle"]}
    profile["ball"] = {"radius_m": measured["ball_diameter_mm"] / 2000, "mass_kg": measured["ball_mass_g"] / 1000}
    camera = profile["wrist_camera"]
    lens = json.loads((ROOT / "configs/vision" / camera["lens"]).read_text())
    profile["wrist_camera"] = {**camera, **{key: lens[key] for key in ("size", "matrix", "distortion")}}
    return profile


def measured_paddle(measured):
    """Fit a uniform elliptical blade and oval handle to total mass and longitudinal COM."""
    width = measured["blade_width_mm"] / 1000
    length = measured["blade_length_mm"] / 1000
    thickness = measured["blade_thickness_mm"] / 1000
    handle = measured["handle_length_mm"] / 1000
    handle_width = measured["handle_width_mm"] / 1000
    handle_thickness = measured["handle_thickness_mm"] / 1000
    mass = measured["paddle_mass_g"] / 1000
    balance = measured["balance_from_butt_mm"] / 1000
    blade_center, handle_center = handle + length / 2, handle / 2
    if not handle_center < balance < blade_center:
        raise ValueError("check the balance point distance from the handle butt")
    blade_mass = mass * (balance - handle_center) / (blade_center - handle_center)
    handle_mass = mass - blade_mass
    spread_x = blade_mass * width**2 / 16 + handle_mass * handle_width**2 / 16
    spread_y = (blade_mass * (length**2 / 16 + (blade_center - balance)**2)
                + handle_mass * (handle**2 / 12 + (handle_center - balance)**2))
    spread_z = blade_mass * thickness**2 / 12 + handle_mass * handle_thickness**2 / 16
    return {
        "radius_m": min(width, length) / 2,
        "thickness_m": thickness,
        "mass_kg": mass,
        "com_m": [0, balance - blade_center, 0],
        "inertia_kg_m2": [spread_y + spread_z, spread_x + spread_z, spread_x + spread_y, 0, 0, 0],
    }


def validate(profile):
    def vector(values, size, name):
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"{name} must have {size} finite numbers")
        return array

    camera = profile["wrist_camera"]
    rotation = np.asarray(camera["R"], dtype=float)
    if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1)):
        raise ValueError("wrist_camera R must be a proper rotation")
    center = -rotation.T @ vector(camera["t_m"], 3, "camera translation")
    if center[1] >= 0 or center[2] <= 0:
        raise ValueError("expected a camera above the black face on the handle side")
    paddle = profile["paddle"]
    vector(profile["home_rad"], 5, "home_rad")
    for key in ("com_m", "center_in_gripper_m", "friction"):
        vector(paddle[key], 3, key)
    if not np.isclose(np.linalg.norm(vector(paddle["quat_in_gripper_wxyz"], 4, "mount quaternion")), 1):
        raise ValueError("mount quaternion must have unit norm")
    for key in ("kp", "kv", "torque_limit_nm"):
        if (vector(profile["servo"][key], 5, key) <= 0).any():
            raise ValueError(f"{key} must be positive")


def model_tree(profile):
    validate(profile)
    tree = ET.parse(ARM)
    tree.find("compiler").set("meshdir", str(ARM.parent / "assets"))
    tree.find("option").set("timestep", str(1 / PHYSICS_HZ))
    radius, mass = profile["ball"]["radius_m"], profile["ball"]["mass_kg"]
    ball = tree.find(".//body[@name='ball']")
    ball.find("geom").set("size", str(radius))
    ball.find("inertial").set("mass", str(mass))
    moment = 2 * mass * radius**2 / 3                       # thin shell
    ball.find("inertial").set("diaginertia", f"{moment} {moment} {moment}")
    gripper = tree.find(".//body[@name='gripper']")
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


def set_gripper_home(data, profile):
    data.joint("gripper").qpos[0] = data.actuator("gripper").ctrl[0] = profile["gripper_rad"]


def build_model(profile):
    return mujoco.MjModel.from_xml_string(ET.tostring(model_tree(profile).getroot(), encoding="unicode"))
