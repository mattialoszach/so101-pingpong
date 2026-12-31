"""Replay a randomized balance episode and render selected poses in a visual-only scene."""
import io
import xml.etree.ElementTree as ET

import mujoco
import torch

from sim.env import BalanceEnv
from sim.model import ARM, CONTROL_HZ, model_tree
from sim.ppo import ActorCritic


def grip_mesh(assets, name, sections, bevel=1.0):
    """Join beveled cross sections from butt to blade, retaining the neck's concave outline."""
    vertices, faces = [], []
    for along, left, right, height in sections:
        inset = min(height * bevel, (right - left) / 4)
        ring = [(right, 0), (right - inset, height), (left + inset, height),
                (left, 0), (left + inset, -height), (right - inset, -height)]
        start = len(vertices)
        count = len(ring)
        vertices.extend((across, along, above) for across, above in ring)
        if start:
            for index in range(count):
                current = start + index
                following = start + (index + 1) % count
                faces.extend([(current - count, current, following), (current - count, following, following - count)])
    for index in range(1, count - 1):
        faces.extend([(0, index, index + 1), (start, start + index + 1, start + index)])
    ET.SubElement(assets, "mesh", name=name,
                  vertex=" ".join(str(value) for vertex in vertices for value in vertex),
                  face=" ".join(str(value) for face in faces for value in face))


def visual_tree(profile):
    tree = model_tree(profile)
    root = tree.getroot()
    world = tree.find("worldbody")
    assets = tree.find("asset")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1440", offheight="900", fovy="33")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.34 0.36 0.4", diffuse="0.42 0.42 0.42", specular="0.15 0.15 0.15")
    ET.SubElement(world, "light", pos="0.45 -0.35 1.3", dir="-0.24 0.35 -1", directional="true",
                  diffuse="0.60 0.58 0.55", specular="0.32 0.32 0.32")
    ET.SubElement(assets, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.21 0.28 0.35", rgb2="0.22 0.29 0.36", mark="edge", markrgb="0.26 0.34 0.41")
    ET.SubElement(assets, "material", name="table", texture="grid", texrepeat="5 5", texuniform="true", specular="0.08")
    world.find("geom[@name='floor']").set("material", "table")
    shell, motor = "0.86 0.88 0.89 1", "0.12 0.15 0.19 1"
    for geom in world.iter("geom"):
        geom.set("group", "0")
        if geom.get("mesh"):
            geom.set("rgba", motor if geom.get("mesh").startswith("sts3215") else shell)

    def decorate(parent, color, **attrs):
        ET.SubElement(parent, "geom", contype="0", conaffinity="0", mass="0", rgba=color, **attrs)

    def part(body, mesh, color, pos="0 0 0", quat="1 0 0 0", scale="1 1 1"):
        parent = world.find(f".//body[@name='{body}']")
        if parent is None:
            return
        if not mesh.startswith("sts3215"):
            path = ARM.parent / "visual" / f"{mesh}.stl"
            ET.SubElement(assets, "mesh", name=mesh, file=str(path), scale=scale)
        decorate(parent, color, type="mesh", mesh=mesh, pos=pos, quat=quat)

    part("base", "base_motor_holder_so101_v1", shell, "-0.00636471 -9.94414e-05 -0.0024", "0.5 0.5 0.5 0.5")
    part("base", "base_so101_v2", shell, "-0.00636471 -8.97657e-09 -0.0024", "0.5 0.5 0.5 0.5")
    part("base", "sts3215_03a_v1", motor, "0.0263353 0 0.0437")
    part("base", "waveshare_mounting_plate_so101_v2", shell, "-0.0309827 -0.000199441 0.0474", "0.5 0.5 0.5 0.5")
    if "wrist_camera" not in profile:
        part("wrist_camera_mount", "wrist_camera_mount_so101_v1", "0.26 0.43 0.34 1", scale="0.001 0.001 0.001")
        part("wrist_camera", "wrist_camera_so101_v1", motor)
    blade = world.find(".//body[@name='paddle']")
    blade.find("geom").set("rgba", "0.78 0.09 0.04 1")
    radius = profile["paddle"]["radius_m"]
    half = profile["paddle"]["thickness_m"] / 2
    if "wrist_camera" in profile:
        blade.find("geom").set("rgba", "0 0 0 0")
        decorate(blade, "0.78 0.09 0.04 1", type="cylinder", size=f"{radius} {half - 0.00045}", pos="0 0 -0.00045")
        decorate(blade, "0.085 0.085 0.095 1", type="cylinder", size=f"{radius} 0.00045", pos=f"0 0 {half - 0.00045}")
    else:
        decorate(blade, "0.085 0.085 0.095 1", type="cylinder", size=f"{radius} 0.00045", pos=f"0 0 {half - 0.0004}")
    if "measurements" in profile:
        measured = profile["measurements"]
        length = measured["handle_length_mm"] / 1000
        width = measured["handle_width_mm"] / 2000
        thickness = measured["handle_thickness_mm"] / 2000
        butt = length + measured["blade_length_mm"] / 2000
        wrap = measured["jaw_tip_from_butt_mm"] / 1000
        tape = "0.06 0.065 0.075 1"
        if "mount" in profile:
            # Cut handle: outline read from the calibrated wrist photo, thickness and hidden part estimated.
            core = half * 0.65
            grip_mesh(assets, "cut_handle", [(-butt, -width, width, thickness), (-0.120, -width, width, thickness),
                                             (-0.106, -width, width, core), (-0.0945, -width, width, core)])
            grip_mesh(assets, "blade_shoulders", [(-0.0945, -0.021, 0.021, core), (-0.086, -0.034, 0.034, core),
                                                  (-0.076, -0.045, 0.047, core), (-0.066, -0.045, 0.047, core)])
            for name in ("cut_handle", "blade_shoulders"):
                decorate(blade, "0.53 0.51 0.43 1", type="mesh", mesh=name)
            grip_mesh(assets, "jaw_tape", [(-butt, -0.040, 0.047, 0.022), (-0.146, -0.037, 0.045, 0.021),
                                           (-0.125, -0.034, 0.037, 0.017), (-0.110, -0.022, 0.022, 0.012),
                                           (-0.103, -0.012, 0.012, 0.007)], bevel=0.5)
            decorate(blade, tape, type="mesh", mesh="jaw_tape")
        elif profile["jaw_model"].get("park_open"):
            neck = length - butt
            core = half * 0.65
            grip_mesh(assets, "tapered_handle", [
                (-butt, -width, width, thickness),
                (wrap - butt, -width, width, thickness * 0.85),
                (neck - 0.017, -width, width, thickness * 0.7),
                (neck - 0.006, -0.023, 0.023, half),
                (neck, -0.031, 0.031, core),
                (neck + 0.009, -0.045, 0.045, core),
                (neck + 0.018, -0.045, 0.045, core),
            ])
            decorate(blade, "0.53 0.51 0.43 1", type="mesh", mesh="tapered_handle")
            right = profile["jaw_model"].get("fixed_side") == "right"
            sections = []
            for along, extra, height in [(-butt, 0.028, thickness + 0.003),
                                         (wrap - butt - 0.005, 0.009, thickness)]:
                narrow, wide = width + 0.001, width + extra
                sections.append((along, -narrow, wide, height) if right else (along, -wide, narrow, height))
            grip_mesh(assets, "fixed_jaw_tape", sections, bevel=0.15)
            decorate(blade, tape, type="mesh", mesh="fixed_jaw_tape")
        else:
            decorate(blade, "0.78 0.54 0.31 1", type="box", size=f"{width} {length/2} {thickness}",
                     pos=f"0 {length/2-butt} 0")
            decorate(blade, tape, type="box", size=f"{width+0.001} {wrap/2} {thickness+0.001}",
                     pos=f"0 {wrap/2-butt} 0")
    world.find(".//geom[@name='ball_geom']").set("rgba", "1 0.42 0.035 1")
    return tree


def visual_model(profile):
    return mujoco.MjModel.from_xml_string(ET.tostring(visual_tree(profile).getroot(), encoding="unicode"))


@torch.inference_mode()
def snapshots(checkpoint, seed):
    from PIL import Image

    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = ActorCritic()
    policy.load_state_dict(saved["model"])
    policy.eval()
    env = BalanceEnv(saved["profile"])
    observation, reset = env.reset(seed=seed)
    print(f"Update {saved['iter']}, seed {seed}, latency {reset['latency']}", flush=True)
    model = visual_model(saved["profile"])
    data = mujoco.MjData(model)
    views = {
        1: ("arm", [0.185, 0, 0.176], 0.835, 115, -18),
        5: ("paddle", [0.34, 0, 0.295], 0.41, 125, -34),
        10: ("overhead", [0.35, 0, 0.30], 0.37, 90, -89),
    }
    images = {}
    with mujoco.Renderer(model, height=900, width=1440) as renderer:
        for tick in range(1, env.max_steps + 1):
            action = policy.actor(torch.from_numpy(observation)).numpy()
            observation, _, terminated, truncated, info = env.step(action)
            if terminated:
                raise RuntimeError(f"Episode ended at tick {tick}; use another seed for a full replay")
            seconds = tick / CONTROL_HZ
            if seconds in views:
                label, focus, distance, azimuth, elevation = views[seconds]
                data.qpos[:] = env.data.qpos
                mujoco.mj_forward(model, data)
                camera = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(camera)
                camera.lookat[:] = focus
                camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
                renderer.update_scene(data, camera=camera)
                buffer = io.BytesIO()
                Image.fromarray(renderer.render()).save(buffer, format="PNG")
                images[f"{label}.png"] = buffer.getvalue()
                print(f"{label}: {seconds:g}s, ball {info['dist'] * 1000:.1f} mm from center", flush=True)
            if truncated:
                break
    return saved["iter"], images
