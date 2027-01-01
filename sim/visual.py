"""The same model with colours, printed parts, handle and tape for rendering. Adds no mass or contacts."""
import xml.etree.ElementTree as ET

from sim.model import ARM, model_tree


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
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4", numslices="96", numstacks="48")
    ET.SubElement(visual, "headlight", ambient="0.38 0.38 0.38", diffuse="0.42 0.42 0.42", specular="0.15 0.15 0.15")
    ET.SubElement(world, "light", pos="0.45 -0.35 1.3", dir="-0.24 0.35 -1", directional="true",
                  diffuse="0.60 0.58 0.55", specular="0.32 0.32 0.32")
    ET.SubElement(assets, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.66 0.66 0.65", rgb2="0.64 0.64 0.63", mark="edge", markrgb="0.58 0.58 0.57")
    ET.SubElement(assets, "material", name="table", texture="grid", texrepeat="5 5", texuniform="true", specular="0.08")
    world.find("geom[@name='floor']").set("material", "table")
    shell, motor, jaw = "0.40 0.53 0.41 1", "0.10 0.10 0.10 1", "0.90 0.90 0.89 1"      # as printed
    for geom in world.iter("geom"):
        geom.set("group", "0")
        if geom.get("mesh"):
            mesh = geom.get("mesh")
            geom.set("rgba", motor if mesh.startswith("sts3215") else jaw if "jaw" in mesh or "follower" in mesh else shell)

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
    blade = world.find(".//body[@name='paddle']")
    radius = profile["paddle"]["radius_m"]
    half = profile["paddle"]["thickness_m"] / 2
    blade.find("geom").set("rgba", "0 0 0 0")
    decorate(blade, "0.78 0.09 0.04 1", type="cylinder", size=f"{radius} {half - 0.00045}", pos="0 0 -0.00045")
    decorate(blade, "0.09 0.09 0.09 1", type="cylinder", size=f"{radius} 0.00045", pos=f"0 0 {half - 0.00045}")
    # Cut handle: outline read from the calibrated wrist photo, thickness and hidden part estimated.
    measured = profile["measurements"]
    width, thickness = measured["handle_width_mm"] / 2000, measured["handle_thickness_mm"] / 2000
    butt = measured["handle_length_mm"] / 1000 + measured["blade_length_mm"] / 2000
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
    decorate(blade, "0.06 0.06 0.06 1", type="mesh", mesh="jaw_tape")
    world.find(".//geom[@name='ball_geom']").set("rgba", "1 0.42 0.035 1")
    return tree
