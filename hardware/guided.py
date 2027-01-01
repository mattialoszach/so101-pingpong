"""Attended, read-only direction checks and a fresh level start for one run."""
from copy import deepcopy
import json
import math

from hardware.calibration import ARM_JOINTS, load_arm_calibration
from hardware.check_arm import MAX_TILT_DEG, MotorReadError, capture, checked_ticks
from hardware.reference import active_joint, save_json, save_progress, session_file, validate


MOTIONS = {
    "shoulder_pan": ("Turn the base, looking down from above.", "Clockwise", "Counterclockwise"),
    "shoulder_lift": ("Tilt the shoulder.", "Paddle tip drops", "Paddle tip rises"),
    "elbow_flex": ("Bend or extend the elbow.", "Paddle tip drops", "Paddle tip rises"),
    "wrist_flex": ("Tilt the wrist.", "Paddle tip drops", "Paddle tip rises"),
    "wrist_roll": ("Roll the wrist, looking from handle to tip.", "Right edge rises", "Right edge drops"),
}
RESTORE = "Support the arm and clear your hands. Switch motor power back on for the reading. USB alone is not enough."


def read_snapshot(window, arm, serial, calibration, tilt, folder):
    while True:
        try:
            return window.measure(capture, arm, serial, calibration, tilt, folder)
        except MotorReadError as error:
            choice, _ = window.ask("Motor communication failed", [
                str(error),
                "The USB adapter opened, but a motor did not respond. Your calibration and completed checks are unchanged.",
                RESTORE,
                "Retry only if the pose is unchanged. Otherwise go back. Disconnect power before checking the cable from the board to the base motor.",
            ], [("back", "Back to step"), ("retry", "Retry reading")], status="READ ONLY   /   CONNECTION ERROR", warning=True)
            if choice == "back":
                return None


def measure_joint(window, folder, manifest, arm, serial, calibration, joint):
    window.active = joint
    motion, positive, negative = MOTIONS[joint]
    stage = len(manifest["directions"].get(joint, {}).get("reports", []))
    status = f"READ ONLY   /   {joint.replace('_', ' ').upper()}   /   STEP {stage + 1} OF 3"
    if stage == 0:
        title = "Mark the starting position"
        steps = ["Disconnect motor power before touching the arm. Leave the ball off the paddle.",
                 "With the arm supported, mark both sides of this joint with two aligned pieces of tape.", RESTORE,
                 "Keep the joint still while the encoders record its starting position."]
        actions = [("before", "Record baseline")]
    elif stage == 1:
        title = "Which way did it move?"
        steps = ["Disconnect motor power. Move only the highlighted joint by about 3 to 5 degrees. Never force it.",
                 motion, RESTORE, "Choose the direction you saw. Your choice starts the reading."]
        actions = [("positive", positive), ("negative", negative)]
    else:
        title = "Return to the tape mark"
        steps = ["Disconnect motor power. Move only this joint back near its tape mark.",
                 "You do not need to recreate a saved arm pose.", RESTORE,
                 "If the reference mark moved, start a new baseline for this joint."]
        actions = [("returned", "Check return")]
    answer, _ = window.ask(title, steps, actions, status=status, restart=stage > 0)
    if answer == "restart":
        manifest["directions"].pop(joint)
        return
    snapshot = read_snapshot(window, arm, serial, calibration, None, folder)
    if snapshot is None:
        return
    report, data = snapshot
    candidate = deepcopy(manifest)
    updated = candidate["directions"].setdefault(joint, {"reports": []})
    if stage == 1:
        updated["direction"] = answer
    updated["reports"].append(report.name)
    try:
        checked_ticks(data, arm)
        save_progress(folder, candidate, arm, serial)
    except ValueError as error:
        window.error(f"Reading rejected: {error}.\n\nDo not keep turning the joint. Check the support before retrying.")
        return
    manifest.update(candidate)
    if stage == 2:
        window.completed.add(joint)


def guided_start(path, calibration, serial, window):
    folder = path.parent
    if path != session_file(folder):
        raise ValueError("Use the selected reference session for guided setup")
    arm = load_arm_calibration(calibration)
    manifest = json.loads(path.read_text())
    home, signs = validate(manifest, folder, arm, serial, partial=path.name == "reference.pending.json")
    if home is None:
        raise ValueError("Select a session with a measured level candidate first")
    window.completed = set(signs)
    steps = [
        "Secure the base and remove the ball. Close all other motor programs. Keep the camera and paddle mounts unchanged.",
        "Disconnect motor power before moving the arm. Support it mechanically, black face up. Do not hold it by hand.",
        "Keep the elbow bent and the paddle comfortably within reach of the base, not stretched out. Leave space for the paddle to tilt.",
        "Calibration and completed direction checks are saved. Measure level where the paddle rests, not at a saved pose.",
    ]
    window.ask("Prepare the arm", steps, [("start", "Continue setup")])
    while True:
        entries = manifest["directions"]
        joint = active_joint(entries) or next((name for name in ARM_JOINTS if name not in entries), None)
        if joint is None:
            break
        measure_joint(window, folder, manifest, arm, serial, calibration, joint)

    window.active = None
    while True:
        _, readings = window.ask("Measure the paddle", [
            "Disconnect motor power. Support the paddle level in a comfortable working position.",
            f"Measure across the black face and along the handle to the tip. Both readings must be within ±{MAX_TILT_DEG}°.",
            "Remove the level without shifting the arm. Restore power, keep hands clear and enter the measured angles.",
        ], [("measure", "Record level position")], fields=("Across (degrees)", "Along (degrees)"))
        try:
            tilt = [float(value.replace(",", ".")) for value in readings]
        except ValueError:
            window.error("Enter both measured angles as numbers in degrees.")
            continue
        if any(not math.isfinite(angle) or abs(angle) > MAX_TILT_DEG for angle in tilt):
            window.error(f"Both angles must be within ±{MAX_TILT_DEG}°. Disconnect power before adjusting.")
            continue
        snapshot = read_snapshot(window, arm, serial, calibration, tilt, folder)
        if snapshot is None:
            continue
        report, data = snapshot
        if not data["issues"]:
            break
        window.error("\n".join(data["issues"]) + "\nDisconnect power before adjusting, then measure again.")
    current = dict(manifest, home=report.name)
    validate(current, folder, arm, serial)
    selected = report.with_suffix(".reference.json")
    save_json(selected, current)
    return selected
