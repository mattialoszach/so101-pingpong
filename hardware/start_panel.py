"""Operator controls for simulated return and read-only start-pose verification."""
import time

import cv2
import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.control import LIMITS, PERIOD, Stop
from vision import theme


TOLERANCE = 2
STABLE_SAMPLES = 5
BUTTONS = {"return": (650, 224, 1032, 285), "start": (650, 302, 1032, 363), "stop": (650, 381, 1032, 435)}


def errors(ticks, target):
    return np.array([ticks[joint] - target[joint] for joint in ARM_JOINTS])


def at_start(delta, tolerance=TOLERANCE):
    return delta.shape == (len(ARM_JOINTS),) and np.all(np.abs(delta) <= tolerance)


class StartPanel:
    def __init__(self, title, *, tolerance=TOLERANCE, mode=None, note=None, footer=None, start_label="Start"):
        self.title = title
        self.tolerance = tolerance
        self.mode, self.note, self.footer, self.start_label = mode, note, footer, start_label
        self.enabled = None
        self.clicked = None

    def mouse(self, event, left, top, flags, userdata):
        if event != cv2.EVENT_LBUTTONUP:
            return
        for name, (xmin, ymin, xmax, ymax) in BUTTONS.items():
            if xmin <= left < xmax and ymin <= top < ymax and name in (self.enabled, "stop"):
                self.clicked = name

    def draw(self, values, target, delta, status, simulated, *, snapshot=False, issues=(), offline=False):
        canvas = np.full((540, 1080, 3), theme.BLACK, np.uint8)
        black, line, muted, white = map(theme.bgr, (theme.BLACK, theme.LINE, theme.MUTED, theme.WHITE))

        def text(left, top, label, color=white, size=0.59):
            cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

        mode = self.mode or ("ARM SNAPSHOT" if snapshot else "SIMULATION" if simulated else "READ-ONLY SHADOW")
        if offline:
            mode = "SAVED SNAPSHOT   /   OFFLINE"
        text(40, 50, "SO-101   /   " + mode)
        text(40, 110, "Start pose", size=1.0)
        text(40, 147, "Model offsets in ticks" if simulated else "Recorded encoder positions in ticks", muted)
        for left, label in zip((40, 248, 373, 488), ("JOINT", "SAMPLE" if snapshot else "CURRENT", "START", "DELTA")):
            text(left, 202, label, muted, 0.48)
        for index, joint in enumerate(ARM_JOINTS):
            top = 244 + index * 46
            text(40, top, joint.replace("_", " ").title())
            text(248, top, str(values[joint]))
            text(373, top, str(target[joint]))
            text(488, top, f"{delta[index]:+d}" + ("" if abs(delta[index]) <= self.tolerance else "  move"),
                 muted if abs(delta[index]) <= self.tolerance else white)
        text(650, 108, status, size=0.72)
        if issues:
            for index, issue in enumerate(issues[:2]):
                text(650, 149 + 29 * index, issue, size=0.46)
        else:
            text(650, 149, f"All five joints must be within {self.tolerance} ticks.", muted, 0.52)
            note = self.note or ("Virtual ball placed on Start." if simulated else "Motor output disabled. No auto-return.")
            text(650, 178, note, muted, 0.52)
        for name, (left, top, right, bottom) in BUTTONS.items():
            if name == "return" and not simulated and not snapshot:
                continue
            active = self.enabled == name
            cv2.rectangle(canvas, (left, top), (right, bottom), white if active else line, -1 if active else 1)
            label = {"return": "Read arm again" if snapshot and not offline else "Return to start",
                     "start": self.start_label, "stop": "Exit"}[name]
            text(left + 20, top + 37, label, black if active else white if name == "stop" else muted, 0.66)
        text(40, 502, self.footer or "No motor output    /    Q or Esc to exit    /    Not a physical E-stop", muted, 0.51)
        return canvas

    def show_snapshot(self, values, target, issues=(), *, screen, offline):
        delta = errors(values, target)
        contacts, outside = screen["modeled_contacts"], screen["outside_model_range"]
        blocked = issues or contacts or outside
        status = "Return blocked" if blocked else "At start pose" if at_start(delta) else "Outside start pose"
        self.enabled, self.clicked = None if offline else "return", None
        cv2.setMouseCallback(self.title, self.mouse)
        canvas = self.draw(values, target, delta, status, False, snapshot=True, issues=issues, offline=offline)
        detail = "No sampled contact; physical clearance unverified"
        if contacts:
            detail = "Possible contact: " + contacts[0].replace("_", " ")
        elif outside:
            detail = "Outside model range: " + outside[0].replace("_", " ")
        cv2.putText(canvas, "Return path (model only)    /    " + detail, (40, 465), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, theme.bgr(theme.WHITE if blocked else theme.MUTED), 1, cv2.LINE_AA)
        cv2.imshow(self.title, canvas)
        while not self.clicked:
            key = cv2.waitKey(30) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                return False
        self.enabled = None
        return self.clicked == "return"

    def monitor(self, target):
        def update(status, values):
            cv2.imshow(self.title, self.draw(values, target, errors(values, target), status, False))
            key = cv2.waitKey(1) & 255
            if (self.clicked == "stop" or key in (27, ord("q"), ord("Q"))
                    or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1):
                raise Stop("Operator stop")
        return update

    def wait(self, target, *, read=None, offsets=None, returned=False, timeout=None):
        simulated = read is None
        deadline = time.monotonic() + timeout if timeout else None
        stable = 0
        previous = None
        self.enabled = self.clicked = None
        cv2.setMouseCallback(self.title, self.mouse)
        try:
            while True:
                started = time.monotonic()
                if deadline is not None and started >= deadline:
                    raise Stop("Operator hold timed out")
                values = dict(zip(ARM_JOINTS, offsets, strict=True)) if simulated else read()
                delta = errors(values, target)
                if not simulated and time.monotonic() - started > LIMITS.max_age_s:
                    raise Stop("Stale start-pose readback")
                if previous is not None and started - previous > LIMITS.max_age_s:
                    stable = 0
                previous = started
                stable = stable + 1 if at_start(delta, self.tolerance) else 0
                if simulated and not returned:
                    self.enabled, status = "return", "Return required"
                elif simulated and not stable:
                    raise Stop("Simulated arm no longer at start")
                elif simulated or stable >= STABLE_SAMPLES:
                    self.enabled, status = "start", "Ready to start"
                else:
                    self.enabled = None
                    status = "Checking pose" if stable else "Outside start pose"
                if self.clicked == "stop":
                    raise Stop("Operator stop")
                if self.clicked and self.clicked == self.enabled:
                    return
                self.clicked = None
                cv2.imshow(self.title, self.draw(values, target, delta, status, simulated))
                delay = max(1, int(1000 * (PERIOD - (time.monotonic() - started))))
                key = cv2.waitKey(delay) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    raise Stop("Operator stop")
        finally:
            self.enabled = None
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.setMouseCallback(self.title, lambda *args: None)
