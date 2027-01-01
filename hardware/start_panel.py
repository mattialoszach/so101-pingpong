"""The operator's OpenCV panels and decisions during a powered session."""
import time

import cv2
import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.check_arm import MAX_SPREAD
from hardware.control import LIMITS, PERIOD, START_TICKS, Stop, errors, within
from hardware.sag import MAX_TRIM
from vision import theme


TITLE = "SO-101  |  POWERED  |  Torque on IDs 1-5"
STABLE_SAMPLES = 5
BUTTONS = {"start": (650, 302, 1032, 363), "stop": (650, 381, 1032, 435)}


class StartPanel:
    """Shows all joints against their target; the start button works once they have been still and close enough."""

    def __init__(self, *, tolerance, mode, note, start_label, footer="Torque on    /    Q or Esc to stop    /    "
                 "Not a physical E-stop"):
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

    def draw(self, values, target, status):
        delta = errors(values, target)
        canvas = np.full((540, 1080, 3), theme.BLACK, np.uint8)
        black, line, muted, white = map(theme.bgr, (theme.BLACK, theme.LINE, theme.MUTED, theme.WHITE))

        def text(left, top, label, color=white, size=0.59):
            cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

        text(40, 50, "SO-101   /   " + self.mode)
        text(40, 110, "Start pose", size=1.0)
        text(40, 147, "Recorded encoder positions in ticks", muted)
        for left, label in zip((40, 248, 373, 488), ("JOINT", "CURRENT", "START", "DELTA")):
            text(left, 202, label, muted, 0.48)
        for index, joint in enumerate(ARM_JOINTS):
            top = 244 + index * 46
            inside = abs(delta[index]) <= self.tolerance
            text(40, top, joint.replace("_", " ").title())
            text(248, top, str(values[joint]))
            text(373, top, str(target[joint]))
            text(488, top, f"{delta[index]:+d}" + ("" if inside else "  move"), muted if inside else white)
        text(650, 108, status, size=0.72)
        text(650, 149, f"All five joints must be within {self.tolerance} ticks.", muted, 0.52)
        text(650, 178, self.note, muted, 0.52)
        for name, (left, top, right, bottom) in BUTTONS.items():
            active = self.enabled == name
            cv2.rectangle(canvas, (left, top), (right, bottom), white if active else line, -1 if active else 1)
            text(left + 20, top + 37, self.start_label if name == "start" else "Exit",
                 black if active else white if name == "stop" else muted, 0.66)
        text(40, 502, self.footer, muted, 0.51)
        return canvas

    def show(self, canvas, delay=1):
        cv2.imshow(TITLE, canvas)
        key = cv2.waitKey(delay) & 255
        if (self.clicked == "stop" or key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1):
            raise Stop("Operator stop")

    def monitor(self, target):
        """Display only, while the arm corrects its sag."""
        cv2.setMouseCallback(TITLE, self.mouse)
        return lambda status, values: self.show(self.draw(values, target, status))

    def wait(self, target, read, timeout=None):
        deadline = time.monotonic() + timeout if timeout else None
        stable = 0
        previous = None
        self.enabled = self.clicked = None
        cv2.setMouseCallback(TITLE, self.mouse)
        try:
            while True:
                started = time.monotonic()
                if deadline is not None and started >= deadline:
                    raise Stop("Operator hold timed out")
                values = read()
                if time.monotonic() - started > LIMITS.max_age_s:
                    raise Stop("Stale start-pose readback")
                if previous is not None and started - previous > LIMITS.max_age_s:
                    stable = 0
                previous = started
                stable = stable + 1 if within(errors(values, target), self.tolerance) else 0
                self.enabled = "start" if stable >= STABLE_SAMPLES else None
                if self.clicked == "start" and self.enabled:
                    return
                if self.clicked == "start":
                    self.clicked = None
                status = "Ready to start" if self.enabled else "Checking pose" if stable else "Outside start pose"
                self.show(self.draw(values, target, status),
                          max(1, int(1000 * (PERIOD - (time.monotonic() - started)))))
        finally:
            self.enabled = None
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.setMouseCallback(TITLE, lambda *args: None)


class Operator:
    """Attended steps with explicit release via the guide or terminal fallback."""

    def __init__(self, window=None):
        self.window = window
        self.start_tolerance = START_TICKS if window is None else MAX_SPREAD     # the guide measured this very pose

    def at_start(self, read, start):
        StartPanel(tolerance=self.start_tolerance, mode="POWERED  /  TORQUE OFF",
                   note="Arm on its support, ball removed.", start_label="Enable torque",
                   footer="Hold current pose; movement possible    /    Q or Esc to exit    /    "
                   "Not a physical E-stop").wait(start, read)

    def prepare_trim(self, read, home):
        StartPanel(tolerance=MAX_TRIM, mode="POWERED  /  SUPPORT REMOVAL",
                   note="Support out. Ball off. Hands clear.", start_label="Check & correct sag",
                   footer="Clicking may move the arm up to 26 ticks per pitch joint.    /    Q or Esc to stop").wait(
                       home, read, timeout=30)

    def hold(self, read, home):
        StartPanel(tolerance=MAX_SPREAD, mode="POWERED  /  HOLDING", note="Check paddle is level. Hands clear.",
                   start_label="Open camera", footer="Torque on    /    Q or Esc: stop, then release    /    "
                   "Not a physical E-stop").wait(home, read, timeout=30)

    def after_run(self, reason, retry, problem):
        """'again' (torque stays on, arm returns to level) or 'release' (support already back in place)."""
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        if self.window is not None:
            try:
                return self.window.after_run(reason, retry, problem)
            except Exception as error:
                print(f"Guide window unavailable: {error}. Use the terminal.", flush=True)
        print(f"\nRun ended: {reason}. Servos hold their last goal with torque ON.", flush=True)
        while True:
            try:
                answer = input("Type AGAIN (ball off, hands clear) or RELEASE (support in place): " if retry
                               else "Fault: replace the support, then type RELEASE: ").strip().upper()
            except (KeyboardInterrupt, EOFError):
                raise Stop("Torque left ON: cut motor power before touching the arm") from None
            if answer == "RELEASE" or (retry and answer == "AGAIN"):
                return answer.lower()

    def again_after_release(self):
        if self.window is not None:
            try:
                return self.window.again_after_release()
            except Exception:
                pass
        try:
            return input("Torque off. Type AGAIN to enable torque again, Enter to exit: ").strip().upper() == "AGAIN"
        except (KeyboardInterrupt, EOFError):
            return False

    def release(self, follower, reason):
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("\nStopped. Servos hold their last goal with torque ON.", flush=True)
        print("Put the support back under the arm with hands clear of the joints, or cut motor power.")
        if self.window is not None:
            try:
                self.window.release(reason)
            except Exception as error:
                print(f"Release window unavailable: {error}. Use the terminal or cut motor power.", flush=True)
            else:
                follower.release()
                return
        while True:
            try:
                answer = input("Type RELEASE once the arm rests on its support: ")
            except (KeyboardInterrupt, EOFError):
                raise Stop("Torque left ON: cut motor power before touching the arm") from None
            if answer == "RELEASE":
                follower.release()
                return
