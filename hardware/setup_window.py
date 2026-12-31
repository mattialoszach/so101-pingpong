"""English desktop panels for the attended SO-101 setup and shutdown."""
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import messagebox

from hardware.calibration import ARM_JOINTS
from vision import theme


BLACK, PANEL, LINE, MUTED, WHITE = map(theme.web, (theme.BLACK, theme.PANEL, theme.LINE, theme.MUTED, theme.WHITE))
FONT = "Helvetica Neue"


def make_button(canvas, left, top, width, label, action, primary=False):
    """Primary: white with black text. Others: black with a grey outline."""
    fill, ink, edge, hover = (WHITE, BLACK, WHITE, MUTED) if primary else (BLACK, WHITE, LINE, WHITE)
    button = tk.Label(canvas, text=label, bg=fill, fg=ink, font=(FONT, -15, "bold"), cursor="hand2", takefocus=True,
                      highlightthickness=2, highlightbackground=edge, highlightcolor=MUTED)
    button.place(x=left, y=top, width=width, height=46)
    button.bind("<Button-1>", lambda event: action())
    button.bind("<Return>", lambda event: action())
    button.bind("<Enter>", lambda event: button.configure(highlightbackground=hover))
    button.bind("<Leave>", lambda event: button.configure(highlightbackground=edge))
    return button


def draw_status(canvas, status, warning):
    """A warning (torque on, power to cut) is a white block; anything else is plain text."""
    item = canvas.create_text(320 if warning else 308, 35, text=status, anchor="nw", fill=BLACK if warning else WHITE,
                              font=(FONT, -13, "bold"))
    if warning:
        left, top, right, bottom = canvas.bbox(item)
        canvas.tag_lower(canvas.create_rectangle(308, top - 6, right + 12, bottom + 6, fill=WHITE, outline=""), item)


class SetupWindow:
    def __init__(self, serial, camera, seconds, controller="policy"):
        self.root = tk.Tk()
        self.root.title("SO-101  /  Paddle balance")
        self.root.resizable(False, False)
        self.root.configure(bg=BLACK)
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)
        self.root.bind("<Escape>", self.cancel)
        self.result = tk.StringVar(self.root)
        self.device = f"{serial}  /  Camera {camera}\n{controller}  /  {seconds}" + (" s" if isinstance(seconds, int) else "")
        self.completed = set()
        self.active = None
        self.holding = self.busy = False
        self.canvas = tk.Canvas(self.root, width=980, height=610, highlightthickness=0, bg=BLACK)
        self.canvas.pack()
        self.widgets = []

    def cancel(self, event=None):
        if self.holding:
            self.error("Torque is still on. Support the arm and click Release torque, or cut motor power.")
        elif not self.busy:
            self.result.set("cancel")

    def error(self, message):
        messagebox.showwarning("SO-101  /  Check required", str(message), parent=self.root)

    def text(self, left, top, label, size=15, color=WHITE, *, bold=False, width=0):
        return self.canvas.create_text(left, top, text=label, anchor="nw", fill=color, width=width,
                                       font=(FONT, -size, "bold" if bold else "normal"))

    def button(self, left, top, width, label, action, primary=False):
        self.widgets.append(make_button(self.canvas, left, top, width, label, action, primary))

    def header(self, status, warning=False):
        for widget in self.widgets:
            widget.destroy()
        self.widgets.clear()
        self.canvas.delete("all")
        self.canvas.create_line(266, 0, 266, 610, fill=LINE)
        self.text(30, 30, "SO-101", 26, bold=True)
        self.text(30, 68, "Paddle balance", 16, MUTED)
        self.text(30, 142, "DIRECTION CHECKS", 12, MUTED, bold=True)
        self.text(210, 142, f"{len(self.completed)} / 5", 12, WHITE, bold=True)
        for index, joint in enumerate(ARM_JOINTS):
            top = 183 + 49 * index
            done = joint in self.completed
            active = joint == self.active
            color = WHITE if done or active else MUTED
            if active:
                self.canvas.create_rectangle(17, top - 10, 249, top + 29, fill=PANEL, outline="")
            self.canvas.create_oval(32, top + 2, 48, top + 18, outline=color, width=2, fill=WHITE if done else "")
            if done:
                self.canvas.create_line(36, top + 10, 39, top + 13, 45, top + 6, fill=BLACK, width=2)
            self.text(64, top, joint.replace("_", " ").capitalize(), 16, WHITE if active else color, bold=active)
        self.text(30, 516, "SESSION", 12, MUTED, bold=True)
        self.text(30, 543, self.device, 13, WHITE)
        draw_status(self.canvas, status, warning)
        self.canvas.create_line(308, 505, 940, 505, fill=LINE)

    def ask(self, title, steps, actions, *, status="READ ONLY   /   NO MOTOR COMMANDS", fields=(),
            restart=False, holding=False, warning=False):
        self.holding = holding
        self.root.deiconify()
        self.root.lift()
        self.result.set("")
        self.header(status, warning or holding)
        self.text(307, 81, title, 31, bold=True)
        top = 152
        for index, step in enumerate(steps, 1):
            self.text(309, top + 1, f"{index:02}", 14, MUTED, bold=True)
            item = self.text(352, top, step, 17, WHITE, width=578)
            top = self.canvas.bbox(item)[3] + (15 if fields else 22)
        entries = []
        for index, label in enumerate(fields):
            left = 308 + 320 * index
            self.text(left, 388, label, 14, MUTED, bold=True)
            entry = tk.Entry(self.canvas, font=(FONT, -18), bg=PANEL, fg=WHITE, insertbackground=WHITE,
                             highlightthickness=2, highlightbackground=LINE, highlightcolor=WHITE, relief="flat")
            entry.place(x=left, y=414, width=299, height=44)
            self.widgets.append(entry)
            entries.append(entry)

        if not holding:
            self.button(308, 534, 95, "Exit", self.cancel)
        if restart:
            self.button(416, 534, 116, "New baseline", lambda: self.result.set("restart"))
        width = 194 if len(actions) > 1 else 244
        for index, (value, label) in enumerate(actions):
            left = 940 - width - (len(actions) - index - 1) * (width + 10)
            self.button(left, 534, width, label, lambda value=value: self.result.set(value),
                        primary=index == len(actions) - 1)
        if entries:
            entries[0].focus_set()
        self.root.wait_variable(self.result)
        if self.result.get() == "cancel":
            raise SystemExit("Setup canceled. No motor commands sent.")
        return self.result.get(), [entry.get().strip() for entry in entries]

    def measure(self, capture, *args):
        self.busy = True
        self.header("READ ONLY   /   NO MOTOR COMMANDS")
        self.text(307, 81, "Reading five encoders", 31, bold=True)
        self.text(308, 154, "Keep the arm supported and still. This takes about two seconds.", 17)
        started = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                result = worker.submit(capture, *args)
                while not result.done():
                    fraction = min(0.98, (time.monotonic() - started) / 2.1)
                    self.canvas.delete("progress")
                    self.canvas.create_rectangle(308, 215, 308 + 630 * fraction, 220, fill=WHITE, outline="", tags="progress")
                    self.root.update()
                    time.sleep(0.03)
                return result.result()
        finally:
            self.busy = False

    def authorize(self, limit):
        self.ask("Before enabling torque", [
            "Keep a tested motor-power cutoff within reach. Keyboard shortcuts are not emergency stops.",
            "Keep the arm on its support and the ball off. Clear people, cables and the taped jaw.",
            f"The next panel lets you enable torque on IDs 1-5. Policy targets are limited to ±{limit} rad per joint from level.",
            "Remove support, clear your hands, then click Check & correct sag. The arm may move. Keep the ball off until the camera opens.",
        ], [("approve", "Continue to torque check")], status="POWERED SESSION   /   NO COMMANDS SENT", warning=True)
        self.root.withdraw()
        self.root.update()

    def release(self, reason):
        self.ask("Support the arm", [
            f"Control stopped: {reason[:105]}. The motors are still holding the last position.",
            "Replace the support. Keep hands clear of the joints. If anything moves unexpectedly, cut motor power.",
            "Click Release torque only when the support carries the arm. Closing this window does not switch off torque.",
        ], [("release", "Release torque")], status="TORQUE ON   /   HOLDING POSITION", holding=True)
        self.holding = False

    def after_run(self, reason, retry, problem=None):
        """Torque stays on. 'again': the arm returns slowly to level; 'release': the support is back."""
        if retry:
            steps = [f"Run ended: {reason[:110]}. The motors are holding; nothing needs to restart.",
                     "Try again: take the ball off and keep hands clear. The arm returns slowly to level, "
                     "checks sag, then the camera opens for the next ball.",
                     "Release torque: put the support back under the arm first. You can enable torque again afterwards."]
            actions = [("release", "Release torque"), ("again", "Try again")]
        else:
            steps = [f"Run ended: {reason[:110]}.",
                     f"Another attempt is not offered: {problem or 'arm check failed'}. The motors are still holding.",
                     "Put the support back under the arm, keep hands clear, then release torque. "
                     "If anything moves unexpectedly, cut motor power."]
            actions = [("release", "Release torque")]
        value, _ = self.ask("Run finished", steps, actions, status="TORQUE ON   /   HOLDING POSITION", holding=True)
        self.holding = value == "again"
        if value == "again":
            self.root.withdraw()
            self.root.update()
        return value

    def again_after_release(self):
        try:
            self.ask("Torque released", [
                "The arm rests on its support with torque off. The level measurement from this session is kept.",
                "Enable torque again starts from the torque check: no re-measuring, the arm holds wherever it rests.",
                "Exit ends the session and restores the servo gains.",
            ], [("again", "Enable torque again")], status="TORQUE OFF   /   ON SUPPORT")
        except SystemExit:
            return False
        self.root.withdraw()
        self.root.update()
        return True

    def finish(self, totals):
        self.holding = False
        self.root.deiconify()
        self.root.lift()
        safe = totals["torque"] in ("released", "never enabled")
        self.header("SESSION ENDED" if safe else "TORQUE NOT VERIFIED", not safe)
        self.text(307, 81, "Session complete" if not totals["stopped"] else "Session stopped", 31, bold=True)
        attempts = len(totals.get("attempts", [])) or 1
        self.text(308, 158, f"{attempts} attempt{'s' if attempts != 1 else ''}    /    {totals['commands']} policy commands    /    {totals['frames']} frames", 18)
        self.text(308, 208, str(totals["reason"])[:300], 16, MUTED, width=610)
        message = "Torque off verified. Disconnect motor power." if totals["torque"] == "released" else "Torque was not enabled."
        self.text(308, 365, message if safe else "Cut motor power now. Torque may still be on.", 18, WHITE, bold=True)
        self.button(696, 534, 244, "Close", lambda: self.result.set("close"), primary=True)
        self.root.wait_variable(self.result)
