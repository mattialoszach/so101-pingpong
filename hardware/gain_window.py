"""Desktop window for `hardware.gain_test`: supported holds at rising position gains.

Tk runs on the main thread. The motor bus lives on one worker thread, which
reports through a queue and blocks on the operator's button for each answer.
"""
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox

from hardware.calibration import ARM_JOINTS, load_arm_calibration
from hardware.check_arm import follower_port
from hardware.gain_test import MAX_DRIFT, run
from hardware.setup_window import AMBER, BACKGROUND, FONT, LINE, MINT, MUTED, SIDEBAR, WHITE

RED = "#ff7a7a"
WIDTH, HEIGHT = 980, 610


class GainWindow:
    def __init__(self, args, open_bus=None):
        self.args = args
        self.open_bus = open_bus or self.follower_bus
        self.root = tk.Tk()
        self.root.title("SO-101  /  Gain test")
        self.root.resizable(False, False)
        self.root.configure(bg=BACKGROUND)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(self.root, width=WIDTH, height=HEIGHT, highlightthickness=0, bg=BACKGROUND)
        self.canvas.pack()
        self.widgets = []
        self.events = Queue()
        self.answer = Event()
        self.reply = ""
        self.stop_requested = False
        self.state = "ready"            # ready, holding, asking, done
        self.results = {}               # gain -> verdict text
        self.current = None
        self.checklist()

    # ---------- drawing helpers (same look as the setup guide) ----------
    def text(self, left, top, label, size=15, color=WHITE, *, bold=False, width=0, tag=None):
        return self.canvas.create_text(left, top, text=label, anchor="nw", fill=color, width=width, tags=tag,
                                       font=(FONT, -size, "bold" if bold else "normal"))

    def button(self, left, top, width, label, action, color=MINT):
        primary = color != LINE
        button = tk.Label(self.canvas, text=label, bg=color, fg=BACKGROUND if primary else WHITE,
                          font=(FONT, -15, "bold"), cursor="hand2", highlightthickness=2,
                          highlightbackground=color, highlightcolor=WHITE)
        button.place(x=left, y=top, width=width, height=46)
        button.bind("<Button-1>", lambda event: action())
        button.bind("<Enter>", lambda event: button.configure(highlightbackground=WHITE))
        button.bind("<Leave>", lambda event: button.configure(highlightbackground=color))
        self.widgets.append(button)

    def frame(self, status, badge, title):
        for widget in self.widgets:
            widget.destroy()
        self.widgets.clear()
        self.canvas.delete("all")
        self.canvas.create_rectangle(0, 0, 266, HEIGHT, fill=SIDEBAR, outline="")
        self.text(30, 30, "SO-101", 26, bold=True)
        self.text(30, 68, "Gain test", 16, MUTED)
        self.text(30, 142, "POSITION GAIN", 12, MUTED, bold=True)
        for index, gain in enumerate(self.args.gains):
            top = 183 + 49 * index
            verdict = self.results.get(gain)
            color = MINT if verdict == "quiet" else RED if verdict else (AMBER if gain == self.current else MUTED)
            if gain == self.current and not verdict:
                self.canvas.create_rectangle(17, top - 10, 249, top + 29, fill=LINE, outline="")
            self.canvas.create_oval(32, top + 2, 48, top + 18, outline=color, width=2,
                                    fill=color if verdict else "")
            self.text(64, top, f"P = {gain}", 16, WHITE if gain == self.current else color, bold=gain == self.current)
            if verdict:
                self.text(160, top + 2, verdict, 13, color)
        self.text(30, 516, "SESSION", 12, MUTED, bold=True)
        self.text(30, 543, f"{self.args.serial}  /  {self.args.seconds:.0f} s per gain", 13)
        self.canvas.create_oval(308, 39, 318, 49, fill=badge, outline="")
        self.text(329, 35, status, 13, badge, bold=True)
        self.text(307, 81, title, 31, bold=True)
        self.canvas.create_line(308, 505, 940, 505, fill=LINE)

    def steps(self, items, top=152):
        for index, step in enumerate(items, 1):
            self.text(309, top + 1, f"{index:02}", 14, MUTED, bold=True)
            item = self.text(352, top, step, 17, width=578)
            top = self.canvas.bbox(item)[3] + 20
        return top

    # ---------- screens ----------
    def checklist(self):
        self.frame("TORQUE OFF", MINT, "Supported hold test")
        gains = ", ".join(map(str, self.args.gains))
        self.steps([
            "Leave the arm resting on its support for the whole test. Ball off, base secured, hands clear.",
            "Keep your hand on the motor-power cutoff. The buttons here are not an emergency stop.",
            f"Torque comes on where the arm rests. Each gain ({gains}) is held for "
            f"{self.args.seconds:.0f} s, then the gain drops back and you say whether it was quiet.",
            "Listen and watch for buzzing, humming, trembling or a shivering paddle. Cut power at once if it shakes.",
        ])
        self.button(308, 534, 95, "Exit", self.close, LINE)
        self.button(696, 534, 244, "Start hold test", self.start)

    def holding(self, gain, elapsed, stats):
        self.current = gain
        if self.state != "holding":
            self.state = "holding"
            self.frame(f"TORQUE ON   /   P = {gain}", AMBER, f"Holding at P = {gain}")
            self.text(308, 150, "Watch and listen. Cut motor power for any buzzing or shaking.", 17, AMBER)
            self.text(308, 240, "JOINT", 12, MUTED, bold=True)
            self.text(500, 240, "MAX DRIFT", 12, MUTED, bold=True)
            self.text(640, 240, "LOAD RANGE", 12, MUTED, bold=True)
            self.text(800, 240, "TEMP", 12, MUTED, bold=True)
            self.button(696, 534, 244, "Stop now", self.stop, RED)
        self.canvas.delete("live")
        fraction = min(1.0, elapsed / self.args.seconds)
        self.canvas.create_rectangle(308, 200, 940, 205, fill=LINE, outline="", tags="live")
        self.canvas.create_rectangle(308, 200, 308 + 632 * fraction, 205, fill=AMBER, outline="", tags="live")
        for index, joint in enumerate(ARM_JOINTS):
            top = 268 + 40 * index
            item = stats[joint]
            drift = item["max_drift"]
            self.text(308, top, joint.replace("_", " ").capitalize(), 16, tag="live")
            self.text(500, top, f"{drift} ticks", 16, RED if drift >= MAX_DRIFT else WHITE, tag="live")
            self.text(640, top, f"{item['load_min']} … {item['load_max']}", 16, tag="live")
            self.text(800, top, f"{item['max_temperature']} °C", 16, tag="live")

    def asking(self, gain):
        self.state = "asking"
        later = [value for value in self.args.gains if value > gain]
        self.frame("TORQUE ON   /   ORIGINAL GAIN", AMBER, f"Was P = {gain} quiet?")
        self.steps([
            f"The hold at P = {gain} is finished; the servos are back at their original gain.",
            "Quiet means no buzzing, humming, trembling or paddle shiver at all during the hold.",
        ])
        self.button(308, 534, 300, "Noise or shaking: stop", lambda: self.respond("n"), RED)
        label = f"Quiet: try P = {later[0]}" if later else "Quiet: finish"
        self.button(696, 534, 244, label, lambda: self.respond("y"))

    def finished(self, report, path):
        self.state = "done"
        self.current = None
        safe = report["torque"] in ("released", "never enabled")
        self.frame("TORQUE OFF" if safe else "CUT MOTOR POWER NOW", MINT if safe else RED,
                   "Test finished" if safe else "Torque not verified off")
        top = 152
        for item in report["holds"]:
            worst = max(item["joints"].values(), key=lambda value: value["max_drift"])
            reversals = sum(value["reversals"] for value in item["joints"].values())
            verdict = {True: "quiet", False: "noise reported", None: "not confirmed"}[item.get("operator_quiet")]
            self.text(308, top, f"P = {item['gain']}", 17, bold=True)
            self.text(420, top, f"max drift {worst['max_drift']} ticks   /   {reversals} reversals   /   {verdict}", 17)
            top += 34
        self.text(308, top + 14, f"Stop: {report['stop'] or 'completed'}", 15, MUTED, width=620)
        restored = "Original gains restored." if report["gains_restored"] else "Gains NOT restored: power-cycle the motors."
        self.text(308, top + 60, restored, 15, MINT if report["gains_restored"] else RED)
        self.text(308, 450, f"Saved {path}", 12, MUTED, width=620)
        self.text(308, 400, "Torque off verified. Disconnect motor power when done." if safe
                  else "Cut motor power before touching the arm.", 17, MINT if safe else RED, bold=True)
        self.button(696, 534, 244, "Close", self.root.destroy)

    def failed(self, message):
        self.state = "done"
        self.frame("NO MOTOR COMMANDS SENT", MINT, "Test did not start")
        self.text(308, 152, str(message), 17, width=620)
        self.button(696, 534, 244, "Close", self.root.destroy)

    # ---------- actions ----------
    def start(self):
        self.state = "holding-start"
        self.frame("STARTING", AMBER, "Enabling torque")
        self.text(308, 152, "Checking calibration, then torque on at the original gain.", 17)
        Thread(target=self.worker, daemon=True).start()
        self.root.after(30, self.poll)

    def stop(self):
        self.stop_requested = True

    def respond(self, value):
        self.reply = value
        self.state = "holding-start"
        self.answer.set()

    def close(self):
        if self.state in ("ready", "done"):
            self.root.destroy()
        else:
            messagebox.showwarning("SO-101  /  Torque on",
                                   "Torque is on. Use Stop now (or cut motor power); the window closes after release.",
                                   parent=self.root)

    # ---------- worker thread ----------
    def follower_bus(self):
        import rustypot

        model, definition = rustypot.find_model("sts3215")
        if model != 777:
            raise ValueError("Unexpected follower model")
        port = follower_port(self.args.serial)
        return model, rustypot.Bus(port, 1_000_000, 0.02, {motor_id: definition for motor_id in range(1, 6)})

    def worker(self):
        def ask(gain):
            self.answer.clear()
            self.events.put(("ask", gain))
            self.answer.wait()
            self.results[gain] = "quiet" if self.reply == "y" else "noise"
            return self.reply

        def on_sample(gain, elapsed, stats):
            self.events.put(("sample", (gain, elapsed, json.loads(json.dumps(stats)))))

        try:
            arm = load_arm_calibration(self.args.file)
            model, connection = self.open_bus()
            with connection as bus:
                report = run(bus, arm, model, self.args.gains, self.args.seconds, ask=ask,
                             display=lambda line: None, on_sample=on_sample, stop=lambda: self.stop_requested)
        except Exception as error:
            self.events.put(("failed", error))
            return
        for item in report["holds"]:
            self.results.setdefault(item["gain"], "quiet" if item.get("operator_quiet") else "noise")
        if report["stop"] and report["holds"] and report["holds"][-1].get("operator_quiet") is None:
            self.results[report["holds"][-1]["gain"]] = "stopped"
        path = Path("outputs/hardware") / f"{datetime.now():%Y%m%d-%H%M%S-%f}-gain-test.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
        self.events.put(("done", (report, path)))

    def poll(self):
        latest = None
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "sample":
                    latest = payload
                    continue
                if latest:
                    self.holding(*latest)
                    latest = None
                if kind == "ask":
                    self.asking(payload)
                elif kind == "done":
                    self.finished(*payload)
                elif kind == "failed":
                    self.failed(payload)
        except Empty:
            pass
        if latest and self.state != "asking":
            self.holding(*latest)
        if self.state != "done":
            self.root.after(30, self.poll)

    def run(self):
        self.root.mainloop()
