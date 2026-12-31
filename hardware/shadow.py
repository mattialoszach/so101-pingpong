"""Read-only, evidence-gated camera and follower input for shadow inference."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import cv2
import numpy as np

from hardware.calibration import ARM_JOINTS, load_arm_calibration
from hardware.check_arm import MAX_SPREAD, MIN_MARGIN, checked_ticks, follower_port, read, verify
from hardware.control import LIMITS, TICK_RAD, Stop
from hardware.reference import validate
from vision.extrinsics import SIZE


@dataclass(frozen=True)
class Reference:
    arm: dict
    home: dict
    signs: dict
    serial: str

    def start_ticks(self, path):
        if path is None:
            return self.home.copy()
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or report.get("adapter_serial") != self.serial:
            raise Stop("Start recording does not match the follower adapter")
        ticks = checked_ticks(report, self.arm)
        for joint in ARM_JOINTS:
            if abs(ticks[joint] - self.home[joint]) > MAX_SPREAD:
                raise Stop(f"{joint}: recorded start does not match the verified level pose")
        return ticks

    def sample(self, bus, torque=0):
        ticks = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            if read(bus, motor_id, "torque_enable", retries=0) != torque:
                raise Stop(f"{joint}: expected torque {'on' if torque else 'off'}")
            position = read(bus, motor_id, "present_position", retries=0)
            motor = self.arm[joint]
            if (type(position) is not int or not motor.range_min + MIN_MARGIN <= position
                    <= motor.range_max - MIN_MARGIN):
                raise Stop(f"{joint}: invalid encoder reading or insufficient range margin")
            ticks[joint] = position
        offsets = [self.signs[name] * (ticks[name] - self.home[name]) for name in ARM_JOINTS]
        return ticks, np.asarray(offsets) * TICK_RAD

    def preview_ticks(self, offsets):
        if len(offsets) != len(ARM_JOINTS):
            raise Stop("Expected five proposed tick offsets")
        goals = {}
        for joint, offset in zip(ARM_JOINTS, offsets):
            motor = self.arm[joint]
            if type(offset) is not int or abs(offset) > LIMITS.target_offset_rad / TICK_RAD:
                raise Stop(f"{joint}: invalid proposed tick offset")
            goal = self.home[joint] + self.signs[joint] * offset
            if not motor.range_min + MIN_MARGIN <= goal <= motor.range_max - MIN_MARGIN:
                raise Stop(f"{joint}: proposed tick outside range margin")
            goals[joint] = goal
        return goals


def reference(path, calibration, serial):
    arm = load_arm_calibration(calibration)
    manifest = json.loads(path.read_text())
    ticks, signs = validate(manifest, path.parent, arm, serial)
    return Reference(arm, ticks, signs, serial)


def capture_frames(index, latest, done):
    camera = None
    try:
        camera = cv2.VideoCapture(index)
        if not camera.isOpened():
            raise Stop("Cannot open requested camera")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        while not done.is_set():
            started = time.monotonic()
            ok, frame = camera.read()
            timestamp = time.monotonic()
            if not ok or frame is None or frame.shape[1::-1] != SIZE:
                raise Stop("Expected a native 1920 x 1080 wrist frame")
            try:
                latest.put_nowait((frame, timestamp, timestamp - started))
            except Full:
                raise Stop("Camera queue overrun; discarded run") from None
    except Exception as error:
        try:
            latest.get_nowait()
        except Empty:
            pass
        latest.put_nowait(error)
    finally:
        if camera is not None:
            camera.release()


@contextmanager
def live_samples(reference, index, before_camera):
    import rustypot

    model, definition = rustypot.find_model("sts3215")
    if model != 777:
        raise Stop("Unexpected follower model")
    port = follower_port(reference.serial)
    motors = {motor_id: definition for motor_id in range(1, 6)}
    with rustypot.Bus(port, 1_000_000, 0.02, motors) as bus:
        verify(bus, reference.arm, model)
        for motor_id in motors:
            if read(bus, motor_id, "angular_resolution") != 1:
                raise Stop(f"Motor {motor_id}: expected single-turn encoder resolution")
        before_camera(lambda: reference.sample(bus)[0])
        verify(bus, reference.arm, model)
        latest = Queue(maxsize=1)
        done = Event()
        worker = Thread(target=capture_frames, args=(index, latest, done), daemon=True)
        worker.start()

        def sample(record):
            try:
                item = latest.get(timeout=3.0 if record["tick"] == 0 else LIMITS.max_age_s)
            except Empty:
                raise Stop("Camera watchdog expired") from None
            if isinstance(item, Exception):
                raise item
            frame, frame_time, read_duration = item
            record["camera_read_ms"] = 1000 * read_duration
            if record["tick"] and read_duration > LIMITS.max_age_s:
                raise Stop("Camera read deadline exceeded")
            encoder_time = time.monotonic()
            ticks, offsets = reference.sample(bus)
            record.update(ticks=ticks, encoder_read_ms=1000 * (time.monotonic() - encoder_time))
            return frame, frame_time, offsets, encoder_time

        try:
            yield sample
        finally:
            done.set()
            worker.join(timeout=0.5)
            if worker.is_alive():
                raise Stop("Camera did not shut down within 500 ms")
        verify(bus, reference.arm, model)
