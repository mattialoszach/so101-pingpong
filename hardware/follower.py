"""Register access to motors IDs 1-5. The gripper is never addressed."""
from hardware.calibration import ARM_JOINTS
from hardware.check_arm import read, verify
from hardware.control import START_TICKS, Stop


TORQUE_LIMIT = 700      # RAM, per mille of rated torque; never raised above the present value
GOAL_SPEED = 977        # RAM, steps/s (~1.5 rad/s): servo-side cap below the 2 rad/s stop
ACCELERATION = 254      # RAM, 100 steps/s² (~39 rad/s²): below the 60 rad/s² stop
MAX_TEMPERATURE = 55    # deg C, stops the run; the servo's own limit is higher
# LeRobot leaves every servo at P=16, where the shoulder hangs 13-22 ticks low. Stiffness grows by
# about 0.52 Nm/rad per unit of P. The session's gains are written with the EEPROM lock set (not
# saved at power-off) and restored after torque release.
POSITION_GAIN = 96                  # pan, shoulder and elbow
GAIN_CHOICES = (64, 96, 128)
WRIST_P, WRIST_D = 64, 32           # softer, so the paddle neck does not ring
WRISTS = ("wrist_flex", "wrist_roll")
WRITABLE = ("torque_limit", "acceleration", "goal_speed", "goal_position", "torque_enable", "lock", "p_coefficient",
            "d_coefficient")


def glide(previous, target, substeps):
    """Evenly spaced integer goals from one validated goal to the next, ending exactly on the target."""
    return [{joint: previous[joint] + round((target[joint] - previous[joint]) * step / substeps) for joint in target}
            for step in range(1, substeps + 1)]


class Follower:
    def __init__(self, bus, evidence, model=777, gain=POSITION_GAIN):
        if gain not in GAIN_CHOICES:
            raise Stop(f"Position gain {gain} not in {GAIN_CHOICES}")
        self.bus, self.evidence, self.model, self.gain = bus, evidence, model, gain
        self.energized = False
        self.settings = {}
        self.gains = {}  # joint -> (original p_coefficient, original lock) while raised
        self.goal = {}   # last acknowledged goal per joint
        self.damping = {}  # joint -> original d_coefficient while changed

    def check(self):
        verify(self.bus, self.evidence.arm, self.model)
        for motor_id in range(1, 6):
            if read(self.bus, motor_id, "angular_resolution") != 1:
                raise Stop(f"Motor {motor_id}: expected single-turn encoder resolution")

    def sample(self, torque):
        return self.evidence.sample(self.bus, torque)

    def feedback(self, joint):
        motor_id = self.evidence.arm[joint].id
        values = {key: read(self.bus, motor_id, key, retries=0) for key in
                  ("status", "present_load", "present_current", "present_voltage", "present_temperature")}
        if values["status"]:
            raise Stop(f"{joint}: servo alarm during sag check ({values['status']})")
        return values

    def temperature(self, joint):
        """One quick health reading during control."""
        motor_id = self.evidence.arm[joint].id
        try:
            alarm, value = (read(self.bus, motor_id, key, retries=0) for key in ("status", "present_temperature"))
        except ValueError as error:
            raise Stop(str(error)) from error
        if alarm:
            raise Stop(f"{joint}: servo alarm ({alarm})")
        if value >= MAX_TEMPERATURE:
            raise Stop(f"{joint}: {value} °C, let the motors cool down")
        return value

    def write(self, motor_id, register, value, *, retries=0):
        """Zero retries in the control loop. Setup writes on the supported arm pass
        retries=1: each is idempotent and read back before the session continues."""
        if motor_id not in range(1, 6) or register not in WRITABLE:
            raise Stop("Writes are limited to RAM control registers on IDs 1-5")
        if register == "p_coefficient" and not 1 <= value <= self.gain:
            raise Stop(f"Motor {motor_id}: position gain {value} outside the session limit")
        if register == "d_coefficient" and value != WRIST_D:
            raise Stop(f"Motor {motor_id}: unexpected damping {value}")
        try:
            status = self.bus.write_register_with_error(motor_id, register, value, retries=retries)
        except (OSError, RuntimeError, ValueError) as error:
            raise Stop(f"Motor {motor_id} {register}: {error}") from error
        if status:
            raise Stop(f"Motor {motor_id} {register}: error status 0x{status:02x}")
        if register == "goal_position":
            self.goal[ARM_JOINTS[motor_id - 1]] = value

    def enable(self, start, tolerance=START_TICKS):
        """Hold the supported pose: cap RAM limits, goal = present position, then torque on."""
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            original = read(self.bus, motor_id, "torque_limit")
            if not 1 <= original <= 1000:
                raise Stop(f"{joint}: invalid torque limit {original}")
            limits = dict(torque_limit=min(original, TORQUE_LIMIT), acceleration=ACCELERATION, goal_speed=GOAL_SPEED)
            for register, value in limits.items():
                self.write(motor_id, register, value, retries=1)
                if read(self.bus, motor_id, register) != value or read(self.bus, motor_id, "torque_enable") != 0:
                    raise Stop(f"{joint}: {register} not acknowledged or torque changed")
            self.settings[joint] = dict(original_torque_limit=original, **limits)
        self.raise_gains()
        goal = {}
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            position = read(self.bus, motor_id, "present_position", retries=0)
            if abs(position - start[joint]) > tolerance:
                raise Stop(f"{joint}: too far from the recorded start")
            self.energized = True  # a goal write alone can energize the servo
            self.write(motor_id, "goal_position", position, retries=1)
            if read(self.bus, motor_id, "goal_position") != position:
                raise Stop(f"{joint}: goal not acknowledged")
            goal[joint] = position
        for motor_id in range(1, 6):
            self.write(motor_id, "torque_enable", 1)
        self.sample(1)
        return goal

    def raise_gains(self):
        """Torque still off: lock EEPROM saving, then set P, and D on the wrist. Never lowers a gain."""
        for joint in ARM_JOINTS:
            motor_id = self.evidence.arm[joint].id
            original, lock = read(self.bus, motor_id, "p_coefficient"), read(self.bus, motor_id, "lock")
            if not 1 <= original <= 254:
                raise Stop(f"{joint}: invalid position gain {original}")
            gain = max(original, WRIST_P if joint in WRISTS else self.gain)
            self.settings[joint].update(original_p_coefficient=original, original_lock=lock, p_coefficient=gain)
            if gain == original:
                continue
            self.gains[joint] = (original, lock)
            if lock != 1:
                self.write(motor_id, "lock", 1, retries=1)
                if read(self.bus, motor_id, "lock") != 1:
                    raise Stop(f"{joint}: EEPROM lock not acknowledged; gain left unchanged")
            self.write(motor_id, "p_coefficient", gain, retries=1)
            if read(self.bus, motor_id, "p_coefficient") != gain or read(self.bus, motor_id, "torque_enable") != 0:
                raise Stop(f"{joint}: position gain not acknowledged or torque changed")
            if joint in WRISTS:
                self.damping[joint] = read(self.bus, motor_id, "d_coefficient")
                self.write(motor_id, "d_coefficient", WRIST_D, retries=1)
                if read(self.bus, motor_id, "d_coefficient") != WRIST_D:
                    raise Stop(f"{joint}: damping not acknowledged")
                self.settings[joint]["d_coefficient"] = WRIST_D

    def restore_gains(self):
        """After torque-off: put back the original D, P and lock. Failure is reported, not raised."""
        failed = []
        for joint, original in list(self.damping.items()):
            motor_id = self.evidence.arm[joint].id
            try:
                self.bus.write_register_with_error(motor_id, "d_coefficient", original, retries=1)
                if read(self.bus, motor_id, "d_coefficient") == original:
                    del self.damping[joint]
                    continue
            except (OSError, RuntimeError, ValueError):
                pass
            failed.append(joint)
        for joint, (original, lock) in list(self.gains.items()):
            motor_id = self.evidence.arm[joint].id
            try:
                self.bus.write_register_with_error(motor_id, "p_coefficient", original, retries=1)
                if lock != 1:
                    self.bus.write_register_with_error(motor_id, "lock", lock, retries=1)
                if read(self.bus, motor_id, "p_coefficient") == original:
                    del self.gains[joint]
                    continue
            except (OSError, RuntimeError, ValueError):
                pass
            failed.append(joint)
        return failed

    def send(self, goals):
        for motor_id, joint in enumerate(ARM_JOINTS, 1):
            self.write(motor_id, "goal_position", goals[joint])

    def release(self):
        failed = []
        for motor_id in range(1, 6):
            for _ in range(2):
                try:
                    status = self.bus.write_register_with_error(motor_id, "torque_enable", 0, retries=0)
                    if not status and read(self.bus, motor_id, "torque_enable", retries=0) == 0:
                        break
                except (KeyboardInterrupt, OSError, RuntimeError, ValueError):
                    continue
            else:
                failed.append(motor_id)
        if failed:
            raise Stop(f"CUT MOTOR POWER NOW: torque-off not verified on IDs {failed}")
        self.energized = False
