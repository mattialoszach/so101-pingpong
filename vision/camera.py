"""Open the wrist camera with saved shutter, gain and color settings (USB video controls through libusb).

macOS and OpenCV do not manage these: the picture can turn green between sessions
and a long shutter blurs a rolling ball. Only the camera is addressed, never the robot.

    python -m vision.camera            show the current settings
    python -m vision.camera --apply    apply configs/vision/camera-settings.json
    python -m vision.camera --reset    restore the camera's own defaults
"""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes.util import find_library
import json
from pathlib import Path
import time

import cv2

from vision.extrinsics import SIZE


SETTINGS = Path(__file__).resolve().parents[1] / "configs/vision/camera-settings.json"
VENDOR, PRODUCT = 0x0C45, 0x6366            # InnoMaker U20CAM-1080p-S1
TERMINAL, PROCESSING = 1, 2                 # UVC units of this camera
# name: (unit, selector, bytes). Order matters: automatic modes go off before the manual values.
CONTROLS = dict(auto_exposure=(TERMINAL, 2, 1), exposure_100us=(TERMINAL, 4, 4),
                auto_white_balance=(PROCESSING, 11, 1), white_balance_k=(PROCESSING, 10, 2),
                gain=(PROCESSING, 4, 2), brightness=(PROCESSING, 2, 2), contrast=(PROCESSING, 3, 2),
                saturation=(PROCESSING, 7, 2), gamma=(PROCESSING, 9, 2), sharpness=(PROCESSING, 8, 2),
                backlight=(PROCESSING, 1, 2), power_line=(PROCESSING, 5, 1))
MANUAL_EXPOSURE, AUTO_EXPOSURE = 1, 8
SET, GET, DEFAULT = 0x01, 0x81, 0x87


class CameraSettingsError(ValueError):
    pass


@contextmanager
def _device():
    path = find_library("usb-1.0") or "/opt/homebrew/lib/libusb-1.0.dylib"
    try:
        library = ctypes.CDLL(path)
    except OSError as error:
        raise CameraSettingsError("libusb is missing; install it with: brew install libusb") from error
    library.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
    library.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
    library.libusb_close.argtypes = library.libusb_exit.argtypes = [ctypes.c_void_p]
    library.libusb_control_transfer.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16,
                                                ctypes.c_uint16, ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint]
    context = ctypes.c_void_p()
    if library.libusb_init(ctypes.byref(context)):
        raise CameraSettingsError("Cannot start libusb")
    try:
        handle = library.libusb_open_device_with_vid_pid(context, VENDOR, PRODUCT)
        if not handle:
            raise CameraSettingsError("InnoMaker wrist camera not found on USB")

        def request(code, name, value=None):
            unit, selector, size = CONTROLS[name]
            data = ctypes.create_string_buffer(b"" if value is None else value.to_bytes(size, "little", signed=size == 2),
                                               size)
            count = library.libusb_control_transfer(handle, 0x21 if value is not None else 0xA1, code,
                                                    selector << 8, unit << 8, data, size, 1000)
            if count != size:
                raise CameraSettingsError(f"Camera rejected {name}" + ("" if value is None else f" = {value}"))
            return int.from_bytes(data.raw[:size], "little", signed=size == 2)

        try:
            yield request
        finally:
            library.libusb_close(handle)
    finally:
        library.libusb_exit(context)


def current():
    with _device() as request:
        return {name: request(GET, name) for name in CONTROLS}


def apply(settings=None):
    """Write the settings and check that the camera reports them back."""
    if settings is None:
        settings = json.loads(SETTINGS.read_text())["settings"]
    if set(settings) - set(CONTROLS):
        raise CameraSettingsError(f"Unknown settings: {sorted(set(settings) - set(CONTROLS))}")
    with _device() as request:
        for name in CONTROLS:
            if name in settings:
                request(SET, name, settings[name])
        actual = {name: request(GET, name) for name in settings}
    if actual != settings:
        raise CameraSettingsError(f"Camera kept different values: {actual}")
    return actual


def reset():
    with _device() as request:
        defaults = {name: request(DEFAULT, name) for name in CONTROLS}
        manual = {"exposure_100us": "auto_exposure", "white_balance_k": "auto_white_balance"}
        for name in [*manual, *(name for name in CONTROLS if name not in manual)]:
            if name in manual:                                  # writable only in manual mode
                request(SET, manual[name], MANUAL_EXPOSURE if name == "exposure_100us" else 0)
            request(SET, name, defaults[name])
        return {name: request(GET, name) for name in CONTROLS}


def open_camera(index, settle_s=1.5, size=SIZE):
    """An opened 1920 x 1080 capture with the saved settings; waits for the white balance."""
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise CameraSettingsError("Cannot open camera. Check index and camera permission.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        camera.read()
        apply()
        ready = time.monotonic() + settle_s
        while time.monotonic() < ready and camera.grab():
            pass
    except BaseException:
        camera.release()
        raise
    return camera


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    try:
        values = apply() if args.apply else reset() if args.reset else current()
    except CameraSettingsError as error:
        parser.exit(1, f"Camera settings: {error}\n")
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
