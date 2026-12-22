"""Measure display-request to wrist-camera readback delay, not motor latency."""
import argparse
import json
import time

import cv2
import numpy as np

from vision.extrinsics import SIZE


TITLE = "SO-101  |  Camera delay  |  Q to quit"
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)


def marker(identifier):
    square = cv2.aruco.generateImageMarker(DICTIONARY, identifier, 420)
    return cv2.copyMakeBorder(square, 70, 70, 70, 70, cv2.BORDER_CONSTANT, value=255)


def visible(detector, frame, identifier):
    _, ids, _ = detector.detectMarkers(frame)
    return ids is not None and ids.size == 1 and int(ids.item()) == identifier


def measure(index, count):
    detector = cv2.aruco.ArucoDetector(DICTIONARY)
    camera = cv2.VideoCapture(index)
    delays = []
    try:
        if not camera.isOpened():
            raise ValueError("Cannot open the selected camera")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        for identifier in range(count + 1):
            image = marker(identifier)
            requested = time.monotonic()
            cv2.imshow(TITLE, image)
            seen = False
            while True:
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    raise ValueError("Canceled")
                ok, frame = camera.read()
                received = time.monotonic()
                if not ok or frame is None or frame.shape[1::-1] != SIZE:
                    raise ValueError("Expected 1920 × 1080 camera frames")
                elapsed = received - requested
                if not seen and visible(detector, frame, identifier):
                    seen = True
                    if identifier:
                        delays.append(1000 * elapsed)
                if seen and elapsed >= 0.35:
                    break
                if elapsed > (2 if identifier else 30):
                    raise ValueError(f"Marker {identifier} not seen; check the screen, view and camera index")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return dict(request_to_read_ms=delays, p50_p95_ms=np.percentile(delays, [50, 95]).tolist(),
                includes="display scheduling, scanout, capture, buffering and host polling; no motors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    if args.camera < 0 or not 1 <= args.count <= 99:
        parser.error("Use a nonnegative camera index and 1–99 transitions")
    try:
        print(json.dumps(measure(args.camera, args.count), indent=2))
    except (ValueError, cv2.error) as error:
        parser.exit(1, f"Delay check stopped: {error}\n")


if __name__ == "__main__":
    main()
