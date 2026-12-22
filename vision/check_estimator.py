"""Compare independent stills with geometry or measured PADDLE-1 validation coordinates."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vision.calibrate_paddle import Session
from vision.estimator import CHECKPOINT, load_estimator
from vision.extrinsics import validation
from vision.tracking import Tracker, retaped_pose


def check(paths, model, targets=None):
    pose = retaped_pose()
    predictions, geometric = [], []
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot read {path}")
        baseline, _ = Tracker(pose).observe(frame, 0.)
        estimate, row = Tracker(pose, model).observe(frame, 0.)
        if estimate is None or baseline is None:
            raise ValueError(f"Rejected {path}: {row['rejection'] or row['status']}")
        predictions.append(estimate)
        geometric.append(baseline)
    if not predictions:
        raise ValueError("No stills found")
    difference = np.array([estimate.xy_mm - baseline.xy_mm for estimate, baseline in zip(predictions, geometric)])
    report = dict(stills=len(predictions), neural_minus_geometry_mm=dict(
        bias=difference.mean(0).tolist(), rms=np.sqrt(np.mean(difference**2, axis=0)).tolist(),
        worst_abs=np.abs(difference).max(0).tolist()))
    if targets is not None:
        report.update(neural=validation(predictions, targets), geometry=validation(geometric, targets))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stills", type=Path, help="folder of freely placed ball-*.png images, no ground truth")
    source.add_argument("--measured", type=Path, help="completed independent --check-ball session on this fit")
    parser.add_argument("--estimator", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    targets = None
    if args.measured:
        session = Session.load(args.measured)
        pose = retaped_pose()
        if (not session.done or not np.allclose(session.pose.rotation, pose.rotation)
                or not np.allclose(session.pose.translation, pose.translation)):
            parser.error("Expected a completed measurement session on the unchanged retaped fit")
        targets = session.targets
        paths = [session.path(index + 1) for index in range(len(session.seats), session.count)]
    else:
        paths = sorted(args.stills.glob("ball-*.png"))
    report = check(paths, load_estimator(args.estimator), targets)
    print(json.dumps(report, indent=2, allow_nan=False))
    if targets is not None and not report["neural"]["passed"]:
        parser.exit(2, "Neural estimates exceeded the static error goals.\n")


if __name__ == "__main__":
    main()
