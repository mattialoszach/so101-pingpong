"""ChArUco observations and pinhole calibration for the printed PRINT-1 target."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


MIN_VIEWS = 12
GOAL = 30
GRID = (4, 6)


@dataclass
class View:
    ids: np.ndarray
    points: np.ndarray
    sharpness: float
    issue: str = ""

    def distance(self, other):
        common, first, second = np.intersect1d(self.ids, other.ids, return_indices=True)
        if len(common) < 6:
            return np.inf
        delta = self.points[first] - other.points[second]
        return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))


class Target:
    def __init__(self, square_mm):
        if not np.isfinite(square_mm) or square_mm <= 0:
            raise ValueError("Square size must be positive and finite")
        self.spec = dict(squares=[9, 6], square_mm=square_mm, marker_mm=0.75 * square_mm,
                         dictionary="DICT_5X5_100")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        board = cv2.aruco.CharucoBoard((9, 6), square_mm, 0.75 * square_mm, dictionary)
        self.objects = board.getChessboardCorners()
        self.detector = cv2.aruco.CharucoDetector(board)

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None:
            return View(np.empty(0, int), np.empty((0, 2)), 0, "Show the PRINT-1 board")
        view = View(ids.ravel(), corners.reshape(-1, 2), 0)
        if len(ids) < 12:
            view.issue = "Show more of the board"
            return view
        hull = cv2.convexHull(view.points.astype(np.int32))
        if cv2.contourArea(hull) < gray.size * 0.035:
            view.issue = "Move closer to the board"
            return view
        left, top, width, height = cv2.boundingRect(hull)
        patch = gray[top:top + height, left:left + width]
        mask = np.zeros_like(patch)
        cv2.fillConvexPoly(mask, hull - (left, top), 255)
        edges = cv2.Laplacian(cv2.GaussianBlur(patch, (3, 3), 0), cv2.CV_32F)
        view.sharpness = float(cv2.meanStdDev(edges, mask=mask)[1].item() ** 2)
        if view.sharpness < 12:
            view.issue = "Soft image: check light / focus"
        return view


def coverage(views, size):
    grid = np.zeros(GRID, dtype=int)
    for view in views:
        cells = (view.points / size * GRID[::-1]).astype(int).clip(0, np.array(GRID[::-1]) - 1)
        grid[cells[:, 1], cells[:, 0]] += 1
    return grid


def fit(target, views, size):
    if len(views) < MIN_VIEWS:
        raise ValueError(f"Need at least {MIN_VIEWS} views")
    objects = [target.objects[view.ids] for view in views]
    pixels = [view.points for view in views]
    rms, matrix, dist, rotations, _, std, _, errors = cv2.calibrateCameraExtended(
        objects, pixels, size, None, None, flags=cv2.CALIB_USE_LU)
    if not np.isfinite(np.r_[rms, matrix.ravel(), dist.ravel(), std.ravel(), errors.ravel()]).all():
        raise ValueError("Invalid fit. Add tilted views")
    normals = np.array([cv2.Rodrigues(vector)[0][:, 2] for vector in rotations])
    grid = coverage(views, size)
    warnings = []
    if min(np.ptp(normals[:, :2], axis=0)) < 0.4:
        warnings.append("Tilt both ways on both axes")
    if np.count_nonzero(grid) < 20 or not grid[np.ix_([0, -1], [0, -1])].all():
        warnings.append("Reach all four image corners")
    if not (0 < matrix[0, 2] < size[0] and 0 < matrix[1, 2] < size[1]
            and 0.8 < matrix[0, 0] / matrix[1, 1] < 1.25):
        warnings.append("Check lens model and tilt")
    if rms > 0.5:
        warnings.append("High RMS: check blur / flatness")
    if errors.max() > max(1, 3 * np.median(errors)):
        warnings.append(f"Inspect view {errors.argmax() + 1:03d}")
    return dict(matrix=matrix.tolist(), distortion=dist.ravel().tolist(), rms_px=rms,
                views_used=len(views), per_view_rms_px=errors.ravel().tolist(),
                coverage=grid.tolist(), warnings=warnings, opencv=cv2.__version__)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Session:
    def __init__(self, folder: Path, camera, size, target):
        self.folder = folder
        self.size = tuple(size)
        self.target = target
        self.settings = dict(camera=camera, size=list(size), target=target.spec)
        self.views = []
        self.started = False

    @classmethod
    def load(cls, folder):
        settings = json.loads((folder / "session.json").read_text())
        target = Target(settings["target"]["square_mm"])
        session = cls(folder, settings["camera"], settings["size"], target)
        if settings != session.settings:
            raise ValueError("Incompatible board or capture settings")
        session.started = True
        for path in sorted(folder.glob("view-*.png")):
            if path != session.next_path():
                raise ValueError(f"Missing or renamed image: expected {session.next_path()}")
            frame = cv2.imread(str(path))
            if frame is None or frame.shape[1::-1] != session.size:
                raise ValueError(f"Unreadable or wrong resolution: {path}")
            view = target.detect(frame)
            if view.issue:
                raise ValueError(f"{path}: {view.issue}")
            session.views.append(view)
        return session

    def next_path(self):
        return self.folder / f"view-{len(self.views) + 1:03d}.png"

    def archive_fit(self):
        fit_path = self.folder / "intrinsics.json"
        if fit_path.exists():
            fit_path.replace(self.folder / "intrinsics.previous.json")

    def capture(self, frame, view):
        if not self.started:
            self.folder.mkdir(parents=True, exist_ok=False)
            save_json(self.folder / "session.json", self.settings)
            self.started = True
        path = self.next_path()
        temporary = self.folder / "capture.tmp.png"
        if path.exists() or not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot save {path}")
        self.archive_fit()
        temporary.replace(path)
        self.views.append(view)
        print(f"Saved {path} ({len(view.ids)} corners)", flush=True)

    def undo(self):
        if self.views:
            path = self.folder / f"view-{len(self.views):03d}.png"
            self.archive_fit()
            path.unlink()
            self.views.pop()

    def solve(self):
        result = fit(self.target, self.views, self.size)
        path = self.folder / "intrinsics.json"
        save_json(path, {**self.settings, **result})
        print(f"{path}: {len(self.views)} views, RMS {result['rms_px']:.3f} px", flush=True)
        for warning in result["warnings"]:
            print(f"Review: {warning}")
        return result
