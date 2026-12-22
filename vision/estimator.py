"""Three-frame ball estimator for the retaped camera, independent of the controller."""
from collections import deque
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from vision.extrinsics import LENS
from vision.tracking import HZ, PROFILE


CHECKPOINT = PROFILE.parents[1] / "weights/retaped-estimator.pt"
POSITION_SCALE = 0.073
VELOCITY_SCALE = 0.5
HISTORY = 3


def specification():
    return dict(version=1, hz=HZ, history=HISTORY, profile=sha256(PROFILE.read_bytes()).hexdigest(),
                lens=sha256(LENS.read_bytes()).hexdigest())


def features(rays, sine):
    """Pinhole center and angular radius, scaled for the calibrated field of view."""
    horizontal, vertical = np.moveaxis(rays[..., :2] / rays[..., 2:], -1, 0)
    return np.stack(((horizontal + 0.022) / 0.3, (vertical + 0.244) / 0.06,
                     (sine - 0.092) / 0.03, np.ones_like(sine)), axis=-1).astype(np.float32)


def network():
    return nn.Sequential(nn.Linear(4 * HISTORY, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                         nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 4))


def load_estimator(path=CHECKPOINT):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("spec") != specification():
        raise ValueError("Estimator does not match the selected camera, lens or input format")
    model = network()
    model.load_state_dict(checkpoint["model"])
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Nonfinite estimator parameters")
    return model.eval().requires_grad_(False)


class Estimator:
    def __init__(self, model):
        self.model = model
        self.window = deque(maxlen=HISTORY)

    def reset(self):
        self.window.clear()

    def position(self, ball):
        return self.update(features(ball.axis, ball.sine))

    @torch.inference_mode()
    def update(self, detection):
        if not self.window:
            self.window.extend(np.zeros_like(detection) for _ in range(HISTORY - 1))
        self.window.append(detection)
        prediction = self.model(torch.from_numpy(np.concatenate(self.window)))
        return prediction[:2].numpy().astype(float) * POSITION_SCALE
