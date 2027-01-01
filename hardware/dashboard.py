"""The camera window during a run."""
import cv2
import numpy as np

from hardware.calibration import ARM_JOINTS
from hardware.control import Stop, ball_ready
from hardware.start_panel import TITLE
from vision import theme


REASONS = dict(
    no_candidate="No orange ball in view",
    clipped="Ball touches the image edge",
    weak_color="Orange area too faint: check lighting",
    shape="Outline not round: hand in view or ball moving?",
    plane="Not on the paddle plane",
    diameter="Size does not match a 40 mm ball: check camera calibration",
    outside="Ball outside the paddle area",
    estimator_range="Estimate off the paddle",
    ambiguous="More than one ball candidate: remove orange objects",
    missing="No ball detected",
    read_failed="Camera read failed",
)


def dashboard(frame, record, mode):
    """Draw one period and return the pressed key. Q, Esc or closing the window stops the run."""
    canvas = np.full((540, 1080, 3), theme.BLACK, np.uint8)
    black, muted, white = map(theme.bgr, (theme.BLACK, theme.MUTED, theme.WHITE))
    canvas[66:471, :720] = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)

    def text(left, top, label, color=white, scale=0.55):
        cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def notice(headline, detail, strong):
        """Over the picture: white when the operator can act, black with a white outline while waiting."""
        cv2.rectangle(canvas, (0, 66), (719, 126), white if strong else black, cv2.FILLED)
        cv2.rectangle(canvas, (0, 66), (719, 126), white, 1)
        text(16, 96, headline, black if strong else white, 0.8)
        text(16, 118, detail, black if strong else white, 0.5)

    cv2.rectangle(canvas, (10, 12), (161, 50), white, cv2.FILLED)
    text(18, 38, "TORQUE ON", black, 0.72)
    text(180, 38, f"{mode.upper()}   /   {record['state'].upper()}", white, 0.72)
    text(735, 38, f"Tick {record['tick']}   |   {record['processing_ms']:.1f} ms processing")
    row = record["ball"]
    text(735, 93, f"Wrist: {row['rejection'] or row['status']}")
    if row["x_mm"] is not None:
        text(735, 130, f"XY  {row['x_mm']:+.1f}, {row['y_mm']:+.1f} mm")
        text(735, 161, f"V    {row['vx_m_s']:+.3f}, {row['vy_m_s']:+.3f} m/s")
    text(735, 216, "Joint           measured / proposed", muted)
    for index, joint in enumerate(ARM_JOINTS):
        top = 257 + index * 35
        text(735, top, joint)
        text(888, top, f"{record['offset_rad'][index]:+.3f}")
        text(985, top, f"{record['proposed_offset_rad'][index]:+.3f}" if "proposed_offset_rad" in record else "---")
    if record["state"] == "holding":
        notice("WAITING FOR THE BALL  -  arm holds its pose", "Starts moving by itself when the ball is back. Q: stop", False)
        text(735, 447, REASONS.get(record["holding"], record["holding"])[:38])
    elif record["state"] == "place ball":
        seen, waiting = ball_ready(row)
        headline = ("BALL READY  -  press SPACE to start" if seen else "BALL DETECTED  -  NOT READY" if waiting
                    else "NO BALL DETECTED")
        detail = ("Hands clear first" if seen else waiting
                  or REASONS.get(row["rejection"] or row["status"], row["rejection"] or row["status"]))
        notice(headline, detail, seen)
        if record.get("wait_left_s") is not None:
            text(600, 118, f"{record['wait_left_s']:4.1f} s left", black if seen else white, 0.5)
        text(735, 447, "Hands clear? SPACE to arm" if seen else "Place ball near centre")
    else:
        text(735, 447, "Offsets in rad  /  " + ("limited" if record.get("limited") else "sent"))
    text(18, 512, "Q / Esc: stop, servos hold their last goal     |     Not a physical E-stop")
    cv2.imshow(TITLE, canvas)
    key = cv2.waitKey(1) & 255
    if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
        raise Stop("Operator stop")
    return key
