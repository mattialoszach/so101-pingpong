"""Generate the PADDLE-1 A4 target. ReportLab is only needed to print a new PDF."""
from pathlib import Path

import cv2
import numpy as np


NAME = "PADDLE-1"
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
SIDE_MM = 26
RADIUS_MM = 73
NECK_MM = 53
CENTERS_MM = {
    17: (-33, 35), 4: (0, 35), 31: (33, 35),
    8: (-46, 0), 42: (46, 0),
    23: (-33, -35), 11: (0, -35), 36: (33, -35),
}


def corners_mm(marker):
    return CENTERS_MM[marker] + SIDE_MM / 2 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])


def print_target(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    path.parent.mkdir(parents=True, exist_ok=True)
    page = Canvas(str(path), pagesize=A4, invariant=True)
    page.setTitle(f"SO-101 / {NAME} - Wrist camera pose")
    page.scale(mm, mm)
    ink, accent = "#162936", "#106B69"

    def label(left, bottom, text, size=9, color=ink, bold=False, center=False):
        page.setFillColor(color)
        page.setFont("Helvetica-Bold" if bold else "Helvetica", size / mm)
        draw = page.drawCentredString if center else page.drawString
        draw(left, bottom, text)

    label(16, 277, "SO-101    /    WRIST CAMERA                                         EXTRINSICS     01", 10, accent, True)
    label(16, 264, "Paddle alignment target", 25, bold=True)
    label(16, 255, "Print A4 at 100% (actual size). Disable Fit and borderless scaling. Check both rules before cutting.", 10)
    page.setStrokeColor(ink)
    page.setLineWidth(0.25)
    for left, bottom, angle in [(55, 243, 0), (18, 112, 90)]:
        page.saveState()
        page.translate(left, bottom)
        page.rotate(angle)
        page.line(0, 0, 100, 0)
        for tick in range(0, 101, 10):
            height = 2 if tick in (0, 100) else 1
            page.line(tick, -height, tick, height)
        label(50, 2.5, "100 mm", 9, center=True)
        page.restoreState()

    page.saveState()
    page.translate(105, 161)
    radius, neck = RADIUS_MM, NECK_MM
    angle = np.degrees(np.arcsin(neck / radius))
    outline = page.beginPath()
    outline.arc(-radius, -radius, radius, radius, -angle, 180 + 2 * angle)
    outline.close()
    page.setLineWidth(0.2)
    page.setStrokeColor("#65747B")
    page.drawPath(outline)
    page.setStrokeColor(accent)
    page.setLineWidth(0.3)
    for sign in (-1, 1):
        page.line(63 * sign, 0, 73 * sign, 0)
        page.line(0, 0, sign * 25, 0)
        page.line(0, 0, 0, sign * 6)
        page.line(0, sign * 13, 0, sign * 17)
    page.circle(0, 0, 2)
    page.line(0, 64, 0, 73)
    page.line(-2, 69, 0, 73)
    page.line(2, 69, 0, 73)
    page.line(0, -51, 0, -53)
    label(0, 57, "TIP   /   +Y", 10, accent, True, True)
    label(21, 2, "+X", 9, accent, True, True)
    label(-21, 2, "-X", 9, accent, True, True)
    label(0, 8, NAME, 8, center=True, bold=True)
    label(0, -11, "HANDLE   /   -Y", 8, center=True, bold=True)
    for marker in CENTERS_MM:
        left, top = corners_mm(marker)[0]
        cells = cv2.aruco.generateImageMarker(DICTIONARY, marker, 6)
        pitch = SIDE_MM / len(cells)
        page.setFillColorRGB(0, 0, 0)
        pattern = page.beginPath()
        for row, column in np.argwhere(cells == 0):
            pattern.rect(left + column * pitch, top - (row + 1) * pitch, pitch, pitch)
        page.drawPath(pattern, fill=1, stroke=0)
    page.restoreState()

    label(105, 102, "HANDLE   /   CAMERA SIDE", 10, accent, True, True)
    page.line(16, 91, 194, 91)
    label(16, 81, "PADDLE-1    /    BLACK FACE UP", 12, accent, True)
    for number, (title, detail) in enumerate([
        ("Check scale", "Both rules must measure 100 mm. Each black marker is 26 mm square."),
        ("Cut the outline", "Keep the sheet flat. Measure total height from rubber to printed surface."),
        ("Register center", "Place the cross 178 mm from the butt on the handle axis. Point +Y to the tip."),
        ("Check alignment", "Match the side ticks to the blade. Keep the arm supported and powered off."),
    ], 1):
        bottom = 81 - number * 12
        label(16, bottom, f"0{number}   {title}", 9, bold=True)
        label(59, bottom, detail, 9)
    label(16, 17, "146 mm nominal width     /     DICT_4X4_50     /     Not the PRINT-1 lens board", 9, accent)
    page.save()


if __name__ == "__main__":
    print_target(Path("output/pdf/so101-paddle-1-a4.pdf"))
