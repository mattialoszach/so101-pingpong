"""Black, white and grey for every window. States differ by words, fill and outline, never by colour."""
BLACK, PANEL, LINE, MUTED, WHITE = 0, 24, 72, 160, 255


def bgr(grey):
    """For OpenCV."""
    return (grey, grey, grey)


def web(grey):
    """For Tk."""
    return f"#{grey:02x}{grey:02x}{grey:02x}"
