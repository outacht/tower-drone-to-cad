"""Lines of the tower structure, traced from the photo: mast, legs and antenna poles."""
import numpy as np
from PIL import Image

TRACE_WIDTH = 1600  # the photo is reduced to this width before tracing
FRAGMENT = 14  # shortest fragment used, in pixels of the reduced photo
SHORTEST = 80  # shortest line drawn, once the fragments are joined
LONGEST_GAP = 70  # between two fragments of one line
SIDEWAYS = 3.0  # largest offset between two fragments of one line
MAX_FRAGMENTS = 1500
UPRIGHT = 0.94  # smallest cosine of the angle with the vertical, about 20 degrees
MAX_LINES = 600

Line = tuple[float, float, float, float]


def join(fragments: np.ndarray) -> list[np.ndarray]:
    """Join fragments that continue each other. Each row is x1, y1, x2, y2 with y1 < y2, longest first."""
    lines = []
    free = np.ones(len(fragments), bool)
    for index in range(len(fragments)):
        if not free[index]:
            continue
        line, free[index] = fragments[index].copy(), False
        used = line[3] - line[1]
        while True:
            slope = (line[2] - line[0]) / (line[3] - line[1])
            offsets = [np.abs(fragments[:, k] - line[0] - slope * (fragments[:, k + 1] - line[1])) for k in (0, 2)]
            gap = np.maximum(fragments[:, 1] - line[3], line[1] - fragments[:, 3])
            near = np.flatnonzero(free & (gap <= LONGEST_GAP) & (np.maximum(*offsets) <= SIDEWAYS))
            if not len(near):
                break
            for other in fragments[near]:
                used += max(0.0, other[3] - max(other[1], line[3])) + max(0.0, min(other[3], line[1]) - other[1])
                if other[1] < line[1]:
                    line[:2] = other[:2]
                if other[3] > line[3]:
                    line[2:] = other[2:]
            free[near] = False
        if line[3] - line[1] >= SHORTEST and used >= 0.45 * (line[3] - line[1]):
            lines.append(line)
    return lines


def trace_structure(image: Image.Image, boxes) -> tuple[Line, ...]:
    """Upright straight lines between the outermost pieces, as (x1, y1, x2, y2) in pixels of the photo.

    Roads, roofs and the horizon are mostly slanted or level, so they are left out, and so are level parts of the tower."""
    if not boxes:
        return ()
    import cv2

    ratio = min(1.0, TRACE_WIDTH / image.width)
    small = image.convert("L").resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.BOX)
    found = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(np.asarray(small), (0, 0), 1))[0]
    if found is None:
        return ()
    lines = found.reshape(-1, 4).astype(float)
    lines[lines[:, 1] > lines[:, 3]] = lines[lines[:, 1] > lines[:, 3]][:, [2, 3, 0, 1]]
    across, along = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    length = np.hypot(across, along)
    x, y = (lines[:, 0] + lines[:, 2]) / 2, (lines[:, 1] + lines[:, 3]) / 2
    keep = (length >= FRAGMENT) & (along >= UPRIGHT * length)
    keep &= (x >= min(box.xyxy[0] for box in boxes) * ratio) & (x <= max(box.xyxy[2] for box in boxes) * ratio)
    for box in boxes:  # the piece itself is already drawn
        left, top, right, bottom = (value * ratio for value in box.xyxy)
        keep &= ~((x >= left) & (x <= right) & (y >= top) & (y <= bottom))
    chosen = np.flatnonzero(keep)
    chosen = chosen[np.argsort(-length[chosen])][:MAX_FRAGMENTS]
    return tuple(tuple((line / ratio).tolist()) for line in join(lines[chosen])[:MAX_LINES])
