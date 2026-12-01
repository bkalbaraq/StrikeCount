"""Box helpers for following a person from frame to frame.

Running the person detector on every frame is wasteful when there is one
boxer who doesn't teleport. Instead, after the first detection we build the
next frame's crop from the *keypoints* we just found, with extra room
around them (an arm can extend a long way between two frames during a jab).
This is the same idea as MoveNet's "smart cropping".
"""

from __future__ import annotations

import numpy as np

MIN_POINTS_FOR_BOX = 4


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def box_from_keypoints(
    keypoints: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    margin: float,
    margin_horizontal: float,
    frame_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Tight box around confident keypoints, enlarged by the given margins.

    ``margin`` is added on every side as a fraction of the box size;
    ``margin_horizontal`` is added on the left and right on top of that,
    because punches extend sideways in the picture. Returns None when too few
    keypoints are visible to trust the box.
    """
    visible = scores >= threshold
    if int(visible.sum()) < MIN_POINTS_FOR_BOX:
        return None
    pts = keypoints[visible]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    w, h = x2 - x1, y2 - y1
    # Keypoints sit inside the body (no top of head, no gloves), and a person
    # seen side-on is very narrow, so base the margins on the larger side.
    size = max(w, h, 1.0)
    x1 -= size * (margin + margin_horizontal)
    x2 += size * (margin + margin_horizontal)
    y1 -= size * margin
    y2 += size * margin
    fh, fw = frame_shape[:2]
    box = np.array([max(0.0, x1), max(0.0, y1), min(fw - 1.0, x2), min(fh - 1.0, y2)], dtype=np.float32)
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        return None
    return box


def pick_person(boxes: np.ndarray, scores: np.ndarray, frame_shape: tuple[int, ...],
                previous: np.ndarray | None = None) -> int | None:
    """Choose which detected person to follow in single-person modes.

    If we were already following someone, prefer the box that overlaps them
    most. Otherwise prefer a big, confident box near the centre of the frame
    (the boxer, not someone walking past in the background).
    """
    if len(boxes) == 0:
        return None
    if previous is not None:
        overlaps = [iou(b, previous) for b in boxes]
        best = int(np.argmax(overlaps))
        if overlaps[best] > 0.1:
            return best
    fh, fw = frame_shape[:2]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / float(fw * fh)
    centrality = 1.0 - np.abs(cx / fw - 0.5)  # 1 in the middle, 0.5 at the edges
    return int(np.argmax(scores * np.sqrt(area) * centrality))
