"""COCO-17 keypoint layout used by RTMPose (and by MoveNet, YOLO-pose, ...).

Coordinates throughout the project are image pixels, ``(x, y)``, with the
origin at the top-left corner. "Left" and "right" are the *person's* left and
right, not the left/right side of the picture.
"""

from __future__ import annotations

from enum import IntEnum


class KP(IntEnum):
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


NUM_KEYPOINTS = 17
KEYPOINT_NAMES = [kp.name.lower() for kp in KP]

# Bones to draw, as (from, to) pairs.
SKELETON: list[tuple[int, int]] = [
    (KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER),
    (KP.LEFT_SHOULDER, KP.LEFT_ELBOW),
    (KP.LEFT_ELBOW, KP.LEFT_WRIST),
    (KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW),
    (KP.RIGHT_ELBOW, KP.RIGHT_WRIST),
    (KP.LEFT_SHOULDER, KP.LEFT_HIP),
    (KP.RIGHT_SHOULDER, KP.RIGHT_HIP),
    (KP.LEFT_HIP, KP.RIGHT_HIP),
    (KP.LEFT_HIP, KP.LEFT_KNEE),
    (KP.LEFT_KNEE, KP.LEFT_ANKLE),
    (KP.RIGHT_HIP, KP.RIGHT_KNEE),
    (KP.RIGHT_KNEE, KP.RIGHT_ANKLE),
    (KP.NOSE, KP.LEFT_EYE),
    (KP.NOSE, KP.RIGHT_EYE),
    (KP.LEFT_EYE, KP.LEFT_EAR),
    (KP.RIGHT_EYE, KP.RIGHT_EAR),
]

LEFT_SIDE = {KP.LEFT_EYE, KP.LEFT_EAR, KP.LEFT_SHOULDER, KP.LEFT_ELBOW, KP.LEFT_WRIST,
             KP.LEFT_HIP, KP.LEFT_KNEE, KP.LEFT_ANKLE}
RIGHT_SIDE = {KP.RIGHT_EYE, KP.RIGHT_EAR, KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW, KP.RIGHT_WRIST,
              KP.RIGHT_HIP, KP.RIGHT_KNEE, KP.RIGHT_ANKLE}

# The joints the strike detector cares about most.
ARM_JOINTS = {
    "left": (KP.LEFT_SHOULDER, KP.LEFT_ELBOW, KP.LEFT_WRIST),
    "right": (KP.RIGHT_SHOULDER, KP.RIGHT_ELBOW, KP.RIGHT_WRIST),
}

# Index permutation that swaps left and right keypoints. Used when the image
# is mirrored, and later for left/right "mirror" data augmentation in training.
FLIP_INDEX: list[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
