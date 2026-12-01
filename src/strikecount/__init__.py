"""StrikeCount: a real-time boxing strike counter."""

import os

# Quieten OpenCV's camera-probing warnings ("can't open camera by index"),
# which are expected while we search for cameras. Must be set before cv2 loads.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
# Media Foundation opens cameras much faster with hardware transforms off.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

__version__ = "0.1.0"
