# Third-party licences

StrikeCount's own code is MIT-licensed (see `LICENSE`). It relies on the
following third-party work. None of the model files are stored in this
repository; `scripts/download_models.py` downloads them from their publishers.

## Pretrained models (downloaded, not redistributed)

| Model | Publisher | Licence |
|---|---|---|
| RTMPose (s/m/l, Body7, ONNX export) | OpenMMLab, [MMPose](https://github.com/open-mmlab/mmpose) | Apache-2.0 |
| RTMO (s/m, Body7, ONNX export) | OpenMMLab, [MMPose](https://github.com/open-mmlab/mmpose) | Apache-2.0 |
| YOLOX person detector (tiny/m, Human-Art, ONNX export) | OpenMMLab ([MMPose](https://github.com/open-mmlab/mmpose)/[MMDetection](https://github.com/open-mmlab/mmdetection)); YOLOX architecture by Megvii | Apache-2.0 |

Hugging Face mirror used as a fallback download source: `Tau-J/RTMPose`
(the same OpenMMLab files).

## Adapted code

The pre- and post-processing in `src/strikecount/pose/` (letter-boxing,
YOLOX decoding, top-down affine cropping and SimCC decoding) follows the
reference implementations in [rtmlib](https://github.com/Tau-J/rtmlib)
(Apache-2.0, © Tau-J) and [MMPose](https://github.com/open-mmlab/mmpose)
(Apache-2.0, © OpenMMLab). It was rewritten for this project, not copied
verbatim.

## Python libraries (installed with pip, not bundled)

| Library | Licence |
|---|---|
| ONNX Runtime / onnxruntime-directml | MIT |
| ONNX | Apache-2.0 |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| PySide6 (Qt for Python) | LGPL-3.0 (used as an unmodified, dynamically loaded library) |
| pyqtgraph | MIT |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| PyYAML | MIT |
| pygrabber | MIT |
