# StrikeCount

I built StrikeCount to count my punches in real time using a phone camera. Point a phone at yourself while shadowboxing, hitting a heavy bag or sparring, and it tracks your pose and counts punches as you throw them: total, left and right hand, per fighter, and strikes per minute. Everything runs locally on your own PC.

*Demo GIF coming soon.*

Shadowboxing is the main working mode right now. On a held-out workout that the rules were never tuned on, it reached **95.8 % count accuracy** (6 miscounts in 143 punches; see [Accuracy](#accuracy)). Count accuracy = 1 − miscounts ÷ punches thrown, compared per step. Live processing runs at about 30 FPS on my laptop's integrated GPU. Heavy-bag and sparring modes are built, though both are still experimental.

## Contents

- [What it does](#what-it-does)
- [Accuracy](#accuracy)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Phone camera setup (DroidCam)](#phone-camera-setup-droidcam)
- [Running the app](#running-the-app)
- [Performance on my hardware](#performance-on-my-hardware)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Known limitations](#known-limitations)
- [Licence and credits](#licence-and-credits)

## What it does

| Feature | Status |
|---|---|
| Live phone camera over USB, newest-frame-only capture (no lag build-up) | Done |
| Pose estimation (RTMPose) on the GPU via DirectML, with automatic CPU fallback | Done |
| Desktop window: live video with skeleton overlay, counter panel, camera picker, shortcuts | Done |
| Live performance overlay: inference ms, FPS, latency, GPU or CPU | Done |
| Shadowboxing strike counting (rule-based, per-arm movement analysis) | Done |
| Guided workouts with confirmed true counts | Done |
| Skeleton recording and replay script for testing threshold changes on past sessions | Done |
| Debug view (`D`): live reach, speed and elbow plots with thresholds and reject reasons | Done |
| Evaluation scripts: per-rule ablation and leave-one-session-out check (`ablate.py`, `tune.py --loo`) | Done |
| Frame-exact raw video recording (`F9`) saved beside the skeleton recording | Done |
| Heavy-bag mode (occlusion bridging, elbow backup, impact stop) | Experimental: not tested on a real bag yet |
| Sparring mode: two fighters (A/B), colour-based identity, per-fighter counts, `S` to swap names | Experimental: first live tests only |

## Accuracy

I measure accuracy with guided workouts. The app asks for a specific drill (for example, 20 jabs), and after each step I confirm how many punches I actually threw. A miscount is any punch missed or extra count in that step.

The main result below comes from a held-out workout that the rules were never tuned on (2026-12-01, with gloves, camera on my rear-hand side between hip and chest height at about 2 m, using the "Full punch test" workout):

| Step | Thrown | Counted | Miscounts |
|---|---:|---:|---:|
| Guard work (no punches) | 0 | 0 | 0 |
| Jabs | 20 | 20 | 0 |
| Crosses | 22 | 22 | 0 |
| One-twos | 20 | 20 | 0 |
| Double jabs | 20 | 20 | 0 |
| Left hooks | 15 | 15 | 0 |
| Right uppercuts | 15 | 12 | 3 |
| Body jabs | 10 | 10 | 0 |
| Body crosses | 10 | 9 | 1 |
| Left body hooks | 11 | 10 | 1 |
| Feints (should count 0) | 0 | 1 | 1 |
| **Total** | **143** | | **6 (95.8 % count accuracy)** |

Two steps are missing from this table because I lost count while throwing them: right hooks and left uppercuts. Those also happen to be the app's weakest punches (see [Known limitations](#known-limitations)).

Earlier development sessions, which I did tune the rules on, are naturally a bit optimistic: 145 punches with 11 miscounts (chest height, gloves) and 106 punches with 7 miscounts (hip height, bare hands). Across all three workouts, 182 jabs, crosses and one-twos were counted exactly.

Step-level counts can hide errors that cancel each other out, such as one missed punch plus one false count in the same step. Measuring per-punch precision and recall would need every punch labelled frame by frame.

## How it works

```mermaid
flowchart LR
    A[Phone camera<br/>DroidCam USB] -->|720p · 30 FPS| B[Capture thread<br/>keeps newest frame only]
    B --> C[Person detector<br/>YOLOX, every 15 frames]
    B --> D[RTMPose<br/>17 keypoints]
    C -->|box| D
    D -->|keypoints to next crop| D
    D --> E[Strike detector<br/>per-arm state machine]
    E --> F[Counter panel]
    D --> G[Video + skeleton]
```

1. **Capture.** A background thread reads frames from the camera as fast as they arrive and keeps only the latest one. If processing ever falls behind, old frames get skipped instead of piling up in a queue, so the counter stays live.
2. **Person detection.** YOLOX finds the boxer in the frame. After that first box, the crop follows the previous frame's keypoints with extra padding for an extended arm. YOLOX only runs again every 15 frames, or right away if tracking is lost.
3. **Pose.** [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) runs on that crop and outputs 17 body keypoints (shoulders, elbows, wrists, and so on) with confidence scores.
4. **Punch counting.** Each arm is tracked on its own, one movement at a time. Wrist position is measured relative to its shoulder and scaled by torso length, so walking around does not look like a punch and the same thresholds work at 2 m or 4 m. A One Euro filter smooths out keypoint jitter without lagging behind fast punches. A movement starts when the fist speeds up and ends when it stops, reverses or turns sharply, which separates a dip from an uppercut or a load from a hook. It counts as a punch if it travels far and fast enough, is not heading down, backward or back toward the guard, and either opens the elbow or hits a high enough speed. The rules and thresholds come from replaying recorded sessions; full details are in `src/strikecount/detection/strikes.py`.

### Why these models and this runtime

- **RTMPose (top-down).** Running pose estimation on a tight crop of one person gives noticeably cleaner wrists than single-shot models like YOLO-pose at a similar speed. On COCO, RTMDet-nano + RTMPose-m scores 73.2 AP compared to 63.0 for YOLO26s-pose. It is also Apache-2.0 licensed, which keeps this project MIT.
- **ONNX Runtime with DirectML.** PyTorch has no Windows GPU support for my desktop card (AMD RX 6700, RDNA2). ONNX Runtime with DirectML runs on any DirectX 12 GPU (AMD, Intel or NVIDIA), so the live app loads `.onnx` files directly and never imports PyTorch.
- **Automatic CPU fallback.** If DirectML is missing or fails to start, models fall back to CPU automatically and the on-screen overlay says so.

Note on DirectML: Microsoft has moved DirectML into sustained engineering (still supported, no new features, with future work going to Windows ML on top of the same ONNX Runtime API). All GPU selection lives in `src/strikecount/pose/runtime.py`, so switching later is a contained change.

## Installation

If you are on Windows and want the quick path, double-click `setup.bat` in the project folder. It checks for Python 3.12 (and offers to install it), creates the virtual environment, installs the packages, optionally downloads `adb` for USB phone streaming, and runs the test suite.

To install by hand, you need Windows 10 or 11 (64-bit) and Python 3.12. Every dependency, including the DirectML build of ONNX Runtime, has tested Windows wheels for 3.12.

### 1. Install Python 3.12 (skip if you already have it)

Check what you have:

```powershell
py -3.12 --version
```

If that fails, install it with winget:

```powershell
winget install Python.Python.3.12
```

Or download the 64-bit Windows installer for 3.12.x from [python.org/downloads/windows](https://www.python.org/downloads/windows/). Tick "Add python.exe to PATH" during setup, then open a new terminal.

### 2. Clone the repo and create a virtual environment

```powershell
git clone https://github.com/bkalbaraq/StrikeCount.git
cd StrikeCount
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

If PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 3. Install dependencies

```powershell
pip install -r requirements.txt        # the app
pip install -e .                       # makes the `strikecount` command available
```

For running the tests, install `requirements-dev.txt` instead (it includes everything above).

Make sure only `onnxruntime-directml` is installed, not plain `onnxruntime` alongside it, because they overwrite each other. Check with `pip list | findstr onnxruntime`. If both show up, run `pip uninstall -y onnxruntime onnxruntime-directml` and then `pip install onnxruntime-directml==1.24.4`.

### 4. Download the models

```powershell
python scripts/download_models.py             # the models "auto" can pick: RTMPose-l/m, YOLOX-m/tiny
python scripts/download_models.py --benchmark # optional: every model the benchmark compares
```

These are OpenMMLab's official ONNX exports (Apache-2.0), saved under `models/`. If their server is unreachable, the script falls back to a Hugging Face mirror of the same files.

### 5. Update your GPU driver

DirectML speed depends a lot on the graphics driver. Use the current AMD Software: Adrenalin Edition on AMD cards, or the latest Intel Arc/Iris graphics driver on an Intel laptop.

## Phone camera setup (DroidCam)

I use the free DroidCam app on my phone (OPPO Find X9 Pro), since it has no built-in USB webcam mode.

StrikeCount reads the phone's HTTP stream directly (`http://PHONE:4747/video`), so you do not need the DroidCam PC client or its virtual camera. On my desktop, OpenCV could not open the DroidCam v7 virtual camera at all, while the direct stream worked right away. `start_phone_direct.bat` handles the setup and launches the app:

- **Over USB (recommended):** lowest delay and works without Wi-Fi. The launcher forwards the stream over the cable using Google's `adb` tool, which `setup.bat` can download into `tools\platform-tools\`.
- **Over Wi-Fi:** works on the same network or over your phone's hotspot (useful at a gym). Enter the Wi-Fi IP shown in DroidCam.

On the phone:

1. Install DroidCam (by Dev47Apps) from Google Play.
2. For USB, enable Developer options (Settings > About device > Version > tap "Build number" 7 times), then turn on USB debugging (Settings > Additional settings > Developer options). Exact menu names vary a bit across Android phones.
3. Exclude DroidCam from battery optimisation so the stream stays alive, and leave DroidCam open on its main screen while training.

On the computer:

4. Plug the phone in. The first time, tap Allow on the "Allow USB debugging?" prompt (and tick "Always allow from this computer").
5. Double-click `start_phone_direct.bat`. It checks for a USB phone first, falls back to asking for a Wi-Fi IP, tests the stream and opens StrikeCount.

If a camera will not open, `scripts/camera_check.py --source URL` (or `--camera N` for a regular webcam) tests it on its own.

Camera tips that make a real difference:

- **720p (1280×720) at 30 FPS.** Higher resolutions only add lag since the pose model crops down to 256×192 anyway. Free DroidCam streams 720p with a small watermark, which does not bother counting; DroidCam Pro removes it for cleaner clips.
- **Main rear camera in landscape**, mounted on a tripod or shelf.
- **Bright, even light.** Fast gloves blur in dim rooms, and wrist tracking drops off quickly with motion blur.
- **Placement.** Put the phone roughly 45° to the side of where you punch, at chest height, 2.5 to 4 m away, with your whole body in frame.

To list regular cameras attached to the PC:

```powershell
python -m strikecount --list-cameras
```

External webcams or virtual cameras usually appear after a built-in laptop webcam. You can also switch cameras from the drop-down in the app.

## Running the app

```powershell
python -m strikecount                  # uses camera 0 and config/default.yaml
python -m strikecount --camera 1       # pick the camera index from --list-cameras
python -m strikecount --provider cpu   # force CPU (to compare with the GPU)
python -m strikecount --source clip.mp4  # play a video file as if it were a live camera
```

After `pip install -e .`, you can type `strikecount` instead of `python -m strikecount`.

| Key | Action |
|---|---|
| `Space` | Start / pause the session |
| `R` | Reset counts and timer |
| `1` `2` `3` | Mode: Shadow / Bag / Sparring |
| `S` / click | Sparring: swap fighter names A and B / make the clicked fighter A |
| `F9` | Start / stop saving raw video next to the skeleton recording |
| `M` | Mirror the display (visual only, does not flip left/right hands) |
| `D` | Show / hide debug plots (why each movement did or didn't count) |
| `W` | Start / end the selected guided workout |
| `N` | Workout: finish step (press Enter to confirm planned count, or type actual count + Enter) |
| `U` | Workout: finish step, lost count |
| `P` | Show / hide the performance readout |
| `B` | Show / hide the pose crop box |
| `F11` / `Esc` | Enter / leave full screen |

Punches only count while the session is running, so press `Space` (or click Start) first. If you punch while paused, the window reminds you.

### Guided workouts

Pick a workout in the right panel and press `W` (or click Start). A banner at the bottom shows the current step, such as "Step 3 of 10: Throw 20 crosses":

1. Press `Space` when ready. There is no timer rushing you before or during a step.
2. Throw the punches while watching the live count on the banner.
3. Press `N` when done. Press `Enter` if you threw the planned number, or type the real count and press `Enter` (doing more or fewer reps is fine). Press `U` if you lost count.
4. Rest as long as you want, then press `Space` for the next step.

When the workout ends, the app saves a summary to `data/logs/workout_*.json`. Because each confirmed step count is also written into the skeleton recording, `python scripts/replay.py` can score the detector on that session automatically.

Workouts live as short YAML files in `config/workouts/` (*Full punch test*, *Combos*, *Quick warm-up*, and more). Copy one to write your own: each step sets a `say` prompt, `reps`, and how many `left` and `right` punches happen per rep.

### Reading the debug view (`D`)

Pressing `D` opens three live plots covering the last 6 seconds (blue for left arm, orange for right arm), scaled in torso lengths:

- **Reach:** distance from each fist to its guard (dashed line = `min_reach`).
- **Speed:** wrist speed (dashed line = `min_peak_speed`).
- **Elbow:** elbow angle, where 180° is straight (dashed line = straight-punch threshold).

Green vertical lines mark counted punches; red dashed lines mark rejected movements. The text underneath lists the last four events with the reason any movement was rejected, like `rejected: too short (reach 0.31 < 0.40)`. To adjust a threshold, override it in `config/local.yaml` and restart.

### Replaying a session with different thresholds

Every session automatically saves per-frame skeletons to `data/logs/keypoints_*.npz` along with Start, Pause and Reset markers (raw video is only saved when you toggle `F9`). `scripts/replay.py` runs the detector back over those saved skeletons, so you can test new thresholds on real punches without re-filming the workout:

```powershell
python scripts/replay.py                                  # newest recording, current settings
python scripts/replay.py --set min_reach=0.35 --events    # try a value, list every decision
python scripts/replay.py --expect "0/0 20/0 0/20"         # true L/R per block -> error score
```

Each block is the stretch between two presses of `R`.

### Reading the performance overlay

The top-left box on the video shows live timings:

- **Pose:** whether inference is on `GPU · DirectML (...)` or `CPU`.
- **Pose / Detector ms:** model runtime per frame, including pre- and post-processing.
- **Processing / Camera FPS:** frames processed per second vs. frames coming from the camera. Both should sit near 30.
- **Latency:** time from frame arrival to finished result.
- **Skipped frames:** frames dropped to stay current. An occasional skip is normal; a steadily climbing number means processing is falling behind.

## Performance on my hardware

Measured with `scripts/benchmark.py` (pre- and post-processing included, 200 runs on a 1280×720 frame). At 30 FPS, the per-frame budget is 33 ms.

**Desktop: AMD Ryzen 5 5600 + Radeon RX 6700, Windows, onnxruntime-directml 1.24.4**

| Model | Role | GPU (DirectML) ms | CPU ms |
|---|---|---:|---:|
| RTMPose-s 256×192 | pose | 3.3 | 6.5 |
| RTMPose-m 256×192 | pose | 2.6 | 14.3 |
| **RTMPose-l 256×192** | pose | **3.9** | 27.3 |
| RTMPose-m 384×288 | pose | 12.0 | 31.0 |
| YOLOX-tiny 416 | person detector | 5.6 | 24.0 |
| **YOLOX-m 640** | person detector | **15.4** | 215.5 |
| RTMO-s 640 | multi-person pose | 9.4 | 81.9 |

What I took from these numbers:

- On the GPU, the larger models fit easily. RTMPose-l plus YOLOX-m (running once every 15 frames) averages about 4.9 ms per frame, roughly 15 % of the 33 ms budget.
- On the CPU, that pair takes about 42 ms per frame and misses 30 FPS. With `model: auto`, the CPU fallback switches to RTMPose-m + YOLOX-tiny (about 16 ms).
- Very small models do not gain much on a GPU: RTMPose-s is actually slower than RTMPose-m there because fixed dispatch overhead dominates.
- The 384×288 model is unusually slow under DirectML (12.0 ms vs 3.9 ms for the larger RTMPose-l), so I skip it.

**Laptop: ThinkPad, Intel Core Ultra 7 255H with Intel Arc 140T integrated graphics**

| Model | Role | GPU (DirectML) ms | CPU ms |
|---|---|---:|---:|
| RTMPose-m 256×192 | pose | 6.5 | 97.3 |
| **RTMPose-l 256×192** | pose | **9.4** | 112.6 |
| **YOLOX-tiny 416** | person detector | **10.1** | 156.9 |
| YOLOX-m 640 | person detector | 53.1 | 168.8 |
| RTMO-s 640 | multi-person pose | 32.4 | 134.7 |

On the laptop I run RTMPose-l + YOLOX-tiny, which keeps up with the 30 FPS camera live at about 30 FPS. In sparring mode (two skeletons per frame), that pair averages 22.8 ms per frame.

To run the benchmark on your own machine:

```powershell
python scripts/download_models.py --benchmark
python scripts/benchmark.py              # all downloaded models, GPU and CPU
python scripts/benchmark.py --camera 1   # use a real frame from the phone
```

Results are saved under `data/benchmarks/` as Markdown and CSV.

## Configuration

Every setting lives in [`config/default.yaml`](config/default.yaml) with comments explaining what it does. For local changes, create `config/local.yaml` (git-ignored) and put only the keys you want to override:

```yaml
camera:
  index: 1          # DroidCam
runtime:
  provider: auto    # auto | directml | cpu
pose:
  model: rtmpose-m  # instead of "auto"; see the performance table
```

Command-line flags override both files.

## Project structure

```
StrikeCount/
├─ config/default.yaml        all tunable settings, documented
├─ models/                    downloaded .onnx files (git-ignored)
├─ data/                      recordings, labels, benchmarks (git-ignored)
├─ scripts/
│  ├─ download_models.py      fetch RTMPose / YOLOX / RTMO ONNX files
│  ├─ replay.py               re-run the detector over a recorded session (tuning)
│  ├─ tune.py                 score settings on all recorded workouts, grid search, held-out check
│  ├─ ablate.py               score each rule on its own and left out
│  ├─ camera_check.py         test a camera or stream on its own
│  └─ benchmark.py            ms per frame for each model, GPU vs CPU
├─ src/strikecount/
│  ├─ app.py                  command line entry point
│  ├─ config.py               YAML to typed dataclasses
│  ├─ engine.py               camera -> pose -> strikes loop (no GUI code)
│  ├─ camera/                 capture thread, camera discovery
│  ├─ pose/                   ONNX runtime (DirectML/CPU), YOLOX, RTMPose, RTMO, cropping
│  ├─ detection/              One Euro filter, body-relative arm features, strike state machine
│  ├─ tracking/               sparring: two fighters, colour signatures
│  ├─ session/                clock, tally, strike log, skeleton + video recorders, replay, workouts
│  └─ ui/                     PySide6 window, video view, counter panel, theme
├─ tests/                     pytest suite (tiny fake ONNX models and synthetic boxers)
└─ THIRD_PARTY_LICENSES.md
```

## Tests

```powershell
pip install -r requirements-dev.txt
pytest
```

The test suite uses tiny fake ONNX models with the same input and output shapes as the real ones, so it runs in a few seconds with no downloads. It checks coordinate maths, GPU-to-CPU fallback, the capture thread's skip-to-newest behaviour, the engine and the window. The strike detector is also tested on synthetic boxers (`tests/synth.py`): generated keypoint sequences of jabs, crosses, double jabs, hooks, guard adjustments, feints, slow reaches and steps at different distances from the camera.

## Known limitations

- **One camera, no depth.** Punches thrown straight at the lens barely move across the image, so camera placement matters. Aim for a 45° side angle.
- **Motion blur.** Fast gloves blur in dim lighting and wrist confidence drops. Good lighting helps more than tweaking thresholds.
- **Weakest punches: slow or exaggerated hooks, and slow lead uppercuts.** Pulling a hook back slowly in a wide arc can split into a second counted movement, and slow left uppercuts often get rejected. Dipping before a body cross can also make the move look like a slow reach.
- **Sparring is experimental.** With one camera and two orthodox fighters, one of them always has their back turned to the lens. Their hidden rear hand gets guessed by the pose model and can show up under the wrong hand. Both fighters also need clearly different shirt colours.
- **Bag mode is not tested on a real bag yet.** Its current settings are initial guesses.
- **Thresholds are tuned on one person so far:** me (orthodox, camera on my rear-hand side, roughly 2 to 3 m away). Other boxers, stances, angles and distances need more recordings.
- **Feints that extend the arm** far enough look like short punches and can count. Simple rules cannot tell intent.
- **Camera side matters.** For an orthodox boxer, place the camera on the right (rear-hand) side. From the left side the right arm disappears behind the torso, and guessed keypoints can cause phantom right-hand counts. Facing away from the camera does not work.
- **DroidCam's virtual camera** (client v7) would not open in OpenCV on my desktop. Reading the phone stream directly avoids it: `python -m strikecount --source http://PHONE-IP:4747/video` (or `start_phone_direct.bat`).

## Licence and credits

MIT © 2026 Bader Al-Barraq. See [`LICENSE`](LICENSE).

The pose and detection models are by [OpenMMLab](https://github.com/open-mmlab/mmpose) (Apache-2.0). Pre- and post-processing follows [rtmlib](https://github.com/Tau-J/rtmlib) and MMPose. Full list in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
