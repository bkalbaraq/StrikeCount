"""ONNX Runtime session creation: DirectML GPU first, CPU as the safety net.

How it works
------------
A ``.onnx`` file is a framework-neutral description of a network: the graph
of operations plus the trained weights. ONNX Runtime ("ORT") loads that file
and runs it through an *execution provider* (EP), which is the piece that
talks to the hardware:

* ``DmlExecutionProvider``: DirectML, Microsoft's DirectX 12 machine-learning
  layer. It works on any DX12 GPU, including AMD Radeon (e.g. RX 6700) and
  Intel Arc/Xe. It comes from the ``onnxruntime-directml`` pip package.
* ``CPUExecutionProvider``: always available.

Every model in the project (RTMPose and the YOLOX person detector) is opened
with :func:`create_session`, so the GPU/CPU choice is made in exactly one place.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

log = logging.getLogger(__name__)

DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"


@dataclass
class RuntimeInfo:
    """What a session actually ended up running on (shown in the UI)."""

    provider: str  # "DirectML" or "CPU"
    device_name: str  # e.g. "AMD Radeon RX 6700" or "CPU"
    fell_back: bool = False  # True if we wanted DirectML but got CPU
    reason: str | None = None  # why we fell back, for the UI / logs

    @property
    def label(self) -> str:
        if self.provider == "DirectML":
            return f"GPU · DirectML ({self.device_name})"
        return "CPU" + (" (DirectML unavailable)" if self.fell_back else "")


def installed_ort_packages() -> list[str]:
    """List the onnxruntime pip distributions that are installed.

    ``onnxruntime`` and ``onnxruntime-directml`` both install a Python module
    called ``onnxruntime``. If both are installed they overwrite each other's
    files and you get whichever was installed last, often the CPU-only one.
    """
    from importlib import metadata

    names = []
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower()
        if name.startswith("onnxruntime"):
            names.append(name)
    return sorted(set(names))


def diagnose_directml() -> str | None:
    """Return a human-readable reason DirectML can't be used, or None if it can."""
    if DML in ort.get_available_providers():
        return None
    if sys.platform != "win32":
        return "DirectML only exists on Windows"
    pkgs = installed_ort_packages()
    if "onnxruntime-directml" not in pkgs:
        return "the 'onnxruntime-directml' package is not installed (see README)"
    if "onnxruntime" in pkgs:
        return ("both 'onnxruntime' and 'onnxruntime-directml' are installed and conflict; run: "
                "pip uninstall -y onnxruntime onnxruntime-directml && pip install onnxruntime-directml")
    return "DirectML provider not available in this onnxruntime build"


@lru_cache(maxsize=1)
def gpu_names() -> tuple[str, ...]:
    """Names of the display adapters Windows knows about (best effort, cached)."""
    if sys.platform != "win32":
        return ()
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    skip = ("basic display", "basic render", "remote", "virtual", "parsec", "droidcam")
    return tuple(n.strip() for n in out.splitlines() if n.strip() and not any(s in n.lower() for s in skip))


def _gpu_label(device_id: int) -> str:
    names = gpu_names()
    if len(names) == 1:
        return names[0]
    if 0 <= device_id < len(names):
        # DirectML numbers adapters in DXGI order, which usually but not
        # always matches this list, so we hedge in the label.
        return f"{names[device_id]}?"
    return f"adapter {device_id}"


def symbolic_input_dims(model_path: Path) -> dict[str, int]:
    """Symbolic (free) dimensions in the model's inputs, as {name: axis}.

    For example an exported model may have input shape ``["batch", 3, 256, 192]``,
    which gives ``{"batch": 0}``. DirectML is fastest when every tensor shape
    is known when the session is created, so we pin these dims to fixed values
    (batch = 1, height/width = the model's input size).
    """
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    initializer_names = {init.name for init in model.graph.initializer}
    dims: dict[str, int] = {}
    for inp in model.graph.input:
        if inp.name in initializer_names:
            continue
        for axis, d in enumerate(inp.type.tensor_type.shape.dim):
            if d.dim_param:
                dims.setdefault(d.dim_param, axis)
    return dims


def free_dim_values(free_dims: dict[str, int], input_hw: tuple[int, int] | None) -> dict[str, int]:
    """Choose a fixed value for each free dim: batch -> 1, H/W -> ``input_hw``."""
    values: dict[str, int] = {}
    for name, axis in free_dims.items():
        if axis == 0:
            values[name] = 1
        elif input_hw is not None and axis in (2, 3):  # NCHW layout
            values[name] = input_hw[axis - 2]
    return values


def _dummy_feed(session: ort.InferenceSession, input_hw: tuple[int, int] | None) -> dict[str, np.ndarray]:
    """Zero-filled inputs matching the session's input shapes, for the warm-up run."""
    type_map = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                "tensor(uint8)": np.uint8, "tensor(int32)": np.int32, "tensor(int64)": np.int64}
    feed = {}
    for inp in session.get_inputs():
        shape = []
        for axis, d in enumerate(inp.shape):
            if isinstance(d, int) and d > 0:
                shape.append(d)
            elif input_hw is not None and axis in (2, 3) and len(inp.shape) == 4:
                shape.append(input_hw[axis - 2])
            else:
                shape.append(1)
        feed[inp.name] = np.zeros(shape, dtype=type_map.get(inp.type, np.float32))
    return feed


def _make_options(cpu_threads: int, for_dml: bool, fixed_dims: dict[str, int]) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # errors only; ORT is chatty about harmless fallbacks
    if for_dml:
        # A DirectML failure is caught and explained by create_session (and we
        # fall back to CPU), so don't let ORT also print its raw C++ error,
        # which shows up garbled in PowerShell.
        opts.log_severity_level = 4
        # Required by the DirectML EP: no memory-pattern optimisation and no
        # parallel execution, otherwise session creation fails.
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        for name, value in fixed_dims.items():
            opts.add_free_dimension_override_by_name(name, value)
    elif cpu_threads > 0:
        opts.intra_op_num_threads = cpu_threads
    return opts


def create_session(
    model_path: str | Path,
    provider: str = "auto",
    device_id: int = 0,
    cpu_threads: int = 0,
    warmup: bool = True,
    input_hw: tuple[int, int] | None = None,
) -> tuple[ort.InferenceSession, RuntimeInfo]:
    """Open an ONNX model on DirectML if possible, otherwise on the CPU.

    ``provider`` is "auto", "directml" or "cpu". With "auto" and "directml"
    we try DirectML first and fall back to the CPU if DirectML is missing, if
    the session can't be created, or if the first (warm-up) run fails.

    ``input_hw`` is the (height, width) the model will always be fed. It is
    used to pin free spatial dimensions for DirectML and for the warm-up run.
    """
    model_path = Path(model_path)
    provider = provider.lower()
    if provider not in {"auto", "directml", "cpu"}:
        raise ValueError(f"runtime.provider must be auto, directml or cpu, not {provider!r}")

    fallback_reason: str | None = None
    if provider in {"auto", "directml"}:
        fallback_reason = diagnose_directml()
        if fallback_reason is None:
            try:
                ort.set_default_logger_severity(4)  # see _make_options: we report failures ourselves
                fixed = free_dim_values(symbolic_input_dims(model_path), input_hw)
                opts = _make_options(cpu_threads, for_dml=True, fixed_dims=fixed)
                session = ort.InferenceSession(
                    str(model_path), sess_options=opts,
                    providers=[(DML, {"device_id": str(device_id)}), CPU],
                )
                if session.get_providers()[0] != DML:
                    raise RuntimeError("ONNX Runtime did not activate DirectML for this model")
                if warmup:
                    # The first run compiles GPU shaders and can take a while;
                    # doing it here keeps that pause out of the live loop.
                    session.run(None, _dummy_feed(session, input_hw))
                info = RuntimeInfo("DirectML", _gpu_label(device_id))
                log.info("%s -> %s", model_path.name, info.label)
                return session, info
            except Exception as exc:  # noqa: BLE001 - any DML failure means "use CPU"
                fallback_reason = f"DirectML failed: {short_error(exc)}"
                log.warning("%s: %s; falling back to CPU", model_path.name, fallback_reason)
            finally:
                ort.set_default_logger_severity(3)
        else:
            log.info("DirectML not used: %s", fallback_reason)

    opts = _make_options(cpu_threads, for_dml=False, fixed_dims={})
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=[CPU])
    if warmup:
        session.run(None, _dummy_feed(session, input_hw))
    info = RuntimeInfo("CPU", "CPU", fell_back=provider != "cpu", reason=fallback_reason)
    log.info("%s -> %s", model_path.name, info.label)
    return session, info


def short_error(exc: BaseException) -> str:
    """Shorten an ORT error: drop the C++ file path and addresses, keep the message.

    "[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Exception during initialization:
    E:/_work/.../MLOperatorAuthorImpl.cpp(2853)/...: (caller: ...) Exception(1) tid(1b18)
    80070057 The parameter is incorrect."  ->
    "RUNTIME_EXCEPTION: 80070057 The parameter is incorrect."
    """
    text = " ".join(str(exc).split())
    parts = [p.strip() for p in text.split(" : ")]
    kind = parts[2] if len(parts) > 2 and parts[0].startswith("[ONNXRuntimeError]") else ""
    tail = text.rsplit(")", 1)[-1].strip(" :;") if ")" in text else text
    message = tail if 0 < len(tail) < len(text) else text
    return (f"{kind}: {message}" if kind else message)[:300]


class Timer:
    """Tiny helper: ``with Timer() as t: ...; t.ms`` gives elapsed milliseconds."""

    def __enter__(self) -> Timer:
        self._t0 = time.perf_counter()
        self.ms = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0
