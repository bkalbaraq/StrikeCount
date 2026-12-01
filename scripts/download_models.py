"""Download the pretrained ONNX models into ./models.

Usage:
    python scripts/download_models.py              # the defaults (rtmpose-m + yolox-tiny)
    python scripts/download_models.py --benchmark  # everything the benchmark compares
    python scripts/download_models.py rtmpose-l    # specific models
    python scripts/download_models.py --list       # show the catalogue

The files are the official ONNX exports published by OpenMMLab (Apache-2.0).
If their server is unreachable, the Hugging Face mirror is tried instead.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import _bootstrap  # noqa: F401  (adds ./src to the import path)
from strikecount.config import MODELS_DIR
from strikecount.pose.models import CATALOGUE, DEFAULT_DOWNLOADS, ModelSpec

BENCHMARK_SET = ["rtmpose-s", "rtmpose-m", "rtmpose-l", "rtmpose-m-384", "yolox-tiny", "yolox-m", "rtmo-s"]


def fetch(url: str, dest: Path) -> None:
    req = Request(url, headers={"User-Agent": "StrikeCount-model-downloader"})
    with urlopen(req, timeout=30) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 16):
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 // total
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB  ({pct}%)", end="", flush=True)
        print()


def extract_onnx(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if m.filename.endswith(".onnx")]
        if not members:
            raise RuntimeError(f"No .onnx file inside {zip_path.name}")
        member = max(members, key=lambda m: m.file_size)  # the network itself (end2end.onnx)
        with zf.open(member) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)


def describe(path: Path) -> str:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins = ", ".join(f"{i.name}{list(i.shape)}" for i in sess.get_inputs())
    outs = ", ".join(f"{o.name}{list(o.shape)}" for o in sess.get_outputs())
    return f"inputs: {ins}\n    outputs: {outs}"


def download(spec: ModelSpec, force: bool = False) -> bool:
    if spec.path.exists() and not force:
        print(f"✓ {spec.name} already downloaded ({spec.path.name})")
        return True
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"↓ {spec.name}: {spec.description}")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "model.zip"
        for url in filter(None, [spec.url, spec.mirror_url]):
            try:
                print(f"    from {url.split('/')[2]}")
                fetch(url, zip_path)
                extract_onnx(zip_path, spec.path)
                break
            except (URLError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
                print(f"    failed: {exc}")
        else:
            print(f"✗ Could not download {spec.name}. See README → 'Models' for manual download steps.")
            return False
    try:
        print(f"    {describe(spec.path)}")
    except Exception as exc:  # noqa: BLE001
        print(f"✗ {spec.name} downloaded but ONNX Runtime can't open it: {exc}")
        spec.path.unlink(missing_ok=True)
        return False
    print(f"✓ saved {spec.path}")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="model names from the catalogue")
    p.add_argument("--benchmark", action="store_true", help="download every model the benchmark compares")
    p.add_argument("--list", action="store_true", help="list the catalogue and exit")
    p.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = p.parse_args()

    if args.list:
        for spec in CATALOGUE.values():
            mark = "✓" if spec.path.exists() else " "
            print(f"{mark} {spec.name:14s} {spec.kind:9s} {spec.description}")
        return 0

    names = args.names or (BENCHMARK_SET if args.benchmark else DEFAULT_DOWNLOADS)
    unknown = [n for n in names if n not in CATALOGUE]
    if unknown:
        print(f"Unknown model(s): {unknown}. Use --list to see the catalogue.")
        return 2
    ok = all([download(CATALOGUE[n], args.force) for n in names])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
