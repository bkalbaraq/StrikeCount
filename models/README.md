# models/

Downloaded and exported `.onnx` files go here. They are git-ignored.

```powershell
python scripts/download_models.py          # rtmpose-l/m + yolox-m/tiny (what "auto" uses)
python scripts/download_models.py --list   # everything in the catalogue
```

**Manual download** (if the script can't reach either server): download the `.zip` for the
model you want from the links in `src/strikecount/pose/models.py`, open it, and save the
`end2end.onnx` inside as `models/<model-name>.onnx` (for example `models/rtmpose-m.onnx`).
