# Model Weights Directory

Place trained deep learning segmentation checkpoints here for Phase 3+ upgrade, e.g.:
- `damage_seg.onnx` (ONNX U-Net / SegFormer damage segmentation model)
- `damage_seg.pt` (PyTorch state dict or TorchScript module)

When no weights file is present, the Phase 3 pipeline explicitly runs in
`CLASSICAL_CV_HEURISTIC` mode using OpenCV multi-branch image processing and
surfaces `is_ai_model = false` in API responses and the UI.
