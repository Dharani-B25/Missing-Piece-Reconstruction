"""Deep-learning-ready damage segmentation detector adapter.

Prepares the Phase 3 architecture for future trained U-Net / SegFormer /
Mask2Former damage segmentation models without faking AI inference when no
weights exist. Uses OpenCV DNN (`cv2.dnn.readNetFromONNX`) when an ONNX
checkpoint is provided in `ai_engine/model_weights/`.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .base import BaseDamageDetector, DamageRegion, DamageType, DetectionResult, DetectorKind

# Expected 6-class channel order for a trained multi-class damage segmentation model:
# 0: background, 1: scratch, 2: tear, 3: hole, 4: missing_section, 5: corruption_artifact
CLASS_ORDER = [
    DamageType.SCRATCH,
    DamageType.TEAR,
    DamageType.HOLE,
    DamageType.MISSING_SECTION,
    DamageType.CORRUPTION_ARTIFACT,
]


class DeepLearningDamageDetector(BaseDamageDetector):
    """ONNX-backed segmentation detector for future trained damage-detection weights."""

    name = "dl_damage_segmentation_onnx"
    detector_kind = DetectorKind.DEEP_LEARNING_MODEL

    def __init__(self, model_path: Optional[str | Path] = None, input_size: int = 512) -> None:
        default_path = Path(__file__).resolve().parent.parent / "model_weights" / "damage_seg.onnx"
        self.model_path = Path(model_path) if model_path else default_path
        self.input_size = input_size
        self._net = None

    def is_available(self) -> bool:
        return self.model_path.exists() and self.model_path.is_file() and self.model_path.suffix.lower() == ".onnx"

    def _load_net(self):
        if self._net is None:
            if not self.is_available():
                raise FileNotFoundError(
                    f"Deep learning damage segmentation weights not found at {self.model_path}"
                )
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
        return self._net

    def detect(
        self,
        image_bgr: np.ndarray,
        alpha_channel: Optional[np.ndarray] = None,
        sensitivity: float = 0.5,
    ) -> DetectionResult:
        t0 = time.perf_counter()
        net = self._load_net()

        h, w = image_bgr.shape[:2]
        total_px = max(1, h * w)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        blob = cv2.dnn.blobFromImage(
            rgb,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0.485, 0.456, 0.406),
            swapRB=False,
            crop=False,
        )
        net.setInput(blob)
        logits = net.forward()  # Expected shape: (1, 6, S, S)
        if logits.ndim != 4 or logits.shape[1] < 2:
            raise ValueError(f"Unexpected DL segmentation output shape: {logits.shape}")

        # Softmax along channel axis
        shifted = logits[0] - np.max(logits[0], axis=0, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)

        prob_threshold = max(0.25, 0.70 - float(np.clip(sensitivity, 0.1, 1.0)) * 0.35)
        foreground_prob = 1.0 - probs[0]
        fg_mask_small = (foreground_prob >= prob_threshold).astype(np.uint8) * 255
        class_map_small = np.argmax(probs[1:], axis=0)  # 0..4 mapped to CLASS_ORDER

        combined_mask = cv2.resize(fg_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        class_map = cv2.resize(class_map_small.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        type_masks: Dict[str, np.ndarray] = {}
        regions: List[DamageRegion] = []
        reg_idx = 1

        for idx, dtype in enumerate(CLASS_ORDER):
            c_mask = ((combined_mask > 0) & (class_map == idx)).astype(np.uint8) * 255
            type_masks[dtype.value] = c_mask
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(c_mask, connectivity=8)
            for label_id in range(1, num_labels):
                area = int(stats[label_id, cv2.CC_STAT_AREA])
                if area < 12:
                    continue
                x = int(stats[label_id, cv2.CC_STAT_LEFT])
                y = int(stats[label_id, cv2.CC_STAT_TOP])
                bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
                regions.append(
                    DamageRegion(
                        region_id=f"dl_reg_{reg_idx:03d}",
                        damage_type=dtype,
                        bbox=(x, y, bw, bh),
                        area_px=area,
                        area_ratio=area / float(total_px),
                        confidence=round(float(np.mean(foreground_prob)), 4),
                        detector_kind=DetectorKind.DEEP_LEARNING_MODEL,
                        description=f"Predicted by ONNX segmentation model ({self.model_path.name}).",
                    )
                )
                reg_idx += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            combined_mask=combined_mask,
            type_masks=type_masks,
            regions=regions,
            detector_kind=DetectorKind.DEEP_LEARNING_MODEL,
            is_ai_model=True,
            algorithm_summary=f"ONNX Deep Learning Segmentation Model ({self.model_path.name}).",
            heuristics_disclaimer="Predicted by a trained neural network segmentation model; manual verification recommended.",
            image_width=w,
            image_height=h,
            processing_ms=round(elapsed_ms, 2),
            alpha_missing_detected=False,
        )
