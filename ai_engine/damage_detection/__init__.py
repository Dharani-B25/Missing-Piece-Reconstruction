"""Phase 3 Damage Detection subpackage."""
from .base import BaseDamageDetector, DamageRegion, DamageType, DetectionResult, DetectorKind
from .classical_detector import ClassicalDamageDetector
from .dl_detector import DeepLearningDamageDetector
from .pipeline import DamageDetectionPipeline

__all__ = [
    "BaseDamageDetector",
    "ClassicalDamageDetector",
    "DamageDetectionPipeline",
    "DamageRegion",
    "DamageType",
    "DeepLearningDamageDetector",
    "DetectionResult",
    "DetectorKind",
]
