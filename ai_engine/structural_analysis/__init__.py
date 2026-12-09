"""Phase 4 Structural Analysis subpackage: edge detection, propagation, and surrounding texture analysis."""
from .edge_detection import EdgeDetectionResult, EdgeDetector
from .edge_propagation import EdgePropagationResult, EdgePropagator, PropagatedSegment
from .texture_analysis import SurroundingTextureAnalyzer, TextureAnalysisResult

__all__ = [
    "EdgeDetectionResult",
    "EdgeDetector",
    "EdgePropagationResult",
    "EdgePropagator",
    "PropagatedSegment",
    "SurroundingTextureAnalyzer",
    "TextureAnalysisResult",
]
