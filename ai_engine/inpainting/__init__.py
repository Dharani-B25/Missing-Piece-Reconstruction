"""Phase 5 Inpainting methods (OpenCV classical fallbacks, structure-guided, optional Stable Diffusion)."""
from .classical import inpaint_multiscale_texture, inpaint_navier_stokes, inpaint_telea
from .generative import generate_diffusion_candidates, generative_configured
from .structure_guided import inpaint_structure_guided

__all__ = [
    "generate_diffusion_candidates",
    "generative_configured",
    "inpaint_multiscale_texture",
    "inpaint_navier_stokes",
    "inpaint_structure_guided",
    "inpaint_telea",
]
