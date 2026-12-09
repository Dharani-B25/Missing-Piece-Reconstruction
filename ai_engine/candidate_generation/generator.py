"""Phase 6 — Multi-Candidate Reconstruction Generator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ai_engine.inpainting import (
    generate_diffusion_candidates,
    generative_configured,
    inpaint_multiscale_texture,
    inpaint_navier_stokes,
    inpaint_structure_guided,
    inpaint_telea,
)
from ai_engine.structural_analysis import EdgePropagator, SurroundingTextureAnalyzer


@dataclass
class GeneratedCandidate:
    index: int
    method: str
    explanation: str
    parameters: Dict[str, object]
    image_bgr: np.ndarray
    is_generative_ai: bool


class CandidateGenerator:
    """Produces multiple distinct restoration candidates with transparent method metadata."""

    def __init__(self) -> None:
        self.propagator = EdgePropagator()
        self.texture_analyzer = SurroundingTextureAnalyzer()

    def generate(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        count: int = 3,
        prompt: str = "",
        use_structural_guidance: bool = True,
        min_canny: float = 50.0,
        max_canny: float = 150.0,
        blur_kernel_size: int = 5,
    ) -> tuple[List[GeneratedCandidate], dict]:
        n = max(1, min(4, int(count)))
        binary_mask = ((mask > 127).astype(np.uint8)) * 255
        if not np.any(binary_mask):
            raise ValueError("Damage mask cannot be empty")

        prop_res = self.propagator.propagate(
            image_bgr=image_bgr,
            mask=binary_mask,
            min_threshold=min_canny,
            max_threshold=max_canny,
            blur_kernel_size=blur_kernel_size,
        )
        tex_res = self.texture_analyzer.analyze(image_bgr=image_bgr, mask=binary_mask)

        structural_context = {
            "edge_propagation": prop_res.to_dict(),
            "texture_analysis": tex_res.to_dict(),
            "propagated_edges_map": prop_res.propagated_edges_map,
            "structure_overlay_rgba": prop_res.overlay_rgba,
        }

        candidates: List[GeneratedCandidate] = []

        # Optional generative Stable Diffusion path when explicitly configured & installed
        if generative_configured():
            try:
                hint = (
                    f"Surrounding texture is {tex_res.texture_complexity} with dominant edge orientation "
                    f"{tex_res.dominant_orientation_deg:.0f} deg."
                    if use_structural_guidance
                    else None
                )
                sd_outputs = generate_diffusion_candidates(
                    image_bgr=image_bgr,
                    mask=binary_mask,
                    prompt=prompt,
                    count=n,
                    structural_hint=hint,
                )
                for idx, out in enumerate(sd_outputs, start=1):
                    candidates.append(
                        GeneratedCandidate(
                            index=idx,
                            method="Stable Diffusion Inpainting",
                            explanation=(
                                f"Candidate {idx}: Diffusion-based generative inpainting conditioned on surrounding "
                                f"context and prompt"
                                + (" with structural orientation hint." if hint else ".")
                            ),
                            parameters={
                                "prompt": prompt or "default restoration prompt",
                                "structural_hint_used": bool(hint),
                                "seed_variant": idx,
                            },
                            image_bgr=out,
                            is_generative_ai=True,
                        )
                    )
                return candidates, structural_context
            except ImportError:
                # Fall through cleanly to classical/structure-guided fallbacks if AI deps absent
                pass

        # Classical + Structure-Guided Candidate Portfolio (no weight downloads required)
        builders = [
            (
                "OpenCV Telea",
                "Fast Marching Method (Telea, radius=3px): propagates nearby boundary intensities inward smoothly.",
                {"radius": 3, "algorithm": "INPAINT_TELEA"},
                lambda: inpaint_telea(image_bgr, binary_mask, radius=3),
            ),
            (
                "Structure-Guided Edge-Propagated",
                (
                    f"Uses {len(prop_res.propagated_segments)} propagated edge/line segment(s) across the mask "
                    f"to anchor structural boundaries before region completion."
                    if use_structural_guidance
                    else "Structure-guided multi-pass Telea completion (radius=5px)."
                ),
                {
                    "radius": 5,
                    "propagated_segments": len(prop_res.propagated_segments),
                    "use_structural_guidance": use_structural_guidance,
                },
                lambda: inpaint_structure_guided(
                    image_bgr,
                    binary_mask,
                    prop_res.propagated_edges_map if use_structural_guidance else np.zeros_like(binary_mask),
                    radius=5,
                ),
            ),
            (
                "OpenCV Navier-Stokes",
                "Navier-Stokes fluid-dynamics PDE (radius=5px): continues isophote lines from intact surroundings.",
                {"radius": 5, "algorithm": "INPAINT_NS"},
                lambda: inpaint_navier_stokes(image_bgr, binary_mask, radius=5),
            ),
            (
                "Multi-Scale Texture-Blended",
                (
                    f"Coarse-to-fine pyramid completion with surrounding {tex_res.texture_complexity} "
                    f"grain matching (Laplacian var={tex_res.laplacian_variance:.1f})."
                ),
                {
                    "radius": 5,
                    "texture_complexity": tex_res.texture_complexity,
                    "laplacian_variance": round(tex_res.laplacian_variance, 2),
                },
                lambda: inpaint_multiscale_texture(image_bgr, binary_mask, radius=5),
            ),
        ]

        for idx, (method, explanation, params, fn) in enumerate(builders[:n], start=1):
            candidates.append(
                GeneratedCandidate(
                    index=idx,
                    method=method,
                    explanation=explanation,
                    parameters=params,
                    image_bgr=fn(),
                    is_generative_ai=False,
                )
            )

        return candidates, structural_context
