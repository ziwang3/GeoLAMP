"""Grid-based flow prior: coarse NS solve, velocity AE and fused geometry encoder."""
from .coarse_ns_solver import build_prior, mask_aware_pool, solve_batch
from .geometry_encoder import GeometryLatentEncoder, clean_config
from .velocity_ae import VelocityAE

__all__ = ["VelocityAE", "GeometryLatentEncoder", "clean_config", "solve_batch",
           "build_prior", "mask_aware_pool"]
