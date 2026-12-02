"""GeoLAMP-S: single-step latent flow-matching transformer.

The previous two latent states (and, for reactive flow / heat convection, the
velocity latent) are patchified and used as cross-attention context to predict
the next latent state.

  * :class:`SiTDualVel`: with velocity context (reactive flow, heat convection).
  * :class:`SiTDual`: without velocity context (elasticity).
"""
from .sit_dual import SiTDual
from .sit_dual_vel import SiTDualVel


def build_geolamp_s(use_vel: bool, **config):
    """Construct GeoLAMP-S from a saved ``sit_config.pt``-style dict."""
    return (SiTDualVel if use_vel else SiTDual)(**config)
