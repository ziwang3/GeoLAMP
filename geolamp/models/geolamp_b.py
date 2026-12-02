"""GeoLAMP-B: block-wise latent flow-matching transformer.

Each conditioning frame and each noisy target frame is patchified into a spatial
token group. With ``M`` conditioning frames and ``M`` target frames, the
context-to-target ("shift") mask lets

  * condition group ``i`` attend to the condition prefix that is still causal for
    the earliest target that can see it, and
  * target group ``i`` attend to condition frames ``1..min(M, shift + i)`` and to
    its own noisy tokens only (never to other target groups).

So a single flow-matching vector-field evaluation covers all ``M`` future latent
frames in parallel. ``target_shift = M`` (the default) is the non-overlapping
block setting used in the paper; ``target_shift = 1`` recovers the original
next-step causal mask.

Two variants share this mask:

  * :class:`SiTMultiStepVelBlock`: with a velocity-latent context (reactive flow,
    heat convection).
  * :class:`SiTMultiStepBlock`: without velocity context (elasticity).

Class and attribute names are kept identical to the training code so released
checkpoints load with ``strict=True``.
"""

import torch

from .sit_multi import SiTMultiStep as _BaseSiTMultiStep
from .sit_multi_vel import SiTMultiStepVel as _BaseSiTMultiStepVel


def build_shift_attention_mask(m_steps: int, num_patches: int, target_shift: int) -> torch.Tensor:
    """Additive attention mask of shape ``(2*M*P, 2*M*P)``; 0 = attend, -inf = blocked.

    The token layout is ``[cond_1, noise_1, cond_2, noise_2, ..., cond_M, noise_M]``,
    with each group holding ``num_patches`` tokens.
    """
    total_tokens = 2 * m_steps * num_patches
    mask = torch.full((total_tokens, total_tokens), float("-inf"))

    for i in range(m_steps):
        cond_start = 2 * i * num_patches
        cond_end = cond_start + num_patches
        noise_start = cond_end
        noise_end = noise_start + num_patches

        # Condition tokens only aggregate condition frames that are still safe
        # for the earliest output token that can access them.
        cond_prefix = min(m_steps, max(target_shift, i + 1))
        for j in range(cond_prefix):
            s = 2 * j * num_patches
            mask[cond_start:cond_end, s:s + num_patches] = 0.0

        # Output token i sees every condition frame whose physical time is
        # strictly earlier than its own target time.
        noise_prefix = min(m_steps, target_shift + i)
        for j in range(noise_prefix):
            s = 2 * j * num_patches
            mask[noise_start:noise_end, s:s + num_patches] = 0.0

        mask[noise_start:noise_end, noise_start:noise_end] = 0.0

    return mask


class _ShiftMaskMixin:
    def _init_shift(self, target_shift, num_steps):
        self.target_shift = int(num_steps if target_shift is None else target_shift)
        if self.target_shift < 1:
            raise ValueError(f"target_shift must be >= 1, got {self.target_shift}")

    def _register_attention_mask(self, m_steps, num_patches):
        mask = build_shift_attention_mask(m_steps, num_patches, self.target_shift)
        self.register_buffer("attn_mask", mask.unsqueeze(0).unsqueeze(0))


class SiTMultiStepVelBlock(_ShiftMaskMixin, _BaseSiTMultiStepVel):
    """GeoLAMP-B with velocity-latent conditioning."""

    def __init__(self, *args, target_shift=None, num_steps=8, **kwargs):
        self._init_shift(target_shift, num_steps)
        super().__init__(*args, num_steps=num_steps, **kwargs)


class SiTMultiStepBlock(_ShiftMaskMixin, _BaseSiTMultiStep):
    """GeoLAMP-B without velocity conditioning (elasticity)."""

    def __init__(self, *args, target_shift=None, num_steps=8, **kwargs):
        self._init_shift(target_shift, num_steps)
        super().__init__(*args, num_steps=num_steps, **kwargs)


def build_geolamp_b(use_vel: bool, **config):
    """Construct GeoLAMP-B from a saved ``sit_multi_block_config.pt``-style dict."""
    cls = SiTMultiStepVelBlock if use_vel else SiTMultiStepBlock
    return cls(**config)
