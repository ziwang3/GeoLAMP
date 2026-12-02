"""Autoregressive latent rollouts with GeoLAMP-S and GeoLAMP-B.

All latents are normalized with the per-element latent mean/std of the training
split, shaped ``(C, H, W) = (64, 8, 8)``. Decode the outputs with
:meth:`geolamp.models.DualEncoderGINO_AE.decode` (training points) or
:class:`geolamp.models.LatentSuperRes` (any mesh points).
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch

from .transport import Sampler, create_transport


def make_sampler(sampling_method: str = "euler", num_steps: int = 50,
                 atol: float = 1e-6, rtol: float = 1e-3) -> Callable:
    """Flow-matching ODE sampler (linear path, velocity prediction), as in the paper."""
    transport = create_transport(path_type="Linear", prediction="velocity")
    return Sampler(transport).sample_ode(sampling_method=sampling_method, num_steps=num_steps,
                                         atol=atol, rtol=rtol)


@torch.no_grad()
def rollout_geolamp_s(model, sample_fn, z_prev: torch.Tensor, z_curr: torch.Tensor, num_steps: int,
                      first_target: int = 3, z_vel: Optional[torch.Tensor] = None) -> torch.Tensor:
    """One-frame-per-call rollout of GeoLAMP-S.

    Args:
        z_prev, z_curr: (B, C, H, W) the two most recent latents.
        first_target: frame index of the first predicted frame (the model's ``iter_t``).
        z_vel: (B, C, H, W) velocity latent for :class:`SiTDualVel`, ``None`` for :class:`SiTDual`.

    Returns:
        (B, num_steps, C, H, W) predicted frames ``first_target .. first_target + num_steps - 1``.
    """
    extra = {} if z_vel is None else {"z_cond_vel": z_vel}
    preds = []
    for t in range(num_steps):
        iter_t = torch.full((z_curr.shape[0],), first_target + t, dtype=torch.long,
                            device=z_curr.device)
        x0 = torch.randn_like(z_curr)
        z_next = sample_fn(x0, model, z_cond_prev=z_prev, z_cond_curr=z_curr,
                           iter_t=iter_t, **extra)[-1]
        preds.append(z_next)
        z_prev, z_curr = z_curr, z_next
    return torch.stack(preds, dim=1)


def commit_schedule(num_steps: int, num_transitions: int, shift: int,
                    final_step_shift_one: bool = False) -> List[Tuple[int, int]]:
    """List of ``(first_target_frame, n_commit)`` per sampler call.

    With ``final_step_shift_one`` the call that would reach the last frame commits
    one frame less, and one extra call commits only the last frame.
    """
    schedule, target = [], num_steps + 1
    while target <= num_transitions:
        remaining = num_transitions - target + 1
        n_commit = min(shift, remaining)
        if final_step_shift_one and remaining > 1 and target + n_commit - 1 >= num_transitions:
            n_commit = remaining - 1
        schedule.append((target, n_commit))
        target += n_commit
    return schedule


@torch.no_grad()
def rollout_geolamp_b(model, sample_fn, cond_window: torch.Tensor, num_transitions: int,
                      shift: Optional[int] = None, z_vel: Optional[torch.Tensor] = None,
                      noise_fn: Optional[Callable[[int, Tuple[int, ...]], torch.Tensor]] = None,
                      final_step_shift_one: bool = False) -> torch.Tensor:
    """Block-wise rollout of GeoLAMP-B.

    Each sampler call generates the next ``M`` frames and commits the first ``shift``
    of them (``shift = M`` by default: non-overlapping blocks).

    Args:
        cond_window: (B, M, C, H, W) initial window (frames 1..M).
        num_transitions: index of the last frame to generate.
        z_vel: (B, C, H, W) velocity latent for :class:`SiTMultiStepVelBlock`, else ``None``.
        noise_fn: ``noise_fn(first_target_frame, shape) -> x0``; default ``torch.randn``.

    Returns:
        (B, num_transitions - M, C, H, W) predicted frames M+1..num_transitions.
    """
    b, m, c, h, w = cond_window.shape
    shift = m if shift is None else shift
    device = cond_window.device
    extra = {} if z_vel is None else {"z_cond_vel": z_vel}
    preds = torch.empty((b, num_transitions - m, c, h, w), dtype=cond_window.dtype, device=device)
    for target, n_commit in commit_schedule(m, num_transitions, shift, final_step_shift_one):
        shape = (b, m * c, h, w)
        x0 = noise_fn(target, shape) if noise_fn is not None else torch.randn(shape, device=device)
        phys_start = target - m
        phys_times = torch.arange(phys_start, phys_start + m, dtype=torch.float32,
                                  device=device).unsqueeze(0).expand(b, -1)
        z_pred = sample_fn(x0, model, z_cond=cond_window, phys_timesteps=phys_times, **extra)[-1]
        z_pred = z_pred.reshape(b, m, c, h, w)
        committed = z_pred[:, :n_commit]
        col = target - (m + 1)
        preds[:, col:col + n_commit] = committed
        cond_window = torch.cat([cond_window[:, n_commit:], committed], dim=1)
    return preds
