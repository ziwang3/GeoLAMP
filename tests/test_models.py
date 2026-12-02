"""CPU unit tests for the GeoLAMP models and rollouts. No data or checkpoints needed."""
import numpy as np
import pytest
import torch

from geolamp.data.point_selection import select_global_local
from geolamp.models import (SiTDual, SiTDualVel, SiTMultiStepBlock, SiTMultiStepVelBlock)
from geolamp.models.geolamp_b import build_shift_attention_mask

TINY = dict(input_size=4, patch_size=1, in_channels=8, hidden_size=32, depth=2, num_heads=2)


def _legacy_causal_mask(M, P):
    """Mask of the original next-step model (``SiTMultiStep._register_attention_mask``)."""
    T = 2 * M * P
    mask = torch.full((T, T), float("-inf"))
    for i in range(M):
        c0, n0 = 2 * i * P, 2 * i * P + P
        for j in range(i + 1):
            mask[c0:c0 + P, 2 * j * P:2 * j * P + P] = 0.0
            mask[n0:n0 + P, 2 * j * P:2 * j * P + P] = 0.0
        mask[n0:n0 + P, n0:n0 + P] = 0.0
    return mask


@pytest.mark.parametrize("M,P", [(4, 3), (8, 2)])
def test_shift1_recovers_legacy_causal_mask(M, P):
    assert torch.equal(build_shift_attention_mask(M, P, target_shift=1), _legacy_causal_mask(M, P))


def test_block_mask_properties():
    M, P = 8, 2
    allowed = build_shift_attention_mask(M, P, target_shift=M) == 0
    for i in range(M):
        noise_i = slice((2 * i + 1) * P, (2 * i + 2) * P)
        for j in range(M):
            cond_j = slice(2 * j * P, 2 * j * P + P)
            noise_j = slice((2 * j + 1) * P, (2 * j + 2) * P)
            # Every target group sees every conditioning group ...
            assert allowed[noise_i, cond_j].all()
            # ... and its own tokens, but never another target group.
            assert allowed[noise_i, noise_j].all() == (i == j)


@pytest.mark.parametrize("cls,use_vel", [(SiTMultiStepVelBlock, True), (SiTMultiStepBlock, False)])
def test_geolamp_b_forward_shape(cls, use_vel):
    M, B, C, H = 3, 2, TINY["in_channels"], TINY["input_size"]
    model = cls(**TINY, num_steps=M).eval()
    xt = torch.randn(B, M * C, H, H)
    t = torch.rand(B)
    z_cond = torch.randn(B, M, C, H, H)
    phys = torch.arange(M).repeat(B, 1).float()
    kwargs = {"z_cond_vel": torch.randn(B, C, H, H)} if use_vel else {}
    out = model(xt, t, z_cond, phys, **kwargs)
    assert out.shape == xt.shape


@pytest.mark.parametrize("cls,use_vel", [(SiTDualVel, True), (SiTDual, False)])
def test_geolamp_s_forward_shape(cls, use_vel):
    B, C, H = 2, TINY["in_channels"], TINY["input_size"]
    model = cls(**TINY).eval()
    x = torch.randn(B, C, H, H)
    args = [x, torch.rand(B), torch.randn_like(x), torch.randn_like(x)]
    if use_vel:
        args.append(torch.randn_like(x))
    out = model(*args, iter_t=torch.zeros(B))
    assert out.shape == x.shape


def test_point_selection_disjoint_and_sized():
    rng = np.random.default_rng(0)
    pts = rng.random((600, 2))
    np.random.seed(42)
    fps, cbs = select_global_local(pts, M=128, k=10)
    assert len(fps) == 128 and len(cbs) == 128
    assert len(set(fps.tolist()) & set(cbs.tolist())) == 0
    assert len(set(fps.tolist())) == 128


def test_rollouts_shapes():
    from geolamp.sampling import commit_schedule, make_sampler, rollout_geolamp_b, rollout_geolamp_s

    assert commit_schedule(8, 20, 8) == [(9, 8), (17, 4)]
    B, C, H = 2, TINY["in_channels"], TINY["input_size"]
    sample_fn = make_sampler(num_steps=2)

    b_model = SiTMultiStepBlock(**TINY, num_steps=3).eval()
    out = rollout_geolamp_b(b_model, sample_fn, torch.randn(B, 3, C, H, H), num_transitions=8)
    assert out.shape == (B, 5, C, H, H)

    s_model = SiTDual(**TINY).eval()
    x = torch.randn(B, C, H, H)
    assert rollout_geolamp_s(s_model, sample_fn, x, x, num_steps=3).shape == (B, 3, C, H, H)
