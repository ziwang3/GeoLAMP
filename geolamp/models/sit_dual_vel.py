"""
SiT with Dual + Velocity Conditioning: Scalable Interpolant Transformer for latent flow matching.

Operates on 8x8 latent grids (64 channels) from a frozen VAE encoder.
Triple conditioning on (z_{t-1}, z_t, z_vel) via cross-attention over 192 context tokens.
Uses GeGLU MLP for improved expressiveness.

Extension of SiTDual: adds velocity field latent as a third cross-attention context,
providing the model with the known, constant-per-sequence velocity field information.
"""

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention
from ..nn.unet_utils import CrossAttention, FeedForward


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps                                  #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


#################################################################################
#                                 Core SiT Model                                #
#################################################################################

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning,
    cross-attention to conditioning patches, and GeGLU MLP.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True,
                              attn_drop=dropout, proj_drop=dropout, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(hidden_size, mult=int(mlp_ratio), glu=True, dropout=dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        # Cross-attention to conditioning patches
        self.cross_attn = CrossAttention(
            query_dim=hidden_size, context_dim=hidden_size,
            heads=num_heads, dim_head=hidden_size // num_heads,
            dropout=dropout,
        )
        self.norm_cross = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x, c, context=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        # Cross-attention to z_cond patches
        if context is not None:
            x = x + self.cross_attn(self.norm_cross(x), context=context)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SiTDualVel(nn.Module):
    """
    Scalable Interpolant Transformer with dual-frame + velocity conditioning.

    Predicts velocity field v(x_t, t, z_cond_prev, z_cond_curr, z_cond_vel)
    for ODE-based generation.
    64 tokens (patch_size=1 on 8x8 latent), with cross-attention to 192 context tokens
    (64 from z_{t-1} + 64 from z_t + 64 from z_vel).
    """
    def __init__(
        self,
        input_size=8,
        patch_size=1,
        in_channels=64,
        hidden_size=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        use_iter_embed=True,
        dropout=0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels     # predict velocity, same shape
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.cond_embedder_prev = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.cond_embedder_curr = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.cond_embedder_vel = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.use_iter_embed = use_iter_embed
        if use_iter_embed:
            self.iter_embedder = TimestepEmbedder(hidden_size)
        num_patches = self.x_embedder.num_patches
        # Fixed sin-cos embeddings for x and all conditioning patch sets
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        self.pos_embed_cond_prev = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        self.pos_embed_cond_curr = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        self.pos_embed_cond_vel = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        self.pos_embed_cond_prev.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        self.pos_embed_cond_curr.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        self.pos_embed_cond_vel.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize cond_embedder_prev patch_embed:
        w = self.cond_embedder_prev.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_embedder_prev.proj.bias, 0)

        # Initialize cond_embedder_curr patch_embed:
        w = self.cond_embedder_curr.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_embedder_curr.proj.bias, 0)

        # Initialize cond_embedder_vel patch_embed:
        w = self.cond_embedder_vel.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_embedder_vel.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Initialize iteration timestep embedding MLP (if enabled):
        if self.use_iter_embed:
            nn.init.normal_(self.iter_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.iter_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in SiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, C, H, W)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, z_cond_prev, z_cond_curr, z_cond_vel, iter_t=None):
        """
        Forward pass of SiTDualVel.
        x:           (N, C, H, W) noisy latent x_t
        t:           (N,) flow matching timestep in [0, 1]
        z_cond_prev: (N, C, H, W) conditioning latent z_{t-1}
        z_cond_curr: (N, C, H, W) conditioning latent z_t
        z_cond_vel:  (N, C, H, W) velocity field latent (constant per sequence)
        iter_t:      (N,) optional physical iteration timestep index (e.g. 3..60)
        """
        x = self.x_embedder(x) + self.pos_embed                                      # (N, 64, D)
        cond_prev = self.cond_embedder_prev(z_cond_prev) + self.pos_embed_cond_prev   # (N, 64, D)
        cond_curr = self.cond_embedder_curr(z_cond_curr) + self.pos_embed_cond_curr   # (N, 64, D)
        cond_vel = self.cond_embedder_vel(z_cond_vel) + self.pos_embed_cond_vel       # (N, 64, D)
        cond_tokens = torch.cat([cond_prev, cond_curr, cond_vel], dim=1)              # (N, 192, D)

        if self.use_iter_embed and iter_t is not None:
            iter_token = self.iter_embedder(iter_t).unsqueeze(1)                       # (N, 1, D)
            cond_tokens = torch.cat([cond_tokens, iter_token], dim=1)                  # (N, 193, D)

        t = self.t_embedder(t)                                # (N, D)
        c = t  # adaLN uses flow-matching timestep ONLY (conditioning is via cross-attention)
        for block in self.blocks:
            x = block(x, c, context=cond_tokens)              # (N, 64, D)
        x = self.final_layer(x, c)                            # (N, 64, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                                # (N, out_channels, H, W)
        return x


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb
