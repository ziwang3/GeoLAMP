"""
SiTMultiStepVel: Multi-step Masked Self-Attention Flow Matching with Velocity Conditioning.

Extension of SiTMultiStep: adds velocity field latent as cross-attention context,
providing the model with the known, constant-per-sequence velocity field information.

Takes M previous timesteps as conditions alongside M noise vectors,
predicting M velocity fields simultaneously through a single self-attention
stream with a custom block-structured mask. Velocity context is injected
via cross-attention in each transformer block (static, not subject to
causal masking or adaLN modulation).

Token layout (interleaved, same as SiTMultiStep):
  [cond_1(64), noise_1(64), cond_2(64), noise_2(64), ..., cond_M(64), noise_M(64)]

Attention mask rules (group-level, unchanged):
  - cond_i attends to cond_1..cond_i (causal among conditions)
  - noise_i attends to cond_1..cond_i + noise_i (conditions + own spatial group)
  - No token attends to noise_j (j != i). No condition attends to any noise.

Cross-attention: all tokens attend to 64 velocity context tokens (static per forward pass).

Transport compatibility: stacks M targets along channel dim (B, M*C, H, W).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed
from ..nn.unet_utils import CrossAttention, FeedForward


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps                                  #
#################################################################################

class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""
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
        return self.mlp(t_freq)


#################################################################################
#                   Masked Self-Attention                                        #
#################################################################################

class MaskedSelfAttention(nn.Module):
    """Multi-head self-attention with a pre-computed float mask.

    Uses F.scaled_dot_product_attention for efficiency.
    Mask format: (1, 1, T, T) where 0.0 = attend, -inf = block.
    """
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # q, k, v: (B, num_heads, T, head_dim)

        # Cast mask to query dtype for AMP compatibility
        if attn_mask is not None:
            attn_mask = attn_mask.to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


#################################################################################
#                   Transformer Block with Masked Attention + Cross-Attention    #
#################################################################################

class MaskedSiTBlockVel(nn.Module):
    """Transformer block with masked self-attention, cross-attention to velocity
    context, adaLN-Zero, and GeGLU MLP.

    Self-attention uses the block-structured causal mask for condition/noise tokens.
    Cross-attention injects static velocity context (not modulated by diffusion timestep).
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MaskedSelfAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(hidden_size, mult=int(mlp_ratio), glu=True, dropout=dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        # Cross-attention to velocity context tokens
        self.cross_attn = CrossAttention(
            query_dim=hidden_size, context_dim=hidden_size,
            heads=num_heads, dim_head=hidden_size // num_heads,
            dropout=dropout,
        )
        self.norm_cross = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x, c, attn_mask=None, context=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn_dropout(self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), attn_mask=attn_mask))
        # Cross-attention to velocity context (static, not adaLN-modulated)
        if context is not None:
            x = x + self.cross_attn(self.norm_cross(x), context=context)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


#################################################################################
#                   Final Layer                                                  #
#################################################################################

class FinalLayer(nn.Module):
    """Final layer: adaLN + LayerNorm + Linear(hidden_size -> patch_size^2 * C)."""
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


#################################################################################
#                   SiTMultiStepVel Model                                        #
#################################################################################

class SiTMultiStepVel(nn.Module):
    """
    Multi-step Scalable Interpolant Transformer with masked self-attention
    and velocity cross-attention conditioning.

    Predicts M velocity fields simultaneously from M condition frames + M noise inputs,
    with additional cross-attention to velocity field latent context tokens.
    Transport compatibility: input/output shape (B, M*C, H, W).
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
        num_steps=8,
        dropout=0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_steps = num_steps
        self.input_size = input_size
        self.hidden_size = hidden_size

        num_patches = (input_size // patch_size) ** 2  # 64 for 8x8 with patch_size=1

        # Patch embedders: separate for conditions and noise
        self.cond_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.noise_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)

        # Velocity embedder: produces 64 context tokens for cross-attention
        self.vel_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)

        # Timestep embedders
        self.t_embedder = TimestepEmbedder(hidden_size)      # flow matching t (for adaLN)
        self.phys_t_embedder = TimestepEmbedder(hidden_size)  # physical timestep (for positional encoding)

        # Spatial positional embedding: frozen 2D sin-cos, shared across all groups
        self.pos_embed_spatial = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size), requires_grad=False
        )

        # Velocity positional embedding: frozen 2D sin-cos for velocity context tokens
        self.pos_embed_vel = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size), requires_grad=False
        )

        # Type embeddings: condition vs noise
        self.type_embed_cond = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.type_embed_noise = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Transformer blocks with cross-attention for velocity
        self.blocks = nn.ModuleList([
            MaskedSiTBlockVel(hidden_size, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])

        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        # Build and register attention mask (unchanged from SiTMultiStep)
        self._register_attention_mask(num_steps, num_patches)

        self.initialize_weights()

    def _register_attention_mask(self, M, P):
        """Build block-structured attention mask.

        Token layout: [c1(P), n1(P), c2(P), n2(P), ..., cM(P), nM(P)]
        Total tokens: T = 2 * M * P

        Rules:
          - cond_i attends to cond_1..cond_i
          - noise_i attends to cond_1..cond_i + noise_i
          - No token attends to noise_j (j != i)
        """
        T = 2 * M * P
        # Start with all blocked
        mask = torch.full((T, T), float('-inf'))

        for i in range(M):
            c_start = 2 * i * P       # start of cond_i block
            c_end = c_start + P        # end of cond_i block
            n_start = c_end            # start of noise_i block
            n_end = n_start + P        # end of noise_i block

            # cond_i attends to cond_1..cond_i
            for j in range(i + 1):
                cj_start = 2 * j * P
                cj_end = cj_start + P
                mask[c_start:c_end, cj_start:cj_end] = 0.0

            # noise_i attends to cond_1..cond_i
            for j in range(i + 1):
                cj_start = 2 * j * P
                cj_end = cj_start + P
                mask[n_start:n_end, cj_start:cj_end] = 0.0

            # noise_i attends to noise_i (own spatial group)
            mask[n_start:n_end, n_start:n_end] = 0.0

        # Reshape for multi-head broadcasting: (1, 1, T, T)
        self.register_buffer('attn_mask', mask.unsqueeze(0).unsqueeze(0))

    def initialize_weights(self):
        # Xavier init for all Linear layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize spatial positional embedding (frozen 2D sin-cos)
        grid_size = self.input_size // self.patch_size
        pos_embed = get_2d_sincos_pos_embed(self.hidden_size, grid_size)
        self.pos_embed_spatial.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize velocity positional embedding (same sin-cos)
        self.pos_embed_vel.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize PatchEmbed projections like nn.Linear
        for embedder in [self.cond_embedder, self.noise_embedder, self.vel_embedder]:
            w = embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(embedder.proj.bias, 0)

        # Initialize timestep embedding MLPs
        for emb in [self.t_embedder, self.phys_t_embedder]:
            nn.init.normal_(emb.mlp[0].weight, std=0.02)
            nn.init.normal_(emb.mlp[2].weight, std=0.02)

        # Initialize type embeddings
        nn.init.normal_(self.type_embed_cond, std=0.02)
        nn.init.normal_(self.type_embed_noise, std=0.02)

        # adaLN-Zero: zero-init modulation layers in all blocks
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-init final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """x: (N, T, patch_size**2 * C) -> (N, C, H, W)"""
        c = self.out_channels
        p = self.patch_size
        h = w = self.input_size // p
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, xt, t, z_cond, phys_timesteps, z_cond_vel=None):
        """
        Forward pass of SiTMultiStepVel.

        Args:
            xt:              (B, M*C, H, W) -- stacked noisy latents
            t:               (B,) -- flow matching time in [0, 1]
            z_cond:          (B, M, C, H, W) -- M condition frames
            phys_timesteps:  (B, M) -- physical timestep indices
            z_cond_vel:      (B, C, H, W) -- velocity field latent (constant per sequence)

        Returns:
            (B, M*C, H, W) -- stacked velocity predictions
        """
        B = xt.shape[0]
        M = self.num_steps
        C = self.in_channels
        P = (self.input_size // self.patch_size) ** 2  # 64

        # Reshape stacked noisy latents: (B, M*C, H, W) -> (B, M, C, H, W)
        xt_split = xt.reshape(B, M, C, self.input_size, self.input_size)

        # Compute physical timestep embeddings: (B, M, D)
        phys_emb = self.phys_t_embedder(phys_timesteps.reshape(-1))  # (B*M, D)
        phys_emb = phys_emb.reshape(B, M, self.hidden_size)          # (B, M, D)

        # Build interleaved token sequence
        token_groups = []
        for k in range(M):
            # Embed condition_k: (B, P, D)
            cond_k = self.cond_embedder(z_cond[:, k]) + self.pos_embed_spatial
            cond_k = cond_k + phys_emb[:, k:k+1, :] + self.type_embed_cond
            token_groups.append(cond_k)

            # Embed noise_k: (B, P, D)
            noise_k = self.noise_embedder(xt_split[:, k]) + self.pos_embed_spatial
            noise_k = noise_k + phys_emb[:, k:k+1, :] + self.type_embed_noise
            token_groups.append(noise_k)

        # Concatenate: (B, 2*M*P, D)
        x = torch.cat(token_groups, dim=1)

        # Flow matching timestep for adaLN
        c = self.t_embedder(t)  # (B, D)

        # Embed velocity into 64 context tokens (done once, static across blocks)
        vel_context = None
        if z_cond_vel is not None:
            vel_context = self.vel_embedder(z_cond_vel) + self.pos_embed_vel  # (B, P, D)

        # Transformer blocks with masked self-attention + velocity cross-attention
        for block in self.blocks:
            x = block(x, c, attn_mask=self.attn_mask, context=vel_context)

        # Final layer (applied to all tokens)
        x = self.final_layer(x, c)  # (B, 2*M*P, patch_size^2 * C)

        # Extract noise-position tokens only (every other group of P tokens)
        noise_tokens = []
        for k in range(M):
            n_start = (2 * k + 1) * P
            n_end = n_start + P
            noise_tokens.append(x[:, n_start:n_end, :])  # (B, P, patch_size^2 * C)

        # Stack and unpatchify each
        outputs = []
        for k in range(M):
            out_k = self.unpatchify(noise_tokens[k])  # (B, C, H, W)
            outputs.append(out_k)

        # Stack along channel dim: (B, M*C, H, W)
        return torch.cat(outputs, dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                   #
#################################################################################

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)
