"""
Latent-to-full-mesh super-resolution model.

Architecture:
    SiT-predicted latent z (64, 8, 8)
              |
        CNN_Decoder
              |
        (32, 32, 128) decoded grid
              |
        GINO_Decoder -> query at ALL M full-mesh output points
              |
        predicted field (M, 1)

Skips the physical-space round-trip (VAE decode -> re-encode) used by
SuperResolution_GINO, going directly from the predicted latent to
full-mesh output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..nn.gino_ae import GINO_Decoder
from ..nn.cnn_ae import CNN_Decoder


class LatentSuperRes(nn.Module):
    """Decode latent z directly to full-mesh output coordinates.

    Args:
        projection_channels: GINO latent grid channel dimension
        gno_coord_dim: coordinate dimension (2 for 2D)
        gno_coord_embed_dim: Fourier embedding dim for coords (None=off)
        gno_radius: decoder GNO radius
        gno_mlp_hidden_layers: decoder GNO MLP layers
        gno_mlp_non_linearity: activation function for GNO MLPs
        gno_transform_type: 'linear' or 'nonlinear' GNO kernel
        gno_use_torch_scatter: use torch_scatter for aggregation
        out_channels: output feature channels (1 for scalar concentration)
        hidden_channels: CNN base channel width
        ch_mult: CNN channel multipliers per resolution level
        num_res_blocks: ResNet blocks per level
        attn_resolutions: spatial resolutions with attention
        dropout: residual block dropout
        z_channels: bottleneck latent channels
        grid_size: latent grid resolution (G x G)
    """

    def __init__(
        self,
        projection_channels=128,
        gno_coord_dim=2,
        gno_coord_embed_dim=None,
        gno_radius=0.15,
        gno_mlp_hidden_layers=None,
        gno_mlp_non_linearity=None,
        gno_transform_type='linear',
        gno_use_torch_scatter=False,
        out_channels=1,
        # CNN parameters
        hidden_channels=128,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        attn_resolutions=(8, 16),
        dropout=0.0,
        z_channels=64,
        # Grid
        grid_size=32,
    ):
        super().__init__()

        if gno_mlp_non_linearity is None:
            gno_mlp_non_linearity = F.gelu
        if gno_mlp_hidden_layers is None:
            gno_mlp_hidden_layers = [512, 256]

        self.projection_channels = projection_channels
        self.grid_size = grid_size
        self.z_channels = z_channels

        # --- CNN decoder: z -> grid ---
        self.cnn_decoder = CNN_Decoder(
            in_channels=projection_channels,
            out_channels=projection_channels,
            hidden_channels=hidden_channels,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
            attn_resolutions=attn_resolutions,
            dropout=dropout,
            resolution=grid_size,
            z_channels=z_channels,
            double_z=False,
            dim=2,
        )

        # --- GINO decoder: grid -> output points ---
        self.gino_decoder = GINO_Decoder(
            out_channels=out_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=gno_radius,
            gno_mlp_hidden_layers=list(gno_mlp_hidden_layers),
            gno_mlp_non_linearity=gno_mlp_non_linearity,
            gno_transform_type=gno_transform_type,
            gno_use_torch_scatter=gno_use_torch_scatter,
            use_open3d=False,
        )

        # --- Latent grid on [0,1]^2 ---
        latent_queries = self._make_latent_grid(grid_size)
        self.register_buffer('latent_grid', latent_queries)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_latent_grid(G):
        """Create a uniform 2D meshgrid on [0,1]^2. Shape: (1, G, G, 2)."""
        xx = torch.linspace(0, 1, G)
        yy = torch.linspace(0, 1, G)
        xx, yy = torch.meshgrid(xx, yy, indexing='ij')
        return torch.stack([xx, yy], dim=-1).unsqueeze(0)

    def _gino_decode_batch(self, latent_embed, latent_queries, output_coords,
                           masks=None):
        """Run GINO decoder per sample with mask-aware truncation and padding.

        Args:
            latent_embed:   (b, G, G, proj_ch)
            latent_queries: (1, G, G, 2)
            output_coords:  (b, N, 2)
            masks:          (b, N) or None

        Returns:
            output: (b, N, out_ch) — padded with zeros for invalid points
        """
        b = latent_embed.shape[0]
        N = output_coords.shape[1]

        # GINO_Decoder.integrate_latent uses 5D rearrange pattern:
        # 'b n1 n2 n3 c -> b (n1 n2 n3) c'
        # For 2D grids (b, G, G, c), insert dummy dim -> (b, G, G, 1, c)
        latent_embed_5d = latent_embed.unsqueeze(-2)
        latent_queries_5d = latent_queries.unsqueeze(-2)

        outputs = []
        for i in range(b):
            embed_i = latent_embed_5d[i].unsqueeze(0)

            if masks is not None:
                n_valid = int(masks[i].sum().item())
                coords_i = output_coords[i, :n_valid].unsqueeze(0)
            else:
                n_valid = N
                coords_i = output_coords[i].unsqueeze(0)

            out_i = self.gino_decoder(embed_i, latent_queries_5d, coords_i)
            # out_i: (1, n_valid, out_ch)

            if masks is not None and n_valid < N:
                pad = torch.zeros(1, N - n_valid, out_i.shape[-1],
                                  device=out_i.device, dtype=out_i.dtype)
                out_i = torch.cat([out_i, pad], dim=1)

            outputs.append(out_i)
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def forward(self, z, output_coords, output_masks=None):
        """Decode latent z to output at full-mesh query points.

        Args:
            z:             (b, z_ch, H, W) — predicted latent from SiT
            output_coords: (b, M, 2) — full mesh coordinates (normalized)
            output_masks:  (b, M) or None — valid point mask

        Returns:
            output: (b, M, out_ch)
        """
        decoded = self.cnn_decoder(z)  # (b, proj_ch, G, G)
        decoded = rearrange(decoded, 'b c n1 n2 -> b n1 n2 c')

        output = self._gino_decode_batch(
            decoded, self.latent_grid, output_coords, masks=output_masks,
        )
        return output
