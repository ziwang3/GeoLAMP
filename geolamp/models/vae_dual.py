import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..nn.gino_ae import GINO_Encoder, GINO_Decoder
from ..nn.cnn_ae import CNN_Encoder, CNN_Decoder


class DualEncoderGINO_AE(nn.Module):
    """GINO Autoencoder with dual encoders for uniform and curvature point clouds.

    Two separate GINO encoders map each point distribution to a shared latent grid.
    The grids are element-wise added, compressed through a CNN bottleneck, then
    decoded via a single GINO decoder at all query points.

    Architecture:
        uniform  (N1,2) + (N1,C_in) -> GINO_Encoder_uniform  -> latent_u (b,G,G,proj)
        curvature(N2,2) + (N2,C_in) -> GINO_Encoder_curvature-> latent_c (b,G,G,proj)
                                                                     |  ADD
                                                              combined (b,G,G,proj)
                                                                     | rearrange
                                                              CNN_Encoder (dim=2)
                                                                     |
                                                              z (b, z_ch, G', G')
                                                                     |
                                                              CNN_Decoder (dim=2)
                                                                     | rearrange
                                                              GINO_Decoder
                                                        (query at ALL N1+N2 coords)
                                                                     |
                                                              output (b, N1+N2, C_out)
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        projection_channels=64,
        gno_coord_dim=2,
        gno_coord_embed_dim=None,
        gno_radius=0.05,
        gno_radius_curvature=None,  # separate radius for curvature encoder
        gno_mlp_hidden_layers=None,
        gno_mlp_non_linearity=None,
        gno_transform_type='linear',
        gno_use_torch_scatter=True,
        # CNN parameters
        hidden_channels=64,
        ch_mult=(1, 2, 2, 4),
        num_res_blocks=1,
        attn_resolutions=(16,),
        dropout=0.0,
        z_channels=256,
        double_z=True,
        tanh_out=False,
        # Decoder GNO parameters (can differ from encoder)
        dec_gno_mlp_hidden_layers=None,
        dec_gno_radius=None,
        # Grid
        grid_size=64,
    ):
        super().__init__()

        if gno_mlp_non_linearity is None:
            gno_mlp_non_linearity = F.gelu
        if gno_mlp_hidden_layers is None:
            gno_mlp_hidden_layers = [80, 80, 80]
        if dec_gno_mlp_hidden_layers is None:
            dec_gno_mlp_hidden_layers = [512, 256]
        if dec_gno_radius is None:
            dec_gno_radius = gno_radius
        if gno_radius_curvature is None:
            gno_radius_curvature = gno_radius

        self.projection_channels = projection_channels
        self.grid_size = grid_size
        self.double_z = double_z

        # --- Two separate GINO encoders with independent weights ---
        # CRITICAL: pass list(...) copies because GINO_Encoder.__init__
        # mutates gno_mlp_hidden_layers in-place (.insert / .append).
        self.gino_encoder_uniform = GINO_Encoder(
            in_channels=in_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=gno_radius,
            gno_mlp_hidden_layers=list(gno_mlp_hidden_layers),
            gno_mlp_non_linearity=gno_mlp_non_linearity,
            gno_transform_type=gno_transform_type,
            gno_use_torch_scatter=gno_use_torch_scatter,
            use_open3d=False,  # 2D coords — Open3D requires 3D
        )

        self.gino_encoder_curvature = GINO_Encoder(
            in_channels=in_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=gno_radius_curvature,
            gno_mlp_hidden_layers=list(gno_mlp_hidden_layers),
            gno_mlp_non_linearity=gno_mlp_non_linearity,
            gno_transform_type=gno_transform_type,
            gno_use_torch_scatter=gno_use_torch_scatter,
            use_open3d=False,
        )

        # --- CNN encoder / decoder (dim=2 for 2D spatial grids) ---
        # When double_z=True, CNN_Encoder outputs 2*z_channels (mean + logvar).
        # CNN_Decoder always takes z_channels as input.
        self.cnn_encoder = CNN_Encoder(
            in_channels=projection_channels,
            out_channels=projection_channels,
            hidden_channels=hidden_channels,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
            attn_resolutions=attn_resolutions,
            dropout=dropout,
            resolution=grid_size,
            z_channels=z_channels,
            double_z=double_z,
            tanh_out=tanh_out,
            dim=2,
        )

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
            double_z=False,  # decoder always takes z_channels input
            dim=2,
        )

        # --- GINO decoder ---
        self.gino_decoder = GINO_Decoder(
            out_channels=out_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=dec_gno_radius,
            gno_mlp_hidden_layers=list(dec_gno_mlp_hidden_layers),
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
        """Create a uniform 2D meshgrid on [0,1]^2.  Shape: (1, G, G, 2)."""
        xx = torch.linspace(0, 1, G)
        yy = torch.linspace(0, 1, G)
        xx, yy = torch.meshgrid(xx, yy, indexing='ij')
        return torch.stack([xx, yy], dim=-1).unsqueeze(0)

    def _gino_encode_batch(self, encoder, coords, feats, latent_queries):
        """Run a GINO encoder per sample (GINO_Encoder only handles batch=1)."""
        b = coords.shape[0]
        latents = []
        for i in range(b):
            c_i = coords[i].unsqueeze(0)   # (1, N, 2)
            f_i = feats[i].unsqueeze(0)     # (1, N, C)
            lat_i = encoder(f_i, c_i, latent_queries)  # (1, G, G, proj_ch)
            latents.append(lat_i)
        return torch.cat(latents, dim=0)    # (b, G, G, proj_ch)

    def _gino_decode_batch(self, latent_embed, latent_queries, output_coords):
        """Run GINO decoder per sample (batch=1 constraint).

        GINO_Decoder.integrate_latent uses a 5-D rearrange pattern
        ``'b n1 n2 n3 c -> b (n1 n2 n3) c'``.  For our 2-D grids the
        latent embed is only 4-D ``(b, G, G, c)``, so we insert a dummy
        spatial dimension of size 1 to satisfy the rearrange.
        """
        b = latent_embed.shape[0]
        # (b, G, G, c) -> (b, G, G, 1, c)  and  (1, G, G, 2) -> (1, G, G, 1, 2)
        latent_embed_5d = latent_embed.unsqueeze(-2)
        latent_queries_5d = latent_queries.unsqueeze(-2)

        outputs = []
        for i in range(b):
            embed_i = latent_embed_5d[i].unsqueeze(0)   # (1, G, G, 1, proj_ch)
            coords_i = output_coords[i].unsqueeze(0)    # (1, N, 2)
            out_i = self.gino_decoder(embed_i, latent_queries_5d, coords_i)
            outputs.append(out_i)
        return torch.cat(outputs, dim=0)  # (b, N, out_ch)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @staticmethod
    def reparameterize(mu, logvar):
        """Reparameterization trick: z = mu + std * eps."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode(self, uniform_coords, uniform_feats,
               curvature_coords, curvature_feats):
        """Encode point-cloud fields to latent z.

        Args:
            uniform_coords:   (b, N1, 2)
            uniform_feats:    (b, N1, C_in)
            curvature_coords: (b, N2, 2)
            curvature_feats:  (b, N2, C_in)

        Returns:
            If double_z (VAE mode):
                z:      (b, z_ch, G', G')   — sampled latent
                mu:     (b, z_ch, G', G')
                logvar: (b, z_ch, G', G')
            If not double_z (plain AE mode):
                z:      (b, z_ch, G', G')
                None, None
        """
        latent_u = self._gino_encode_batch(
            self.gino_encoder_uniform, uniform_coords, uniform_feats,
            self.latent_grid,
        )
        latent_c = self._gino_encode_batch(
            self.gino_encoder_curvature, curvature_coords, curvature_feats,
            self.latent_grid,
        )

        # Element-wise add the two latent grids
        combined = latent_u + latent_c  # (b, G, G, proj_ch)

        # (b, G, G, C) -> (b, C, G, G) for CNN
        combined = rearrange(combined, 'b n1 n2 c -> b c n1 n2')

        h = self.cnn_encoder(combined)

        if self.double_z:
            # Split into mean and log-variance along channel dim
            mu, logvar = torch.chunk(h, 2, dim=1)
            # Clamp logvar to prevent exp() overflow under AMP float16
            # (float16 max ~65504, exp(11)~60000 → overflow beyond ~11)
            logvar = logvar.clamp(-30, 20)
            z = self.reparameterize(mu, logvar)
            return z, mu, logvar
        else:
            return h, None, None

    def decode(self, z, output_coords):
        """Decode from latent z to output at query points.

        Args:
            z:             (b, z_ch, G', G')
            output_coords: (b, N, 2)

        Returns:
            output: (b, N, out_ch)
        """
        decoded = self.cnn_decoder(z)  # (b, proj_ch, G, G)
        decoded = rearrange(decoded, 'b c n1 n2 -> b n1 n2 c')  # (b, G, G, proj_ch)

        output = self._gino_decode_batch(decoded, self.latent_grid, output_coords)
        return output

    def forward(self, uniform_coords, uniform_feats,
                curvature_coords, curvature_feats):
        """Full forward pass: dual GINO encode -> CNN bottleneck -> GINO decode.

        Args:
            uniform_coords:   (b, N1, 2)
            uniform_feats:    (b, N1, C_in)
            curvature_coords: (b, N2, 2)
            curvature_feats:  (b, N2, C_in)

        Returns:
            output: (b, N1+N2, out_ch)
            z:      (b, z_ch, G', G')
            mu:     (b, z_ch, G', G') or None
            logvar: (b, z_ch, G', G') or None
        """
        z, mu, logvar = self.encode(uniform_coords, uniform_feats,
                                    curvature_coords, curvature_feats)

        # Decode at ALL output points (uniform + curvature concatenated)
        output_coords = torch.cat([uniform_coords, curvature_coords], dim=1)
        output = self.decode(z, output_coords)

        return output, z, mu, logvar
