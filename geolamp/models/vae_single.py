"""
Single-Encoder GINO VAE for randomly-sampled point clouds.

Unlike DualEncoderGINO_AE which uses two separate encoders for "uniform"
and "curvature" point sets, this model uses ONE GINO encoder that takes
all N points (typically 4096) at once. Appropriate for random sampling
where there is no meaningful distinction between point subsets.

Architecture:
    all_points (N, 2) + (N, C_in) -> GINO_Encoder -> latent (b, G, G, proj)
                                                          | rearrange
                                                    CNN_Encoder (dim=2)
                                                          |
                                                    z (b, z_ch, G', G')
                                                          |
                                                    CNN_Decoder (dim=2)
                                                          | rearrange
                                                    GINO_Decoder
                                               (query at all N coords)
                                                          |
                                                    output (b, N, C_out)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..nn.gino_ae import GINO_Encoder, GINO_Decoder
from ..nn.cnn_ae import CNN_Encoder, CNN_Decoder


class SingleEncoderGINO_AE(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        projection_channels=128,
        gno_coord_dim=2,
        gno_coord_embed_dim=None,
        gno_radius=0.15,
        gno_mlp_hidden_layers=None,
        gno_mlp_non_linearity=None,
        gno_transform_type='linear',
        gno_use_torch_scatter=False,
        # CNN parameters
        hidden_channels=128,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        attn_resolutions=(8, 16),
        dropout=0.0,
        z_channels=64,
        double_z=True,
        tanh_out=False,
        # Decoder GNO parameters
        dec_gno_mlp_hidden_layers=None,
        dec_gno_radius=None,
        # Grid
        grid_size=32,
    ):
        super().__init__()

        if gno_mlp_non_linearity is None:
            gno_mlp_non_linearity = F.gelu
        if gno_mlp_hidden_layers is None:
            gno_mlp_hidden_layers = [120, 120, 120]
        if dec_gno_mlp_hidden_layers is None:
            dec_gno_mlp_hidden_layers = [512, 256]
        if dec_gno_radius is None:
            dec_gno_radius = gno_radius

        self.projection_channels = projection_channels
        self.grid_size = grid_size
        self.double_z = double_z

        # --- Single GINO encoder ---
        self.gino_encoder = GINO_Encoder(
            in_channels=in_channels,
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

        # --- CNN encoder / decoder ---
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
            double_z=False,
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

    @staticmethod
    def _make_latent_grid(G):
        xx = torch.linspace(0, 1, G)
        yy = torch.linspace(0, 1, G)
        xx, yy = torch.meshgrid(xx, yy, indexing='ij')
        return torch.stack([xx, yy], dim=-1).unsqueeze(0)

    def _gino_encode_batch(self, encoder, coords, feats, latent_queries):
        b = coords.shape[0]
        latents = []
        for i in range(b):
            c_i = coords[i].unsqueeze(0)
            f_i = feats[i].unsqueeze(0)
            lat_i = encoder(f_i, c_i, latent_queries)
            latents.append(lat_i)
        return torch.cat(latents, dim=0)

    def _gino_decode_batch(self, latent_embed, latent_queries, output_coords):
        b = latent_embed.shape[0]
        latent_embed_5d = latent_embed.unsqueeze(-2)
        latent_queries_5d = latent_queries.unsqueeze(-2)

        outputs = []
        for i in range(b):
            embed_i = latent_embed_5d[i].unsqueeze(0)
            coords_i = output_coords[i].unsqueeze(0)
            out_i = self.gino_decoder(embed_i, latent_queries_5d, coords_i)
            outputs.append(out_i)
        return torch.cat(outputs, dim=0)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode(self, coords, feats):
        """Encode point-cloud fields to latent z.

        Args:
            coords: (b, N, 2)
            feats:  (b, N, C_in)

        Returns:
            If double_z: z, mu, logvar
            Else:        z, None, None
        """
        latent = self._gino_encode_batch(
            self.gino_encoder, coords, feats, self.latent_grid,
        )
        latent = rearrange(latent, 'b n1 n2 c -> b c n1 n2')
        h = self.cnn_encoder(latent)

        if self.double_z:
            mu, logvar = torch.chunk(h, 2, dim=1)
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
        decoded = self.cnn_decoder(z)
        decoded = rearrange(decoded, 'b c n1 n2 -> b n1 n2 c')
        return self._gino_decode_batch(decoded, self.latent_grid, output_coords)

    def forward(self, coords, feats):
        """Full forward pass.

        Args:
            coords: (b, N, 2)
            feats:  (b, N, C_in)

        Returns:
            output: (b, N, out_ch)
            z, mu, logvar
        """
        z, mu, logvar = self.encode(coords, feats)
        output = self.decode(z, coords)
        return output, z, mu, logvar
