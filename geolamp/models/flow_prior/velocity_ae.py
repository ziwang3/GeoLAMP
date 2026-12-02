"""Deterministic dual-encoder GINO autoencoder for steady velocity fields.

The velocity AE defines the latent space of the steady velocity field that
conditions the transport rollout. It maps the two point sets of a sample
(uniform + curvature-refined, each ``(N, 2)`` coords with ``(N, 2)`` z-scored
velocity) to a deterministic ``(z_channels, G', G')`` latent and decodes it at
arbitrary query points:

    uniform   coords/vel -> GINO encoder (gino_uniform)   -> (B, G, G, P) --+
                                                                            | sum
    curvature coords/vel -> GINO encoder (gino_curvature) -> (B, G, G, P) --+
                                                                            |
                         CNN encoder (double_z=False) -> z (B, z_ch, G', G')
                         CNN decoder                  -> (B, P, G, G)
                         GINO decoder at the query points -> (B, N_q, out_ch)

It is structurally the plain-AE mode of
:class:`geolamp.models.vae_dual.DualEncoderGINO_AE` (no reparameterization),
with the module names of the released velocity checkpoints and one
architectural quirk that those checkpoints carry (see ``__init__``).

Only ``decode`` is used downstream: the geometry encoder predicts ``z`` from
geometry alone, and for the direct geometry->velocity track the decoder half is
trained jointly with it while the encoder half stays at random init.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ...nn.cnn_ae import CNN_Decoder, CNN_Encoder
from ...nn.gino_ae import GINO_Decoder, GINO_Encoder

# Architecture of the released velocity AEs (reacflow and heat).
VELOCITY_AE_CONFIG = dict(
    in_channels=2, out_channels=2, projection_channels=128, gno_coord_dim=2,
    gno_coord_embed_dim=32, gno_radius=0.15, gno_mlp_hidden_layers=[80, 80, 80],
    gno_transform_type="linear", gno_use_torch_scatter=False, hidden_channels=128,
    ch_mult=(1, 2, 4), num_res_blocks=2, attn_resolutions=(8, 16), dropout=0.1,
    z_channels=64, tanh_out=False, dec_gno_mlp_hidden_layers=[512, 256],
    dec_gno_radius=0.15, dec_gno_transform_type="linear", grid_size=32,
)

# Module prefixes of the encoder half (unused when only ``decode`` is called).
ENCODER_MODULES = ("gino_uniform", "gino_curvature", "cnn_encoder")
# Module prefixes needed by ``decode``.
DECODER_MODULES = ("cnn_decoder", "gino_decoder", "latent_grid")


class VelocityAE(nn.Module):
    """Dual-encoder GINO autoencoder with a deterministic CNN bottleneck.

    Args mirror :class:`DualEncoderGINO_AE`; ``dec_gno_transform_type``
    defaults to ``gno_transform_type`` and ``dec_gno_radius`` to ``gno_radius``.
    The saved ``vel_ae_config.pt`` dicts are valid keyword sets.
    """

    def __init__(
        self,
        in_channels=2,
        out_channels=2,
        projection_channels=128,
        gno_coord_dim=2,
        gno_coord_embed_dim=32,
        gno_radius=0.15,
        gno_mlp_hidden_layers=None,
        gno_mlp_non_linearity=None,
        gno_transform_type="linear",
        gno_use_torch_scatter=False,
        hidden_channels=128,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        attn_resolutions=(8, 16),
        dropout=0.1,
        z_channels=64,
        tanh_out=False,
        dec_gno_mlp_hidden_layers=None,
        dec_gno_radius=None,
        dec_gno_transform_type=None,
        grid_size=32,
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
        if dec_gno_transform_type is None:
            dec_gno_transform_type = gno_transform_type

        self.grid_size = grid_size
        self.z_channels = z_channels

        enc_kwargs = dict(
            in_channels=in_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=gno_radius,
            gno_mlp_non_linearity=gno_mlp_non_linearity,
            gno_transform_type=gno_transform_type,
            gno_use_torch_scatter=gno_use_torch_scatter,
            use_open3d=False,  # 2-D coordinates
        )
        # GINO_Encoder completes its hidden-layer list IN PLACE to
        # [kernel_in, *hidden, projection]. The released checkpoints were
        # trained with that completed list handed on to the curvature encoder,
        # so its kernel MLP is wrapped twice:
        #   uniform   : [k_in, 80, 80, 80, P]          (4 linear layers)
        #   curvature : [k_in, k_in, 80, 80, 80, P, P] (6 linear layers)
        # This is reproduced explicitly so those checkpoints load strictly.
        uniform_layers = list(gno_mlp_hidden_layers)
        self.gino_uniform = GINO_Encoder(gno_mlp_hidden_layers=uniform_layers, **enc_kwargs)
        self.gino_curvature = GINO_Encoder(gno_mlp_hidden_layers=list(uniform_layers),
                                           **enc_kwargs)

        cnn_kwargs = dict(
            in_channels=projection_channels,
            out_channels=projection_channels,
            hidden_channels=hidden_channels,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
            attn_resolutions=attn_resolutions,
            dropout=dropout,
            resolution=grid_size,
            z_channels=z_channels,
            double_z=False,  # deterministic latent
            dim=2,
        )
        self.cnn_encoder = CNN_Encoder(tanh_out=tanh_out, **cnn_kwargs)
        self.cnn_decoder = CNN_Decoder(**cnn_kwargs)

        self.gino_decoder = GINO_Decoder(
            out_channels=out_channels,
            projection_channels=projection_channels,
            gno_coord_dim=gno_coord_dim,
            gno_coord_embed_dim=gno_coord_embed_dim,
            gno_radius=dec_gno_radius,
            gno_mlp_hidden_layers=list(dec_gno_mlp_hidden_layers),
            gno_mlp_non_linearity=gno_mlp_non_linearity,
            gno_transform_type=dec_gno_transform_type,
            gno_use_torch_scatter=gno_use_torch_scatter,
            use_open3d=False,
        )

        self.register_buffer("latent_grid", self._make_latent_grid(grid_size))

    @staticmethod
    def _make_latent_grid(G):
        """Uniform ``(1, G, G, 2)`` grid on ``[0, 1]^2`` ('ij' indexing: axis 0 = x)."""
        xx, yy = torch.meshgrid(torch.linspace(0, 1, G), torch.linspace(0, 1, G), indexing="ij")
        return torch.stack([xx, yy], dim=-1).unsqueeze(0)

    def _gino_encode_batch(self, encoder, coords, feats):
        """Per-sample GINO encode (the encoder handles batch size 1) -> (B, G, G, P)."""
        return torch.cat([encoder(feats[i].unsqueeze(0), coords[i].unsqueeze(0), self.latent_grid)
                          for i in range(coords.shape[0])], dim=0)

    def _gino_decode_batch(self, latent_embed, output_coords):
        """Per-sample GINO decode of a (B, G, G, P) grid at (B, N, 2) query points."""
        embed_5d = latent_embed.unsqueeze(-2)          # (B, G, G, 1, P)
        grid_5d = self.latent_grid.unsqueeze(-2)       # (1, G, G, 1, 2)
        return torch.cat([self.gino_decoder(embed_5d[i].unsqueeze(0), grid_5d,
                                            output_coords[i].unsqueeze(0))
                          for i in range(latent_embed.shape[0])], dim=0)

    def encode(self, uniform_coords, uniform_vel, curvature_coords, curvature_vel):
        """Point-cloud velocity -> latent ``z`` of shape (B, z_channels, G', G')."""
        grid = (self._gino_encode_batch(self.gino_uniform, uniform_coords, uniform_vel)
                + self._gino_encode_batch(self.gino_curvature, curvature_coords, curvature_vel))
        return self.cnn_encoder(rearrange(grid, "b n1 n2 c -> b c n1 n2"))

    def decode(self, z, output_coords):
        """Latent ``z`` (B, z_channels, G', G') -> velocity at (B, N, 2) query points."""
        grid = rearrange(self.cnn_decoder(z), "b c n1 n2 -> b n1 n2 c")
        return self._gino_decode_batch(grid, output_coords)

    def forward(self, uniform_coords, uniform_vel, curvature_coords, curvature_vel):
        """Reconstruct velocity at all uniform + curvature points -> (pred, z)."""
        z = self.encode(uniform_coords, uniform_vel, curvature_coords, curvature_vel)
        pred = self.decode(z, torch.cat([uniform_coords, curvature_coords], dim=1))
        return pred, z
