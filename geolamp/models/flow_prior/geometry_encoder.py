"""Fused geometry encoder: geometry (+ coarse flow prior) -> steady velocity latent.

The encoder sees only geometry, so it is usable at deployment, and predicts the
``(z_channels, 8, 8)`` latent of the steady velocity field:

    uniform   coords + wall-distance channels -> GINO (nonlinear kernel) --+ sum
    curvature coords + wall-distance channels -> GINO (nonlinear kernel) --+
                                                    (B, G, G, P) grid features
    log(1 + neighbour count) of each point set     (B, G, G, 2)  density
    coarse NS prior, already mask-aware pooled     (B, G, G, C)  prior
                 concat -> 1x1 conv "fuse" -> (B, P, G, G) -> CNN encoder -> z

Design notes:

* Per-point features are the wall-distance aperture channels
  ``[s, s^2, log s, 1/s]`` (see :func:`geolamp.data.flow_prior_data.sdf_channels`).
  With ``transform_type='nonlinear'`` they enter the kernel MLP jointly with the
  relative position, instead of only scaling its output.
* The GNO's mean reduction removes point density, the most direct occupancy
  cue; the density channels restore it.
* The prior (built by :func:`geolamp.models.flow_prior.coarse_ns_solver.build_prior`
  and pooled to the latent grid with fluid-cell-only averaging) carries the
  GLOBAL connectivity that local geometry features cannot: two points with the
  same local aperture can sit on the percolating backbone or in a dead end.

``radii`` may hold several GNO radii (one encoder pair per radius, features
concatenated); the released models use a single radius 0.15.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ...nn.cnn_ae import CNN_Encoder
from ...nn.gino_ae import GINO_Encoder
from ...nn.neighbor_search import NeighborSearch

# Keys of archived configs that belonged to prior-fusion variants not used by
# the released models. They are accepted by :func:`clean_config` only at their
# inert values (prior_fusion='concat', fuse_group_norm=False).
_LEGACY_INERT_KEYS = ("prior_pool", "prior_enc_channels", "prior_vel_channels",
                      "prior_xattn_hidden", "prior_xattn_res_blocks", "prior_xattn_token_dim",
                      "prior_xattn_heads", "prior_xattn_dim_head", "prior_xattn_mask")


def clean_config(cfg):
    """Strip inert legacy keys from an archived ``*_config.pt`` dict."""
    cfg = dict(cfg)
    fusion = cfg.pop("prior_fusion", "concat")
    if fusion != "concat":
        raise ValueError(f"only prior_fusion='concat' is supported, got {fusion!r}")
    if cfg.pop("fuse_group_norm", False):
        raise ValueError("fuse_group_norm=True is not supported")
    for k in _LEGACY_INERT_KEYS:
        cfg.pop(k, None)
    return cfg


class GeometryLatentEncoder(nn.Module):
    """Geometry (+ prior) -> (B, z_channels, G / 2^(len(ch_mult)-1), ...) latent.

    Args:
        in_channels: per-point feature channels (4 wall-distance channels).
        radii: GNO radii; one (uniform, curvature) encoder pair per radius.
        transform_type: GNO kernel type ('nonlinear' for the released models).
        use_density: append per-grid-node log(1 + neighbour count) channels.
        prior_channels: channels of the pooled coarse prior concatenated before
            ``fuse`` (0 disables the prior).
        remaining: CNN encoder settings, matching the velocity AE's encoder.
    """

    def __init__(
        self,
        in_channels=4,
        projection_channels=128,
        gno_coord_dim=2,
        gno_coord_embed_dim=32,
        radii=(0.15,),
        gno_mlp_hidden_layers=None,
        gno_mlp_non_linearity=None,
        transform_type="nonlinear",
        gno_use_torch_scatter=False,
        use_density=True,
        hidden_channels=128,
        ch_mult=(1, 2, 4),
        num_res_blocks=2,
        attn_resolutions=(8, 16),
        dropout=0.1,
        z_channels=64,
        tanh_out=False,
        grid_size=32,
        prior_channels=0,
    ):
        super().__init__()
        if gno_mlp_non_linearity is None:
            gno_mlp_non_linearity = F.gelu
        if gno_mlp_hidden_layers is None:
            gno_mlp_hidden_layers = [80, 80, 80]

        self.radii = tuple(radii)
        self.use_density = use_density
        self.prior_channels = prior_channels
        self.grid_size = grid_size
        self.z_channels = z_channels

        def make_gino(radius):
            return GINO_Encoder(
                in_channels=in_channels,
                projection_channels=projection_channels,
                gno_coord_dim=gno_coord_dim,
                gno_coord_embed_dim=gno_coord_embed_dim,
                gno_radius=radius,
                gno_mlp_hidden_layers=list(gno_mlp_hidden_layers),
                gno_mlp_non_linearity=gno_mlp_non_linearity,
                gno_transform_type=transform_type,
                gno_use_torch_scatter=gno_use_torch_scatter,
                use_open3d=False,
            )

        self.gino_uniform = nn.ModuleList([make_gino(r) for r in self.radii])
        self.gino_curvature = nn.ModuleList([make_gino(r) for r in self.radii])

        fused_in = projection_channels * len(self.radii) + prior_channels
        if use_density:
            fused_in += 2 * len(self.radii)
        self.fuse = nn.Conv2d(fused_in, projection_channels, kernel_size=1)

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
            double_z=False,
            tanh_out=tanh_out,
            dim=2,
        )
        if use_density:
            self.nb_search = NeighborSearch(use_open3d=False)
        self.register_buffer("latent_grid", self._make_latent_grid(grid_size))

    @staticmethod
    def _make_latent_grid(G):
        xx, yy = torch.meshgrid(torch.linspace(0, 1, G), torch.linspace(0, 1, G), indexing="ij")
        return torch.stack([xx, yy], dim=-1).unsqueeze(0)

    def _gino_encode_batch(self, encoder, coords, feats):
        return torch.cat([encoder(feats[i].unsqueeze(0), coords[i].unsqueeze(0), self.latent_grid)
                          for i in range(coords.shape[0])], dim=0)

    def _density(self, coords, radius):
        """Per-grid-node log(1 + neighbour count) -> (B, G, G, 1)."""
        G = self.grid_size
        q = self.latent_grid.reshape(-1, 2)
        out = []
        for i in range(coords.shape[0]):
            splits = self.nb_search(coords[i], q, radius)["neighbors_row_splits"]
            counts = (splits[1:] - splits[:-1]).float()
            out.append(torch.log1p(counts).reshape(1, G, G, 1))
        return torch.cat(out, dim=0)

    def forward(self, uniform_coords, uniform_feats, curvature_coords, curvature_feats,
                prior=None):
        """coords (B, N, 2) + features (B, N, C) [+ prior (B, C_p, G, G)] -> z.

        ``prior`` must be given iff ``prior_channels > 0`` (it arrives already
        y-flipped and channel-subset by the dataset).
        """
        parts = []
        for k in range(len(self.radii)):
            parts.append(self._gino_encode_batch(self.gino_uniform[k], uniform_coords, uniform_feats)
                         + self._gino_encode_batch(self.gino_curvature[k], curvature_coords,
                                                   curvature_feats))
        if self.use_density:
            for r in self.radii:
                parts.append(self._density(uniform_coords, r))
                parts.append(self._density(curvature_coords, r))

        if self.prior_channels > 0:
            if prior is None:
                raise ValueError(f"prior_channels={self.prior_channels} but no prior was given")
            if prior.shape[1] != self.prior_channels:
                raise ValueError(f"prior has {prior.shape[1]} channels, "
                                 f"expected {self.prior_channels}")
            parts.append(prior.permute(0, 2, 3, 1))
        elif prior is not None:
            raise ValueError("a prior was given but prior_channels=0")

        combined = rearrange(torch.cat(parts, dim=-1), "b n1 n2 c -> b c n1 n2")
        return self.cnn_encoder(self.fuse(combined))
