# GeoLAMP

**Geometry-aware Latent Autoregressive Generative Model for PDEs in Complex Domains**

Zi Wang\*, Minghui Xu\*, Tapan Mukerji. Stanford University (\*equal contribution)

[Paper (arXiv)](https://arxiv.org/abs/2609.00297) · [Project page](https://ziwang3.github.io/GeoLAMP/)

![GeoLAMP overview](docs/static/img/overview.jpg)

GeoLAMP learns time-dependent multiphysics in micrometre-scale, tortuous geometries:

1. **Global & local encoders.** Two graph-neural-operator (GNO) encoders read complementary point sets: farthest-point sampling (global coverage) and covariance-based sampling (pore interiors). A CNN VAE compresses the fused grid into a `64×8×8` latent.
2. **Latent flow matching.** A SiT transformer generates the future in latent space:
   - **GeoLAMP-S** predicts one step at a time, cross-attending to the two previous latents (and a velocity latent).
   - **GeoLAMP-B** predicts a block of `M = 8` frames per call under a causal context-to-target mask.
3. **Grid-based flow prior.** A cheap coarse Navier–Stokes solve with fixed convolution stencils is pooled onto the latent grid and fused into the encoder, so the steady velocity can be predicted from geometry alone.
4. **Arbitrary decoder.** Generated latents are decoded back to *any* set of mesh points, including the full mesh.

<p align="center">
  <img src="docs/static/img/geolamp_b.png" width="560" alt="GeoLAMP-B block-wise latent flow-matching transformer">
</p>
<p align="center"><em>GeoLAMP-B: a causal self-attention SiT denoises a block of M future latents at once, conditioned on the M previous latents (and an optional velocity latent). The attention mask lets each target group see every conditioning group and its own tokens, but no other target group.</em></p>

Benchmarks: **reactive flow** (`reacflow`), **heat convection** (`heat`), **elasticity** (`elastic`). Each has 2,000 FEM sequences split 1500 / 300 / 200.

## Generated results

<p align="center">
  <img src="docs/static/img/rollouts.jpg" width="820" alt="GeoLAMP rollouts versus ground truth">
</p>
<p align="center"><em>Autoregressive rollouts of GeoLAMP (bottom rows) against ground truth (top rows) for (a) heat convection, (b) reactive flow and (c) elasticity, with the predicted velocity fields on the right.</em></p>

**Velocity from geometry alone** (grid-based flow prior). Prediction, ground truth and relative error of the steady velocity components:

<p align="center">
  <img src="docs/static/img/velocity_reacflow.jpg" width="820" alt="Velocity prediction, reactive flow"><br>
  <em>Reactive flow</em>
</p>
<p align="center">
  <img src="docs/static/img/velocity_heat.jpg" width="820" alt="Velocity prediction, heat convection"><br>
  <em>Heat convection</em>
</p>

## Installation

```bash
git clone https://github.com/ziwang3/GeoLAMP.git
cd GeoLAMP
pip install -e .            # or: pip install -r requirements.txt
# optional: pip install -e ".[fast]"   (torch-scatter, torchdiffeq)
```

Tested with Python 3.12, PyTorch 2.4 and NumPy 1.26.

## Repository layout

```
geolamp/
  models/
    vae_dual.py           global & local VAE (DualEncoderGINO_AE)
    vae_single.py         single-encoder VAE (random-sampling ablation)
    geolamp_s.py          GeoLAMP-S: SiTDual / SiTDualVel (single step)
    geolamp_b.py          GeoLAMP-B: SiTMultiStepBlock / SiTMultiStepVelBlock + block mask
    arbitrary_decoder.py  LatentSuperRes: decode latents at any mesh points
    flow_prior/           coarse NS solver, geometry encoder, velocity AE
  nn/                     GNO layers, CNN encoder/decoder, attention blocks
  transport/              flow-matching paths and ODE/SDE samplers (from SiT)
  sampling.py             autoregressive rollouts of GeoLAMP-S / GeoLAMP-B
  data/point_selection.py farthest-point (global) + covariance-based (local) sampling
  data/flow_prior_data.py geometry inputs of the flow prior (masks, wall distance)
scripts/flow_prior/       flow-prior calculation (wall distance, coarse NS prior)
configs/<task>/           flow-prior settings for reacflow and heat
tests/                    CPU unit tests
docs/                     project page
```

## Usage

```python
import torch
from geolamp.data.point_selection import select_global_local
from geolamp.models import DualEncoderGINO_AE, build_geolamp_b
from geolamp.sampling import make_sampler, rollout_geolamp_b

load = lambda p: torch.load(p, map_location="cpu", weights_only=False)

# 1. Global & local point sets of a mesh: FPS + CBS, 2048 points each
fps_idx, cbs_idx = select_global_local(mesh_points, M=2048)

# 2. Encode each snapshot to a 64x8x8 latent (posterior mean)
vae = DualEncoderGINO_AE(**load("dual_ae_config.pt"))
vae.load_state_dict(load("best_dual_ae.pt"))
_, mu, _ = vae.encode(fps_xy, fps_feats, cbs_xy, cbs_feats)
z = (mu - latent_mean) / latent_std                 # per-element stats of the training split

# 3. Generate the future block by block (M = 8 frames per call)
cfg = load("sit_multi_block_config.pt")
model = build_geolamp_b(cfg["use_vel"], **cfg["model_config"]).eval()
model.load_state_dict(load("best_sit_multi_block_rollout.pt")["ema_model"])
z_future = rollout_geolamp_b(model, make_sampler("euler", 50), z_window,   # (B, 8, 64, 8, 8)
                             num_transitions=T, z_vel=z_vel)              # z_vel=None without velocity

# 4. Decode at any points, e.g. the full mesh
fields = vae.decode(z_future[:, k] * latent_std + latent_mean, query_xy)
```

GeoLAMP-S works the same way with `build_geolamp_s` and `rollout_geolamp_s` (it conditions on the two previous latents). `LatentSuperRes` in `geolamp/models/arbitrary_decoder.py` is the arbitrary decoder used for full-mesh reconstruction.

### Grid-based flow prior

For reactive flow and heat, the steady velocity latent can be predicted from geometry alone. A coarse Navier-Stokes solve on the fluid mask, using fixed convolution stencils, is pooled onto the 32x32 latent grid and fed to `GeometryLatentEncoder` together with wall-distance features:

```bash
export GEOLAMP_DATA=/path/to/processed_data   # *_full_mesh_flow_data.pt, *_part_point_indices.pt
python scripts/flow_prior/compute_wall_distance.py  --config configs/heat/flow_prior.yaml
python scripts/flow_prior/precompute_coarse_prior.py --config configs/heat/flow_prior.yaml --contour_dir <dir>
```

Outputs are written to `<runs_dir>/<task>/flow_prior/` (`--runs_dir`, or `$GEOLAMP_RUNS`, or `./runs`). The solver itself is `geolamp/models/flow_prior/coarse_ns_solver.py` (`solve_batch`, `build_prior`).

## Contributors

- Zi Wang ([@ziwang3](https://github.com/ziwang3))
- Minghui Xu ([@minghuix98](https://github.com/minghuix98))
- Tapan Mukerji

## Citation

```bibtex
@article{wang2026geolamp,
  title   = {Geometry-aware Latent Autoregressive Generative Model for PDEs in Complex Domains},
  author  = {Wang, Zi and Xu, Minghui and Mukerji, Tapan},
  journal = {arXiv preprint arXiv:2609.00297},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.00297}
}
```

## License

MIT; see [LICENSE](LICENSE). Code adapted from neuraloperator, SiT and the diffusion libraries is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
