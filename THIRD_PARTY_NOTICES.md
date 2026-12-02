# Third-party notices

GeoLAMP contains code adapted from the following open-source projects. Their
copyright notices and licenses are kept in the respective source files.

| Component in this repo | Adapted from | License |
|---|---|---|
| `geolamp/nn/integral_transform.py`, `geolamp/nn/neighbor_search.py`, parts of `geolamp/nn/gino_ae.py` | [neuraloperator](https://github.com/neuraloperator/neuraloperator) (GINO / GNO layers) | MIT, (c) 2023 NeuralOperator developers |
| `geolamp/transport/` | [SiT](https://github.com/willisma/SiT) (stochastic interpolant transport) | MIT, (c) Meta Platforms, Inc. and affiliates |
| `geolamp/nn/transformer.py`, SiT blocks in `geolamp/models/sit_*.py` (incl. 2-D sin-cos positional embeddings) | [SiT](https://github.com/willisma/SiT) / [DiT](https://github.com/facebookresearch/DiT), referencing GLIDE and MAE | MIT (SiT) |
| `geolamp/nn/ldm_utils.py`, `geolamp/nn/unet_utils.py`, `geolamp/nn/cnn_ae.py` | [improved-diffusion](https://github.com/openai/improved-diffusion), [guided-diffusion](https://github.com/openai/guided-diffusion), [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), [latent-diffusion](https://github.com/CompVis/latent-diffusion) | MIT |

The baselines reported in the paper (OFormer, GINO, Transolver, Geo-FNO, NUNO)
are not redistributed here; please use their official repositories.
