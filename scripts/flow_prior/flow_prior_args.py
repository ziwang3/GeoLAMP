"""Arguments and paths shared by the ``scripts/flow_prior`` stages.

Every key allowed in ``configs/<task>/flow_prior.yaml`` is defined here. Default
layout under ``<runs_dir>/<task>/``::

    flow_prior/wall_distance.pt          compute_wall_distance.py
    flow_prior/coarse_prior_G{G}.pt      precompute_coarse_prior.py (+ ..._full.pt)
"""
import argparse
import os

import torch

from geolamp.utils.config import add_common_args


def add_flow_prior_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_common_args(parser)

    g = parser.add_argument_group("paths")
    g.add_argument("--split_file", type=str, default=None,
                   help="data_split_indices_dual_ae.pt "
                        "(default: <runs_dir>/<task>/vae/data_split_indices_dual_ae.pt)")
    g.add_argument("--flow_prior_dir", type=str, default=None,
                   help="wall distance + coarse prior files (default: <runs_dir>/<task>/flow_prior)")
    g.add_argument("--sdf_file", type=str, default=None,
                   help="wall-distance features (default: <flow_prior_dir>/wall_distance.pt)")
    g.add_argument("--prior_file", type=str, default=None,
                   help="coarse prior (default: <flow_prior_dir>/coarse_prior_G<prior_G>.pt)")

    g = parser.add_argument_group("wall distance")
    g.add_argument("--sdf_R", type=int, default=192)
    g.add_argument("--sdf_closing_iters", type=int, default=2)

    g = parser.add_argument_group("coarse prior")
    g.add_argument("--prior_G", type=int, default=256, help="solve grid (multiple of 32)")
    g.add_argument("--prior_mask", choices=["contour", "file", "points"], default="points",
                   help="fluid-mask source: exact COMSOL contours (heat), a precomputed "
                        "(S, G, G) mask file, or the closed point rasterization")
    g.add_argument("--contour_dir", type=str, default=None,
                   help="--prior_mask contour: dir with Contour/, Contour_Append/, "
                        "contour_pairing.json")
    g.add_argument("--mask_file", type=str, default=None,
                   help="--prior_mask file: .pt with 'fluid' (S, G, G) bool, CXY order")
    g.add_argument("--prior_closing_iters", type=int, default=2,
                   help="--prior_mask points: binary-closing iterations")
    g.add_argument("--prior_dt", type=float, default=0.2)
    g.add_argument("--prior_x_buffer", type=int, default=8)
    g.add_argument("--prior_max_iter", type=int, default=100000)
    g.add_argument("--prior_batch", type=int, default=25)

    return parser


def resolve_paths(args):
    """Fill the ``None`` path arguments with their defaults (in place)."""
    if args.task is None:
        raise SystemExit("--task is required")
    root = os.path.join(args.runs_dir, args.task)
    args.split_file = args.split_file or os.path.join(root, "vae", "data_split_indices_dual_ae.pt")
    args.flow_prior_dir = args.flow_prior_dir or os.path.join(root, "flow_prior")
    args.sdf_file = args.sdf_file or os.path.join(args.flow_prior_dir, "wall_distance.pt")
    args.prior_file = args.prior_file or os.path.join(args.flow_prior_dir,
                                                      f"coarse_prior_G{args.prior_G}.pt")
    return args


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
