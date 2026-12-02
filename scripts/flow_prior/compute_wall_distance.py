"""Wall-distance features for the geometry encoder, from the full mesh.

For every sequence the fluid points of the full mesh are rasterized to an
R x R occupancy grid (pinholes sealed by a binary closing), the Euclidean
distance transform of the fluid mask is taken, and it is sampled back onto the
2048 uniform and 2048 curvature points. Distances stay in RAW coordinate units;
they are rescaled by ``max(coord_range)`` before entering the geometry encoder.

Inputs (``--data_dir``)
  {tag}_full_mesh_flow_data.pt, {tag}_part_point_indices.pt

Output ``--sdf_file`` (default ``<runs_dir>/<task>/flow_prior/wall_distance.pt``)
  {'sdf_uniform': (S, 2048), 'sdf_curvature': (S, 2048), 'R', 'closing_iters'}

Example
  python scripts/flow_prior/compute_wall_distance.py --config configs/heat/flow_prior.yaml
"""
import argparse
import os
import time

import numpy as np
import torch

from flow_prior_args import add_flow_prior_args, resolve_paths
from geolamp.data.flow_prior_data import load_full_mesh, task_tag, wall_distance
from geolamp.utils.config import parse_with_config, require_data_dir


def main(argv=None):
    parser = add_flow_prior_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    parser.add_argument("--n_seq", type=int, default=0, help="only the first n sequences (0 = all)")
    args = resolve_paths(parse_with_config(parser, argv))
    data_dir = require_data_dir(args)
    out = args.sdf_file

    coords, velocity, mask = load_full_mesh(data_dir, args.task)
    part = torch.load(f"{data_dir}/{task_tag(args.task)}_part_point_indices.pt",
                      map_location="cpu", weights_only=False)
    uidx, cidx = part["uniform_indices"], part["curvature_indices"]
    n_seq = args.n_seq or coords.shape[0]
    print(f"=== wall distance ({args.task}): {n_seq} sequences, R={args.sdf_R}, "
          f"closing_iters={args.sdf_closing_iters} ===")

    sdf_u = torch.zeros(n_seq, uidx.shape[1])
    sdf_c = torch.zeros(n_seq, cidx.shape[1])
    n_degenerate = 0
    t0 = time.time()
    for sid in range(n_seq):
        m = mask[sid].numpy()
        pts, vel = coords[sid][m].numpy(), velocity[sid][m].numpy()
        d = wall_distance(pts, vel, args.task, args.sdf_R, args.sdf_closing_iters)
        if not np.isfinite(d).all() or d.max() <= 0:
            n_degenerate += 1
            print(f"  WARNING: sequence {sid} has a degenerate wall distance")
        full = np.zeros(coords.shape[1], dtype=np.float32)
        full[m] = d.astype(np.float32)
        sdf_u[sid] = torch.from_numpy(full[uidx[sid].numpy()])
        sdf_c[sid] = torch.from_numpy(full[cidx[sid].numpy()])
        if (sid + 1) % 200 == 0:
            print(f"  [{sid + 1}/{n_seq}] {time.time() - t0:.0f}s")

    print(f"done in {time.time() - t0:.0f}s, degenerate sequences: {n_degenerate}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"sdf_uniform": sdf_u, "sdf_curvature": sdf_c, "R": args.sdf_R,
                "closing_iters": args.sdf_closing_iters}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
