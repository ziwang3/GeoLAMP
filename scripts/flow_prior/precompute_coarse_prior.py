"""Solve the coarse NS flow prior for every geometry and pool it to the latent grid.

1. Fluid mask on a G x G grid (square bbox, CXY order) from one of
     contour  exact COMSOL contour polygons (heat),
     file     a precomputed ``'fluid'`` (S, G, G) mask tensor, e.g. the ``fluid``
              entry of an earlier ``coarse_prior_G*_full.pt`` (reacflow's exact
              circle-packing masks are distributed this way),
     points   rasterized full-mesh points + binary closing (edge padded).
   Rows above the data band (the domain is not square) are forced solid.
2. Batched pressure-driven steady NS solve
   (:func:`geolamp.models.flow_prior.coarse_ns_solver.solve_batch`) for every
   percolating geometry; non-percolating / non-converged ones get a zero prior
   and ``prior_valid=False`` (sequences are never dropped).
3. :func:`build_prior`: [signed_log u, signed_log v, log1p|u|, p, fluid_frac],
   mask-aware pooled to 32 x 32, z-scored over TRAIN fluid cells.

Outputs (``--prior_file``, default ``<runs_dir>/<task>/flow_prior/coarse_prior_G{G}.pt``)
  coarse_prior_G{G}.pt       {'prior_32': (S, 5, 32, 32) fp16, 'prior_valid': (S,),
                              'prior_mean', 'prior_std': (5,), 'meta'}
  coarse_prior_G{G}_full.pt  {'u', 'v', 'p': (S, G, G) fp16, 'fluid', 'valid', 'meta', 'stats'}

Example
  python scripts/flow_prior/precompute_coarse_prior.py --config configs/heat/flow_prior.yaml
"""
import argparse
import os
import time

import numpy as np
import torch

from flow_prior_args import add_flow_prior_args, device, resolve_paths
from geolamp.data.flow_prior_data import (load_contour_masks, load_full_mesh, load_split,
                                          occupancy_grid, percolation_stats, task_tag,
                                          y_band_rows)
from geolamp.models.flow_prior.coarse_ns_solver import build_prior, solve_batch
from geolamp.utils.config import parse_with_config, require_data_dir


def build_masks(args, coords, velocity, mask, n, y_rows):
    """(n, G, G) bool fluid masks from the selected source (before the y-band cut)."""
    G = args.prior_G
    if args.prior_mask == "contour":
        if not args.contour_dir:
            raise SystemExit("--prior_mask contour needs --contour_dir")

        def mesh_pts(i):
            m = mask[i]
            return coords[i][m].numpy(), np.sqrt((velocity[i][m].numpy() ** 2).sum(1)) > 0

        masks, info = load_contour_masks(args.contour_dir, coords.shape[0], G, y_rows=y_rows,
                                         mesh_pts_fn=mesh_pts)
        print(f"[prior] contour masks: {info}")
        return masks[:n]
    if args.prior_mask == "file":
        if not args.mask_file:
            raise SystemExit("--prior_mask file needs --mask_file")
        masks = torch.load(args.mask_file, map_location="cpu", weights_only=False)["fluid"]
        masks = masks.numpy().astype(bool)
        if masks.shape[1:] != (G, G):
            raise SystemExit(f"{args.mask_file}: masks are {masks.shape[1:]}, expected ({G}, {G})")
        print(f"[prior] masks from {args.mask_file}: fluid fraction {masks.mean():.4f}")
        return masks[:n]
    out = np.zeros((n, G, G), dtype=bool)
    for i in range(n):
        m = mask[i]
        out[i] = occupancy_grid(coords[i][m].numpy(), velocity[i][m].numpy(), args.task, G,
                                args.prior_closing_iters, edge_pad=True)[0]
    return out


def main(argv=None):
    parser = add_flow_prior_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    parser.add_argument("--n_seq", type=int, default=0,
                        help="smoke test: only the first n sequences (0 = all)")
    args = resolve_paths(parse_with_config(parser, argv))
    data_dir = require_data_dir(args)
    dev = device()
    G = args.prior_G

    coords, velocity, mask = load_full_mesh(data_dir, args.task)
    n = args.n_seq or coords.shape[0]
    ns = torch.load(f"{data_dir}/{task_tag(args.task)}_full_mesh_normalization_stats.pt",
                    map_location="cpu", weights_only=False)
    y_rows, y_frac = y_band_rows(ns["coord_range"], G)
    print(f"=== coarse prior ({args.task}): {n} sequences, G={G}, mask={args.prior_mask}, "
          f"dt={args.prior_dt}, x_buffer={args.prior_x_buffer}, y_rows={y_rows}, device={dev} ===")

    t0 = time.time()
    occ_np = build_masks(args, coords, velocity, mask, n, y_rows)
    occ_np[:, :, y_rows:] = False
    occ_all = torch.from_numpy(occ_np)
    perc = torch.tensor([percolation_stats(o)[0] for o in occ_np], dtype=torch.bool)
    print(f"  masks ready ({time.time() - t0:.0f}s), percolating {int(perc.sum())}/{n}")

    U, V, P = torch.zeros(n, G, G), torch.zeros(n, G, G), torch.zeros(n, G, G)
    valid = torch.zeros(n, dtype=torch.bool)
    stats = {k: torch.zeros(n) for k in ("iters", "flux", "div", "checker")}
    t0 = time.time()
    for s in range(0, n, args.prior_batch):
        e = min(s + args.prior_batch, n)
        live = torch.arange(s, e)[perc[s:e]]
        if len(live):
            r = solve_batch(occ_all[live], dt=args.prior_dt, n_iter_max=args.prior_max_iter,
                            check_every=500, x_buffer=args.prior_x_buffer, device=dev)
            U[live], V[live], P[live] = r["u"], r["v"], r["p"]
            valid[live] = r["converged"] & r["valid"]
            stats["iters"][live] = r["iters"].float()
            stats["flux"][live] = r["flux_err"]
            stats["div"][live] = r["div_rel"]
            stats["checker"][live] = r["checker"]
        print(f"  solved {e}/{n}  valid {int(valid[:e].sum())}/{e}  ({time.time() - t0:.0f}s)")
    bad = ~(torch.isfinite(U).all(dim=(1, 2)) & torch.isfinite(V).all(dim=(1, 2))
            & torch.isfinite(P).all(dim=(1, 2)))
    if bad.any():
        print(f"  zeroing {int(bad.sum())} non-finite sequences")
        U[bad], V[bad], P[bad], valid[bad] = 0, 0, 0, False
    if valid.any():
        print(f"  valid {float(valid.float().mean()):.4f}  flux med "
              f"{float(stats['flux'][valid].median()):.4f}  div_rel med "
              f"{float(stats['div'][valid].median()):.2e}  checker med "
              f"{float(stats['checker'][valid].median()):.4f}")

    train_ids = torch.as_tensor(load_split(args.split_file)[0]).long()
    train_ids = train_ids[train_ids < n]
    prior32, mean, std, s_scale = build_prior(U, V, P, occ_all, valid, train_ids)
    print(f"  velocity scale s = {s_scale:.4e}")

    meta = dict(axis_order="CXY", G=G, k=G // 32, mask_source=args.prior_mask, dt=args.prior_dt,
                x_buffer=args.prior_x_buffer, y_bc="freeslip", x_bc="pressure", y_rows=y_rows,
                y_frac=y_frac, s_scale=s_scale, task=args.task,
                n_percolating=int(perc.sum()))
    if args.prior_mask == "points":
        meta["closing_iters"] = args.prior_closing_iters
    os.makedirs(os.path.dirname(os.path.abspath(args.prior_file)), exist_ok=True)
    torch.save({"prior_32": prior32.half(), "prior_valid": valid, "prior_mean": mean,
                "prior_std": std, "meta": meta}, args.prior_file)
    full = (args.prior_file[:-3] if args.prior_file.endswith(".pt") else args.prior_file) + "_full.pt"
    torch.save({"u": U.half(), "v": V.half(), "p": P.half(), "fluid": occ_all, "valid": valid,
                "meta": meta, "stats": stats}, full)
    print(f"saved {args.prior_file} {tuple(prior32.shape)}\nsaved {full}")


if __name__ == "__main__":
    main()
