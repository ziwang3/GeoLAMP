"""Geometry inputs of the grid-based flow prior.

Used by ``scripts/flow_prior/compute_wall_distance.py`` and
``precompute_coarse_prior.py``: full-mesh loading, fluid occupancy grids, wall
distance, and the exact heat fluid masks from the COMSOL contour files.
Wall distances are stored in RAW coordinate units; :func:`sdf_channels` turns
them into the geometry-encoder input features.

Processed files read from ``data_dir`` (``tag`` = ``E`` for reacflow, ``Heat``)::

    {tag}_full_mesh_flow_data.pt   {'coords', 'velocity', 'mask'} (full mesh)
    {tag}_part_point_indices.pt    {'uniform_indices', 'curvature_indices'} into the full mesh
"""
import json
import os

import numpy as np
import torch
from scipy import ndimage

TASK_TAGS = {"reacflow": "E", "heat": "Heat"}

SDF_EPS = 1e-4


def task_tag(task):
    """File prefix of a task's processed data (``reacflow`` -> ``E``)."""
    if task not in TASK_TAGS:
        raise ValueError(f"flow prior is defined for {sorted(TASK_TAGS)}, got {task!r}")
    return TASK_TAGS[task]


# ----------------------------------------------------------------------------
# Split and geometry features
# ----------------------------------------------------------------------------
def load_split(path, expect_seed=42):
    """Load the seed-42 1500/300/200 split ``data_split_indices_dual_ae.pt``."""
    split = torch.load(path, map_location="cpu", weights_only=False)
    train_ids, val_ids, test_ids = split["train_ids"], split["val_ids"], split["test_ids"]
    assert len(train_ids) == 1500 and len(val_ids) == 300 and len(test_ids) == 200, "split size"
    assert int(split["seed"]) == expect_seed, "split seed"
    return train_ids, val_ids, test_ids


def sdf_channels(sdf):
    """Wall distance (..., N) -> aperture-law channels (..., N, 4).

    ``[s, s^2, log(s + eps), 1 / (s + eps)]``: for Stokes flow the local aperture
    h sets the velocity scale via v ~ h^2 grad(p) / mu, and the log/reciprocal
    terms resolve the near-wall regime. Z-scored downstream.
    """
    s = sdf.unsqueeze(-1)
    return torch.cat([s, s ** 2, torch.log(s + SDF_EPS), 1.0 / (s + SDF_EPS)], dim=-1)


# ----------------------------------------------------------------------------
# Geometry from the full mesh: occupancy grids and wall distance
# ----------------------------------------------------------------------------
def load_full_mesh(data_dir, task):
    """Full-mesh ``coords``, ``velocity`` (S, N_max, 2) and bool ``mask`` (S, N_max)."""
    fm = torch.load(f"{data_dir}/{task_tag(task)}_full_mesh_flow_data.pt", map_location="cpu",
                    weights_only=False)
    return fm["coords"], fm["velocity"], fm["mask"].bool()


def fluid_points(pts, vel, task):
    """Fluid subset of a sequence's valid mesh points.

    The reacflow mesh stores pore space only (every valid point is fluid); the
    heat mesh also contains solid nodes, identified by ``|v| == 0``.
    """
    if task_tag(task) == "Heat":
        return pts[np.sqrt((vel ** 2).sum(1)) > 0]
    return pts


def occupancy_grid(pts, vel, task, R, closing_iters, edge_pad=False):
    """Rasterize one sequence's fluid points to an (R, R) bool grid, ``occ[gx, gy]``.

    The bbox is square (origin ``pts.min(0)``, side ``max`` extent). A
    ``binary_closing`` seals point-sampling pinholes. ``edge_pad=False`` is the
    wall-distance convention; ``edge_pad=True`` edge-pads before closing so the
    inlet/outlet columns are not eroded (required when the grid drives a flow
    solve, since closing pads with solid).

    Returns ``(occ, lo, span)``.
    """
    lo = pts.min(0)
    span = (pts.max(0) - lo).max()
    fp = fluid_points(pts, vel, task)
    gx = np.clip(((fp[:, 0] - lo[0]) / span * (R - 1)).astype(int), 0, R - 1)
    gy = np.clip(((fp[:, 1] - lo[1]) / span * (R - 1)).astype(int), 0, R - 1)
    occ = np.zeros((R, R), dtype=bool)
    occ[gx, gy] = True
    if closing_iters > 0:
        st = np.ones((3, 3))
        if edge_pad:
            b = 2 * closing_iters + 2
            occ = ndimage.binary_closing(np.pad(occ, b, mode="edge"), structure=st,
                                         iterations=closing_iters)[b:-b, b:-b]
        else:
            occ = ndimage.binary_closing(occ, structure=st, iterations=closing_iters)
    return occ, lo, span


def wall_distance(pts, vel, task, R=192, closing_iters=2):
    """Distance to the nearest solid for every valid mesh point, in raw units.

    Grains are holes in the point cloud: rasterize the fluid points
    (:func:`occupancy_grid`), take the Euclidean distance transform of the
    fluid mask and sample it back at the points. ``R=192`` is the largest
    resolution whose cell still covers the mesh point spacing of both tasks
    (a finer grid falls between points and erodes the pore space).
    """
    occ, lo, span = occupancy_grid(pts, vel, task, R, closing_iters, edge_pad=False)
    dist_grid = ndimage.distance_transform_edt(occ).astype(np.float32)
    sx = np.clip(((pts[:, 0] - lo[0]) / span * (R - 1)).astype(int), 0, R - 1)
    sy = np.clip(((pts[:, 1] - lo[1]) / span * (R - 1)).astype(int), 0, R - 1)
    return dist_grid[sx, sy] * (span / (R - 1))


def y_band_rows(coord_range, G):
    """Number of grid rows holding real data under the square bbox.

    The domain is not square, so rows ``>= y_rows`` of a G x G grid are padding
    and must be forced solid (otherwise they form a frictionless bypass).
    Returns ``(y_rows, y_frac)``.
    """
    y_frac = float(coord_range[1]) / float(coord_range.max())
    return int(np.floor(y_frac * (G - 1))) + 1, y_frac


def percolation_stats(occ):
    """``(percolates, n_components, backbone_fraction)`` for inlet(x=0)->outlet flow."""
    lab, n = ndimage.label(occ)
    through = set(np.unique(lab[0][lab[0] > 0])) & set(np.unique(lab[-1][lab[-1] > 0]))
    if not through:
        return False, n, 0.0
    backbone = np.isin(lab, list(through)).sum()
    return True, n, float(backbone) / max(int(occ.sum()), 1)


# ----------------------------------------------------------------------------
# Exact heat masks from the COMSOL contour files
# ----------------------------------------------------------------------------
# Frame of the heat geometry (equal to the dataset's coord_min / coord_range).
HEAT_PIXEL = 1e-4                        # m per contour pixel
HEAT_RECT_X0, HEAT_RECT_Y0 = 1e-4, 3e-4
HEAT_RECT_W, HEAT_RECT_H = 260e-4, 236e-4


def read_contour_polys(path):
    """Closed polygon loops (pixel coords) from a COMSOL contour export.

    Layout: ``% Coordinates`` (x y per node), ``% Elements`` (1-based node pairs);
    the data blocks are ignored. Loops split where the element chain breaks.
    """
    xs, ys, el = [], [], []
    sec = None
    with open(path) as f:
        for line in f:
            if line.startswith("%"):
                sec = "C" if "Coordinates" in line else ("E" if "Elements" in line else None)
                continue
            if sec == "C":
                a, b = line.split()
                xs.append(float(a))
                ys.append(float(b))
            elif sec == "E":
                a, b = line.split()
                el.append((int(a) - 1, int(b) - 1))
    if not el:
        raise ValueError(f"no element section in {path}")
    x, y, el = np.asarray(xs), np.asarray(ys), np.asarray(el)
    brk = np.where(np.diff(el[:, 0]) != 1)[0]
    starts = np.concatenate([[0], brk + 1])
    ends = np.concatenate([brk, [len(el) - 1]])
    return [np.column_stack([x[el[s, 0]:el[e, 1] + 1], y[el[s, 0]:el[e, 1] + 1]])
            for s, e in zip(starts, ends)]


def load_contour_pairing(contour_dir, pairing_json=None):
    """Mesh index -> contour file, from ``<contour_dir>/contour_pairing.json``.

    Most sequences use ``Contour/contour_r{i}.txt``; a few were meshed from a
    substitute in ``Contour_Append/``.
    """
    pairing_json = pairing_json or os.path.join(contour_dir, "contour_pairing.json")
    with open(pairing_json) as f:
        doc = json.load(f)
    if doc["counts"]["unresolved"]:
        raise ValueError(f"{doc['counts']['unresolved']} unresolved sequences in {pairing_json}")
    out = {}
    for r in doc["pairing"]:
        sub = "Contour" if r["source"] == "primary" else "Contour_Append"
        out[r["mesh"]] = os.path.join(contour_dir, sub, f"contour_r{r['contour_idx']}.txt")
    return out


def inside_solid(polys, pts_px):
    """Even-odd fill over all loops (a void inside a grain is fluid)."""
    from matplotlib.path import Path as MplPath

    acc = np.zeros(len(pts_px), dtype=bool)
    for P in polys:
        acc ^= MplPath(P).contains_points(pts_px)
    return acc


def contour_mask(polys, G, y_rows=None):
    """(G, G) bool fluid mask in CXY order, on the square bbox of :func:`occupancy_grid`."""
    span = max(HEAT_RECT_W, HEAT_RECT_H)
    ax = HEAT_RECT_X0 + np.arange(G) / (G - 1) * span
    ay = HEAT_RECT_Y0 + np.arange(G) / (G - 1) * span
    gx, gy = np.meshgrid(ax, ay, indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    fluid = ~inside_solid(polys, np.column_stack([gx, gy]) / HEAT_PIXEL)
    inside_rect = ((gx >= HEAT_RECT_X0) & (gx <= HEAT_RECT_X0 + HEAT_RECT_W)
                   & (gy >= HEAT_RECT_Y0) & (gy <= HEAT_RECT_Y0 + HEAT_RECT_H))
    occ = (fluid & inside_rect).reshape(G, G)
    if y_rows is not None:
        occ[:, y_rows:] = False
    return occ


def verify_contour_masks(masks, mesh_pts_fn, ids, pairing, min_cover=0.95, min_exact=0.999,
                         max_offdiag=0.90):
    """Check contour masks against the mesh with a mismatched-pair control.

    ``exact``: fraction of mesh fluid points outside the solid polygons (~1.0).
    ``cover``: fraction landing in fluid cells (below 1 by discretization only).
    ``offdiag``: cover of a different sequence's mask (must stay well below).
    Raises ``ValueError`` on failure; returns the statistics.
    """
    lo = np.array([HEAT_RECT_X0, HEAT_RECT_Y0])
    span = max(HEAT_RECT_W, HEAT_RECT_H)
    G = masks.shape[-1]

    def cover(mask, pts):
        gx = np.clip(((pts[:, 0] - lo[0]) / span * (G - 1)).round().astype(int), 0, G - 1)
        gy = np.clip(((pts[:, 1] - lo[1]) / span * (G - 1)).round().astype(int), 0, G - 1)
        return float(mask[gx, gy].mean())

    ids = list(ids)
    diag, off, exact = [], [], []
    for k, i in enumerate(ids):
        pts, is_fluid = mesh_pts_fn(i)
        fp = pts[is_fluid]
        diag.append(cover(masks[i], fp))
        off.append(cover(masks[ids[(k + len(ids) // 2) % len(ids)]], fp))
        exact.append(float((~inside_solid(read_contour_polys(pairing[i]), fp / HEAT_PIXEL)).mean()))
    info = dict(cover_mean=float(np.mean(diag)), cover_min=float(np.min(diag)),
                offdiag_mean=float(np.mean(off)), exact_mean=float(np.mean(exact)),
                exact_min=float(np.min(exact)))
    if info["exact_mean"] < min_exact:
        raise ValueError(f"contour geometry test {info['exact_mean']:.6f} < {min_exact}")
    if info["cover_mean"] < min_cover:
        raise ValueError(f"contour masks cover {info['cover_mean']:.4f} < {min_cover}")
    if info["offdiag_mean"] > max_offdiag:
        raise ValueError(f"off-diagonal cover {info['offdiag_mean']:.4f} > {max_offdiag}")
    return info


def load_contour_masks(contour_dir, n_expected, G, y_rows=None, mesh_pts_fn=None, probe=12,
                       pairing_json=None):
    """Build all heat masks -> ``(masks (S, G, G) bool, info)``.

    ``mesh_pts_fn(i) -> (pts (N, 2) raw metres, is_fluid (N,))`` enables the
    :func:`verify_contour_masks` check on ``probe`` evenly spaced sequences.
    """
    pairing = load_contour_pairing(contour_dir, pairing_json)
    if len(pairing) != n_expected:
        raise ValueError(f"{len(pairing)} paired sequences but {n_expected} expected")
    cache = {}
    masks = np.zeros((n_expected, G, G), dtype=bool)
    for i in range(n_expected):
        p = pairing[i]
        if p not in cache:
            cache[p] = read_contour_polys(p)
        masks[i] = contour_mask(cache[p], G, y_rows=y_rows)
    info = dict(source="contour", G=G, fluid_fraction=float(masks.mean()))
    if mesh_pts_fn is not None:
        ids = np.linspace(0, n_expected - 1, probe, dtype=int)
        info.update(verify_contour_masks(masks, mesh_pts_fn, ids, pairing))
    return masks, info
