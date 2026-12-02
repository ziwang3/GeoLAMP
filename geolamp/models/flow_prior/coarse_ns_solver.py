"""Coarse incompressible Navier-Stokes solve that builds the grid-based flow prior.

Each geometry is rasterized to a G x G fluid mask (CXY order: axis 0 = x, the
flow direction; axis 1 = y). A steady incompressible NS field is obtained by
explicit pseudo-time stepping with FIXED 3x3 finite-difference convolution
stencils on a collocated grid (rho = mu = h = 1, nondimensional):

    u <- u + dt * (-(u . grad) u - grad p + lap u)
    p <- Jacobi step of  lap p = -(u_x^2 + 2 u_y v_x + v_y^2)  +  div(u) / dt damping

with a fixed pressure drop (p = 1 at the inlet buffer, 0 at the outlet), free
slip on the y edges and no-slip enforced by overwriting solid cells. Solid wall
cells take the mean pressure of their fluid neighbours. Iteration stops per
sample once the relative velocity update falls below ``tol_res`` and the
streamwise flux is uniform along x to within ``tol_flux``.

:func:`build_prior` turns the solved fields into the prior tensor on the 32 x 32
latent grid: ``[signed_log u, signed_log v, log1p |u|, p]`` scaled by one
per-dataset velocity scale, pooled with :func:`mask_aware_pool` (averages over
fluid cells only, so no flow is invented through solids), plus the pooled fluid
fraction as a fifth channel.

Scheme caveats: the stencils are 2nd-order finite differences (not a
conservative finite-volume scheme) and no-slip is imposed by masking, so wall
accuracy is ~1st order; the field is a cheap carrier of global connectivity
(backbone vs dead end), not a quantitative near-wall solution.
"""
import torch
import torch.nn.functional as F

SOLID_FILL = 1e-20   # no-slip fill value (not 0, keeps divisions safe)


def build_stencils(h=1.0, device="cpu", dtype=torch.float32):
    """Fixed finite-difference stencils -> ``(grad (15, 3, 3, 3), sum4 (1, 1, 3, 3))``.

    Output channels of ``grad`` (input channels u -> 0, v -> 1, p -> 2)::

        0 u_x   1 u_y   2 u_xx   3 u_yy   4 u_xy
        5 v_x   6 v_y   7 v_xx   8 v_yy   9 v_xy
       10 p_x  11 p_y  12 p_xx  13 p_yy  14 4-neighbour AVERAGE of p

    First derivatives are central (+-1/(2h)), second derivatives [1, -2, 1]/h^2,
    mixed derivatives the 4-corner +-1/(4h^2) stencil. ``sum4`` is a 4-neighbour
    SUM, used with the fluid-neighbour count for the wall pressure repair.
    """
    g = torch.zeros(15, 3, 3, 3, device=device, dtype=dtype)
    a = torch.zeros(1, 1, 3, 3, device=device, dtype=dtype)
    for base, ch in ((0, 0), (5, 1), (10, 2)):
        g[base + 0][ch][0][1] = -1 / (2 * h)
        g[base + 0][ch][2][1] = 1 / (2 * h)
        g[base + 1][ch][1][0] = -1 / (2 * h)
        g[base + 1][ch][1][2] = 1 / (2 * h)
        g[base + 2][ch][0][1] = 1 / h ** 2
        g[base + 2][ch][1][1] = -2 / h ** 2
        g[base + 2][ch][2][1] = 1 / h ** 2
        g[base + 3][ch][1][0] = 1 / h ** 2
        g[base + 3][ch][1][1] = -2 / h ** 2
        g[base + 3][ch][1][2] = 1 / h ** 2
    for base, ch in ((0, 0), (5, 1)):
        g[base + 4][ch][0][0] = 1 / (4 * h ** 2)
        g[base + 4][ch][0][2] = -1 / (4 * h ** 2)
        g[base + 4][ch][2][0] = -1 / (4 * h ** 2)
        g[base + 4][ch][2][2] = 1 / (4 * h ** 2)
    for (i, j) in ((1, 0), (1, 2), (0, 1), (2, 1)):
        g[14][2][i][j] = 0.25
        a[0][0][i][j] = 1.0
    return g, a


def verify_stencils(h=0.1, device="cpu"):
    """Max relative error of the u-stencils on ``sin(ax) cos(by)`` (should be O(h^2))."""
    g, _ = build_stencils(h=h, device=device, dtype=torch.float64)
    N, a, b = 40, 1.3, 0.7
    xs = torch.arange(N, dtype=torch.float64) * h
    X, Y = torch.meshgrid(xs, xs, indexing="ij")
    u = torch.sin(a * X) * torch.cos(b * Y)
    inp = torch.zeros(1, 3, N, N, dtype=torch.float64)
    inp[0, 0] = u
    out = F.conv2d(inp, g, padding=1)[0]
    sl = (slice(3, N - 3), slice(3, N - 3))
    exact = {
        "u_x": a * torch.cos(a * X) * torch.cos(b * Y),
        "u_y": -b * torch.sin(a * X) * torch.sin(b * Y),
        "u_xx": -a * a * u,
        "u_yy": -b * b * u,
        "u_xy": -a * b * torch.cos(a * X) * torch.sin(b * Y),
    }
    return {n: float((out[k][sl] - e[sl]).abs().max() / e[sl].abs().max())
            for k, (n, e) in enumerate(exact.items())}


def build_planes(fluid):
    """Geometry planes of a (B, NX, NY) bool fluid mask (outside the box = solid).

    ``stotal`` 1 on solid; ``bonds`` solid cells with >= 1 fluid 4-neighbour;
    ``bondf`` fluid cells with >= 1 solid 4-neighbour; ``lsavg`` number of fluid
    4-neighbours with 0 clamped to 4 (it is a divisor).
    """
    f = fluid.float()
    k = torch.zeros(1, 1, 3, 3, device=f.device, dtype=f.dtype)
    for (i, j) in ((1, 0), (1, 2), (0, 1), (2, 1)):
        k[0][0][i][j] = 1.0
    nf = F.conv2d(f.unsqueeze(1), k, padding=1).squeeze(1)
    solid = ~fluid
    lsavg = nf.clone()
    lsavg[lsavg == 0] = 4.0
    return {"stotal": solid.float(), "bonds": (solid & (nf > 0)).float(),
            "bondf": (fluid & (nf < 4)).float(), "lsavg": lsavg}


def checkerboard_ratio(p, fluid):
    """Amplitude of the odd-even pressure mode relative to the RMS pressure (B,)."""
    B, NX, NY = p.shape
    ii = torch.arange(NX, device=p.device).view(1, -1, 1)
    jj = torch.arange(NY, device=p.device).view(1, 1, -1)
    sign = ((ii + jj) % 2 == 0).float() * 2 - 1
    m = fluid.float()
    n = m.sum(dim=(1, 2)).clamp(min=1)
    osc = ((p * sign * m).sum(dim=(1, 2)) / n).abs()
    amp = ((p * m).pow(2).sum(dim=(1, 2)) / n).sqrt().clamp(min=1e-12)
    return osc / amp


def _apply_bcs(u, v, p, stotal, nx_in):
    """Pressure inlet/outlet inside the x-buffers, free-slip y edges, no-slip solids. In place."""
    p[:, 0:2, :] = 1.0
    u[:, 0:2, :] = u[:, 2:3, :]
    v[:, 0:2, :] = 0.0
    p[:, nx_in:nx_in + 2, :] = 0.0
    u[:, nx_in:nx_in + 2, :] = u[:, nx_in - 1:nx_in, :]
    v[:, nx_in:nx_in + 2, :] = v[:, nx_in - 1:nx_in, :]

    # Free slip keeps the solve exactly equivariant under the y-reflection
    # used for augmentation.
    u[:, :, 0] = u[:, :, 1]
    u[:, :, -1] = u[:, :, -2]
    p[:, :, 0] = p[:, :, 1]
    p[:, :, -1] = p[:, :, -2]
    v[:, :, 0] = 0.0
    v[:, :, -1] = 0.0

    solid = stotal > 0
    u.masked_fill_(solid, SOLID_FILL)
    v.masked_fill_(solid, SOLID_FILL)
    p.masked_fill_(solid, SOLID_FILL)
    p.clamp_(min=SOLID_FILL)
    return u, v, p


def solve_batch(fluid, dt=0.2, h=1.0, rho=1.0, vis=1.0, n_iter_max=100000, check_every=500,
                tol_res=1e-4, tol_flux=0.05, x_buffer=8, device="cpu", dtype=torch.float32,
                verbose=False):
    """Steady incompressible NS on a batch of 2-D fluid masks.

    Args:
        fluid: (B, G, G) bool, True = fluid, CXY order.
        dt: pseudo-time step. x_buffer: fully-fluid inlet/outlet columns added
            on each side of the domain (cropped from the output).
        tol_res, tol_flux, check_every: per-sample convergence criteria,
            checked every ``check_every`` iterations; converged or diverged
            samples are frozen.

    Returns:
        dict of CPU tensors: ``u, v, p`` (B, G, G) on the input cells (zero on
        solid), ``converged``, ``valid`` (B,) bool, ``iters``, ``res``,
        ``flux_err`` (inter-quartile spread of the column flux over its median),
        ``div_rel`` (median |div u| / median |u|) and ``checker`` (B,).

    Runs in float32: the 1e-4 residual target does not survive bf16.
    """
    fluid = fluid.to(device)
    B, G, _ = fluid.shape
    NX_in = G + 2 * x_buffer
    # Fully-fluid x-buffers so the inlet/outlet can never be blocked; +1 halo.
    fl = torch.zeros(B, NX_in + 2, G + 2, dtype=torch.bool, device=device)
    fl[:, 1 + x_buffer:1 + x_buffer + G, 1:G + 1] = fluid
    fl[:, 1:1 + x_buffer, 1:1 + G] = True
    fl[:, 1 + x_buffer + G:1 + NX_in, 1:1 + G] = True

    planes = build_planes(fl)
    stotal = planes["stotal"].to(dtype)
    bonds = planes["bonds"].to(dtype)
    lsavg = planes["lsavg"].to(dtype)
    fmask = (stotal == 0).to(dtype)
    g, avgf = build_stencils(h=h, device=device, dtype=dtype)

    u = torch.full((B, NX_in + 2, G + 2), SOLID_FILL, device=device, dtype=dtype)
    v = torch.full_like(u, SOLID_FILL)
    p = torch.full_like(u, SOLID_FILL)
    u, v, p = _apply_bcs(u, v, p, stotal, NX_in)

    state = torch.zeros(B, 3, NX_in + 2, G + 2, device=device, dtype=dtype)
    converged = torch.zeros(B, dtype=torch.bool, device=device)
    valid = torch.ones(B, dtype=torch.bool, device=device)
    iters = torch.zeros(B, dtype=torch.long, device=device)
    last_res = torch.full((B,), float("inf"), device=device, dtype=dtype)
    last_flux = torch.full((B,), float("inf"), device=device, dtype=dtype)
    x_in, x_out = 1 + x_buffer, x_buffer + G     # first / last data column
    u_prev = u.clone()

    for it in range(1, n_iter_max + 1):
        state[:, 0], state[:, 1], state[:, 2] = u, v, p
        gr = F.conv2d(state, g, padding=1)
        ux, uy, uxx, uyy = gr[:, 0], gr[:, 1], gr[:, 2], gr[:, 3]
        vx, vy, vxx, vyy = gr[:, 5], gr[:, 6], gr[:, 7], gr[:, 8]
        px, py, pavg = gr[:, 10], gr[:, 11], gr[:, 14]

        au = -u * ux - v * uy
        av = -u * vx - v * vy
        un = u + dt * (au - px / rho + vis * (uxx + uyy))
        vn = v + dt * (av - py / rho + vis * (vxx + vyy))
        pn = pavg - h ** 2 * (-ux ** 2 - 2 * uy * vx - vy ** 2 + (ux + vy) / dt) / 4

        live = (~converged & valid).view(B, 1, 1)
        u = torch.where(live, un, u)
        v = torch.where(live, vn, v)
        p = torch.where(live, pn, p)
        u, v, p = _apply_bcs(u, v, p, stotal, NX_in)

        # Wall pressure repair: solid wall cells take the mean of fluid neighbours.
        pav = F.conv2d(p.unsqueeze(1), avgf, padding=1).squeeze(1)
        p = torch.where(bonds == 1, pav / lsavg, p)

        if it % check_every == 0:
            res = ((u - u_prev) * fmask).flatten(1).norm(dim=1) \
                / (u * fmask).flatten(1).norm(dim=1).clamp(min=1e-12)
            # Flux uniformity over interior columns; the columns next to the
            # (fully fluid) buffers are excluded, and the inter-quartile spread
            # is robust to dead-end pockets with recirculating flux.
            m = max(4, G // 16)
            q = (u * fmask)[:, x_in + m:x_out + 1 - m, :].sum(2)
            qm = q.median(dim=1).values.abs().clamp(min=1e-12)
            flux = (q.quantile(0.75, dim=1) - q.quantile(0.25, dim=1)).abs() / qm
            bad = ~torch.isfinite(res) | ~torch.isfinite(flux) | (u.abs().amax(dim=(1, 2)) > 1e6)
            valid &= ~bad
            newly = (~converged) & valid & (res < tol_res) & (flux < tol_flux)
            iters[newly] = it
            converged |= newly
            last_res = torch.where(torch.isfinite(res), res, last_res)
            last_flux = torch.where(torch.isfinite(flux), flux, last_flux)
            if verbose:
                rv = float(res[valid].median()) if valid.any() else float("nan")
                fv = float(flux[valid].median()) if valid.any() else float("nan")
                print(f"  it {it:7d}  conv {int(converged.sum())}/{B}  res med {rv:.3e}  "
                      f"flux med {fv:.3e}")
            if bool((converged | ~valid).all()):
                break
            u_prev = u.clone()

    iters[~converged] = n_iter_max
    crop = slice(1 + x_buffer, 1 + x_buffer + G)
    fin = fmask[:, crop, 1:G + 1]
    st = torch.zeros(B, 3, NX_in + 2, G + 2, device=device, dtype=dtype)
    st[:, 0], st[:, 1] = u, v
    gd = F.conv2d(st, g, padding=1)
    dv = ((gd[:, 0] + gd[:, 6]) * fmask)[:, crop, 1:G + 1]
    umag = ((u ** 2 + v ** 2).sqrt() * fmask)[:, crop, 1:G + 1]
    usc = umag.flatten(1).median(dim=1).values.clamp(min=1e-12)
    return {
        "div_rel": (dv.abs().flatten(1).median(dim=1).values / usc).cpu(),
        "u": (u[:, crop, 1:G + 1] * fin).cpu(),
        "v": (v[:, crop, 1:G + 1] * fin).cpu(),
        "p": (p[:, crop, 1:G + 1] * fin).cpu(),
        "converged": converged.cpu(), "valid": valid.cpu(), "iters": iters.cpu(),
        "flux_err": last_flux.cpu(), "res": last_res.cpu(),
        "checker": checkerboard_ratio(p[:, crop, 1:G + 1], fmask[:, crop, 1:G + 1] > 0).cpu(),
    }


# ----------------------------------------------------------------------------
# Prior tensor on the latent grid
# ----------------------------------------------------------------------------
def signed_log(x):
    """``sign(x) * log(1 + |x|)``."""
    return torch.sign(x) * torch.log1p(x.abs())


def mask_aware_pool(field, fluid, k):
    """Average-pool (B, G, G) -> (B, G/k, G/k) over FLUID cells only.

    Returns ``(pooled, fluid_fraction)``; blocks without fluid are 0.
    """
    num = F.avg_pool2d((field * fluid).unsqueeze(1), k).squeeze(1)
    den = F.avg_pool2d(fluid.unsqueeze(1), k).squeeze(1)
    return num / den.clamp(min=1e-6) * (den > 0), den


def build_prior(U, V, P, fluid, valid, train_ids, latent_size=32):
    """Solved fields (S, G, G) -> normalized prior ``(S, 5, latent_size, latent_size)``.

    Channels: ``[signed_log(u/s), signed_log(v/s), log1p(|u|/s), p, fluid_frac]``
    with ``s`` the median fluid-cell speed over the whole dataset (a fixed
    per-dataset scale: absolute magnitude is real cross-sequence signal).
    Channels 0-3 are pooled with :func:`mask_aware_pool`; channel 4 is the
    pooled fluid fraction, zeroed for invalid solves. Channels 0-3 are then
    z-scored over the TRAIN fluid cells, with the u_y mean forced to exactly 0
    so that the y-flip augmentation (negate channel 1) stays exact, and solids
    are re-zeroed.

    Returns ``(prior, mean (5,), std (5,), s_scale)``.
    """
    G = fluid.shape[-1]
    assert G % latent_size == 0, f"G={G} must be divisible by {latent_size}"
    k = G // latent_size
    fl = fluid.float()
    umag = (U ** 2 + V ** 2).sqrt()
    s_scale = float(umag[fl > 0].median().clamp(min=1e-12))
    ch = torch.stack([signed_log(U / s_scale), signed_log(V / s_scale),
                      torch.log1p(umag / s_scale), P], dim=1)
    pooled = []
    for c in range(4):
        pc, den = mask_aware_pool(ch[:, c], fl, k)
        pooled.append(pc)
    pooled.append(den * valid.float().view(-1, 1, 1))
    prior = torch.stack(pooled, dim=1)

    tr = torch.as_tensor(train_ids).long()
    occ = prior[:, 4] > 0
    mean, std = torch.zeros(5), torch.ones(5)
    for c in range(4):
        vals = prior[tr, c][occ[tr]]
        mean[c] = vals.mean()
        std[c] = vals.std().clamp(min=1e-8)
    mean[1] = 0.0
    for c in range(4):
        prior[:, c] = (prior[:, c] - mean[c]) / std[c]
    prior[:, :4] *= occ.unsqueeze(1).float()
    return prior, mean, std, s_scale
