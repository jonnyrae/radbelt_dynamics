"""
RBSP FESA physics/analysis: initial condition and boundary construction.
============================================================================

RBSP is a *moving point*: each record is the spacecraft at some L, so raw
FESA data is a scatter in (day-of-year, L) -- not a grid. This module turns
that scatter into what the solver needs: a gridded initial condition
(:func:`initial_condition_from_rbsp`) or a boundary time series at fixed L
(:func:`rbsp_boundary_series`).

For loading the raw CDFs into that scatter dict in the first place, see
:func:`radbelt1d.data_loader.rbsp_fesa.load_rbsp_fesa`; this module only
consumes its output (a ``dict(doy, L, flux, E_MeV, Lstar, mlt)``), so it has
no CDF/network dependency of its own.
"""

import numpy as np


def _moving_average(x, k):
    if k < 2 or x.size < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def _last_halforbit(doy, L_star, flux, t0, lookback_days=1.0, smooth=5, min_pts=8):
    """L_seg, flux_seg for the monotonic L pass nearest t0 (the 'last half orbit').

    RBSP sweeps L monotonically over a half orbit, so one inbound/outbound pass
    is a single near-instantaneous radial profile. This grabs the pass that
    brackets t0 (preferring data before it; if t0 sits at the very start of
    coverage it uses the first pass instead).
    """
    order = np.argsort(doy)
    d, l, f = doy[order], L_star[order], flux[order]

    m = (d >= t0 - lookback_days) & (d <= t0 + 0.25)   # mostly before t0
    if m.sum() < min_pts:
        m = np.ones(d.size, bool)                       # fall back to all data
    d, l, f = d[m], l[m], f[m]
    if d.size < min_pts:
        raise ValueError("not enough RBSP data near t0 to build an IC")

    j = int(np.argmin(np.abs(d - t0)))                  # sample nearest t0
    ls = _moving_average(l, smooth)
    sgn = np.sign(np.diff(ls)); sgn[sgn == 0] = 1
    dir_here = sgn[min(j, len(sgn) - 1)]
    a = j
    while a > 0 and sgn[a - 1] == dir_here:
        a -= 1
    b = j
    while b < len(sgn) and sgn[b] == dir_here:
        b += 1
    return l[a:b + 1], f[a:b + 1]


def initial_condition_from_rbsp(rb, L_star_grid, t0_doy, *, delta_E_MeV=1.0,
                                bin_width=0.1, floor_frac=1e-3,
                                lookback_days=1.0):
    """Build f0 (PSD on L_grid) from the last RBSP half orbit before t0_doy.

    rb       : dict from load_rbsp_fesa (needs 'doy', 'L', 'flux', 'E_MeV')
    L_grid   : the solver's L array (solver.L)
    t0_doy   : window start as day-of-year (e.g. DOY_START)

    FESA -> PSD via the same flux_to_psd as the boundary/model, binned in L,
    log-linearly interpolated onto L_grid, with the top extrapolated up to the
    grid maximum (the solver overwrites the very outer cell with the boundary
    anyway) and the sub-perigee bottom clamped + floored.
    """
    from .boundary import flux_to_psd

    L_star_seg, f_seg = _last_halforbit(rb["doy"], rb["L_star"], rb["flux"], t0_doy,
                                   lookback_days=lookback_days)
    good = np.isfinite(f_seg) & (f_seg > 0) & np.isfinite(L_star_seg)
    L_star_seg, f_seg = L_star_seg[good], f_seg[good]
    if L_star_seg.size < 3:
        raise ValueError("RBSP pass has too few valid points for an IC")

    psd = flux_to_psd(f_seg, E_MeV=rb["E_MeV"], delta_E_MeV=delta_E_MeV)

    # median PSD in fixed L bins -> clean, strictly increasing profile
    lo = np.floor(L_star_seg.min() / bin_width) * bin_width
    hi = np.ceil(L_star_seg.max() / bin_width) * bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    idx = np.digitize(L_star_seg, edges)
    Lc, val = [], []
    for b in range(1, len(edges)):
        sel = idx == b
        if sel.any():
            Lc.append(0.5 * (edges[b - 1] + edges[b]))
            val.append(np.median(psd[sel]))
    Lc, val = np.array(Lc), np.array(val)
    if Lc.size < 2:
        raise ValueError("RBSP pass spans too little L to interpolate")

    # interpolate in log10(PSD) vs L; extrapolate the top log-linearly
    lv = np.log10(val)
    f0_log = np.interp(L_star_grid, Lc, lv, left=lv[0], right=np.nan)
    above = L_star_grid > Lc[-1]
    if above.any():
        slope = (lv[-1] - lv[-2]) / (Lc[-1] - Lc[-2])
        f0_log[above] = lv[-1] + slope * (L_star_grid[above] - Lc[-1])
    f0 = 10.0 ** f0_log
    return np.maximum(f0, floor_frac * val.max())     # floor for clean logs


def rbsp_boundary_series(rb, L_star_bnd, tol=0.1):
    """Flux time series at L ~ L_bnd from RBSP, for use as an outer boundary.

    Picks every RBSP record whose L is within +/-tol of L_bnd (the spacecraft
    crosses that shell ~twice per orbit), giving a PSD-able flux(t) at a fixed
    L. Returns (doy, flux) sorted in time.
    """
    m = (np.abs(rb["L_star"] - L_star_bnd) <= tol) & np.isfinite(rb["flux"]) & (rb["flux"] > 0)
    if m.sum() < 5:
        raise ValueError(f"too few RBSP samples near L={L_star_bnd} (tol={tol}); "
                         f"widen tol or lower L_bnd")
    doy, flux = rb["doy"][m], rb["flux"][m]
    o = np.argsort(doy)
    return doy[o], flux[o]
