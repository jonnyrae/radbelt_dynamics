"""
Load RBSP-B ECT-REPT FESA (spin-averaged electron flux) near 2 MeV from the
downloaded CDFs, for overlay on the radbelt1d model output.

RBSP is a *moving point*: each record is the spacecraft at some L, so this
returns a scatter in (day-of-year, L) -- not a grid. To compare with the
gridded model, bin it (see the note at the bottom of this file).

Usage:
    from load_rbsp import load_rbsp_fesa
    rb = load_rbsp_fesa("rbsp2017/**/*.cdf", target_E_MeV=2.0)
    # rb["doy"], rb["L"], rb["flux"], rb["E_MeV"], rb["Lstar"], rb["mlt"]
"""

import glob
import numpy as np
import cdflib


def load_rbsp_fesa(pattern="rbsp2017/**/*.cdf", target_E_MeV=2.0, year=2017):
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No CDFs matched {pattern!r}")

    ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
    t_all, flux_all, L_all, Ls_all, mlt_all = [], [], [], [], []
    e_idx = e_actual = None

    for f in files:
        try:
            cdf = cdflib.CDF(f)
            fesa = np.asarray(cdf.varget("FESA"), dtype=float)        # (time, nE)
            energy = np.asarray(cdf.varget("FESA_Energy"), dtype=float)
            e1d = energy if energy.ndim == 1 else energy[0]           # band centres (MeV)
            if e_idx is None:                                         # pick once, near 2 MeV
                e_idx = int(np.argmin(np.abs(e1d - target_E_MeV)))
                e_actual = float(e1d[e_idx])
            t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")),
                           dtype="datetime64[s]")
            t_all.append(t)
            flux_all.append(fesa[:, e_idx])
            L_all.append(np.asarray(cdf.varget("L"), dtype=float))
            Ls_all.append(np.asarray(cdf.varget("L_star"), dtype=float))
            mlt_all.append(np.asarray(cdf.varget("MLT"), dtype=float))
        except Exception as exc:
            print(f"  skipped {f}: {exc}")

    t   = np.concatenate(t_all)
    flux = np.concatenate(flux_all)
    L    = np.concatenate(L_all)
    Ls   = np.concatenate(Ls_all)
    mlt  = np.concatenate(mlt_all)
    doy = (t - ref) / np.timedelta64(1, "D") + 1.0

    # screen fills (REPT uses large negative fills) and bad positions
    good = (np.isfinite(flux) & (flux > 0) &
            np.isfinite(L) & (L > 0) & (L < 10))
    order = np.argsort(doy[good])

    return dict(
        doy=doy[good][order], L=L[good][order], Lstar=Ls[good][order],
        mlt=mlt[good][order], flux=flux[good][order],
        E_MeV=e_actual, n_files=len(files),
    )


if __name__ == "__main__":
    rb = load_rbsp_fesa()
    print(f"files: {rb['n_files']},  points: {rb['flux'].size}")
    print(f"FESA energy band used: {rb['E_MeV']:.3f} MeV  (target 2.0)")
    print(f"day-of-year: {rb['doy'].min():.1f} .. {rb['doy'].max():.1f}")
    print(f"L range: {rb['L'].min():.2f} .. {rb['L'].max():.2f}")
    print(f"flux range: {rb['flux'].min():.3g} .. {rb['flux'].max():.3g}")

# ---------------------------------------------------------------------------
# Overlay on the model output (out/2017H2_model_outputs.nc):
#
#   import numpy as np, xarray as xr
#   from radbelt1d import flux_to_psd
#   from load_rbsp import load_rbsp_fesa
#
#   rb = load_rbsp_fesa(target_E_MeV=2.0)
#   rb_psd = flux_to_psd(rb["flux"], E_MeV=rb["E_MeV"], delta_E_MeV=1.0)
#
#   # Bin the moving-point data onto the model's (time, L) grid:
#   ds = xr.open_dataset("out/2017H2_model_outputs.nc")
#   t_edges = np.append(ds.time.values, ds.time.values[-1] + np.diff(ds.time)[-1])
#   L_edges = np.append(ds.L.values,    ds.L.values[-1]    + np.diff(ds.L)[-1])
#   from scipy.stats import binned_statistic_2d
#   obs, _, _, _ = binned_statistic_2d(rb["doy"], rb["L"], rb_psd,
#                                       statistic="median", bins=[t_edges, L_edges])
#   # obs is (time, L), directly comparable to ds["psd_<model>"].
# ---------------------------------------------------------------------------


# ===========================================================================
# Initial condition from the last RBSP half orbit before t=0
# ===========================================================================
def _moving_average(x, k):
    if k < 2 or x.size < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def _last_halforbit(doy, L, flux, t0, lookback_days=1.0, smooth=5, min_pts=8):
    """L_seg, flux_seg for the monotonic L pass nearest t0 (the 'last half orbit').

    RBSP sweeps L monotonically over a half orbit, so one inbound/outbound pass
    is a single near-instantaneous radial profile. This grabs the pass that
    brackets t0 (preferring data before it; if t0 sits at the very start of
    coverage it uses the first pass instead).
    """
    order = np.argsort(doy)
    d, l, f = doy[order], L[order], flux[order]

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


def initial_condition_from_rbsp(rb, L_grid, t0_doy, *, delta_E_MeV=1.0,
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
    from radbelt1d import flux_to_psd

    L_seg, f_seg = _last_halforbit(rb["doy"], rb["L"], rb["flux"], t0_doy,
                                   lookback_days=lookback_days)
    good = np.isfinite(f_seg) & (f_seg > 0) & np.isfinite(L_seg)
    L_seg, f_seg = L_seg[good], f_seg[good]
    if L_seg.size < 3:
        raise ValueError("RBSP pass has too few valid points for an IC")

    psd = flux_to_psd(f_seg, E_MeV=rb["E_MeV"], delta_E_MeV=delta_E_MeV)

    # median PSD in fixed L bins -> clean, strictly increasing profile
    lo = np.floor(L_seg.min() / bin_width) * bin_width
    hi = np.ceil(L_seg.max() / bin_width) * bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    idx = np.digitize(L_seg, edges)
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
    f0_log = np.interp(L_grid, Lc, lv, left=lv[0], right=np.nan)
    above = L_grid > Lc[-1]
    if above.any():
        slope = (lv[-1] - lv[-2]) / (Lc[-1] - Lc[-2])
        f0_log[above] = lv[-1] + slope * (L_grid[above] - Lc[-1])
    f0 = 10.0 ** f0_log
    return np.maximum(f0, floor_frac * val.max())     # floor for clean logs


def rbsp_boundary_series(rb, L_bnd, tol=0.1):
    """Flux time series at L ~ L_bnd from RBSP, for use as an outer boundary.

    Picks every RBSP record whose L is within +/-tol of L_bnd (the spacecraft
    crosses that shell ~twice per orbit), giving a PSD-able flux(t) at a fixed
    L. Returns (doy, flux) sorted in time.
    """
    m = (np.abs(rb["L"] - L_bnd) <= tol) & np.isfinite(rb["flux"]) & (rb["flux"] > 0)
    if m.sum() < 5:
        raise ValueError(f"too few RBSP samples near L={L_bnd} (tol={tol}); "
                         f"widen tol or lower L_bnd")
    doy, flux = rb["doy"][m], rb["flux"][m]
    o = np.argsort(doy)
    return doy[o], flux[o]