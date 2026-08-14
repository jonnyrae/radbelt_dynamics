"""
Fixed-mu (90-degree) physics: initial condition and boundary construction.
============================================================================

Radial diffusion conserves the first invariant mu, so a *proper* run is PSD at
fixed mu and K, not fixed energy. The solver doesn't know about mu -- it just
diffuses whatever array you give it -- so "fixed mu" means building f0 and the
boundary at constant mu yourself. That's what this module does, for 90-degree
(equatorially mirroring) electrons in a dipole.

Physics (90 deg, dipole):
    B(L)  = B0 / L^3                       [Gauss],  B0 = 0.312 G
    (pc)^2 = 2 * m0c2 * B(L) * mu          mu in MeV/G,  m0c2 = 0.511 MeV
    E(L)  = sqrt(m0c2^2 + (pc)^2) - m0c2   kinetic energy [MeV]

At each L you read the 90-degree flux at E(L) and convert f = j / p^2 (via the
package's flux_to_psd at that local energy). Because E(L) sweeps a wide range,
you need MagEIS + REPT FEDU (pitch-angle-resolved, Level-3) merged onto one
energy axis -- see :mod:`radbelt1d.data_loader.rbsp_fedu` for loading that
data (either from local files or downloaded on demand); this module only
consumes the merged ``dict(doy, L, energy, flux)`` it produces.
"""

import numpy as np

# ---- constants ----
M0C2 = 0.51099895        # electron rest energy, MeV
B0   = 0.312             # equatorial dipole surface field, Gauss


def dipole_B(L_star):
    """Equatorial dipole field strength [Gauss] at L."""
    return B0 / np.asarray(L_star, float) ** 3


def fixed_mu_energy(L_star, mu):
    """Kinetic energy [MeV] of a 90-deg electron with invariant mu [MeV/G] at L."""
    pc2 = 2.0 * M0C2 * dipole_B(L_star) * mu          # (pc)^2 in MeV^2
    return np.sqrt(M0C2 ** 2 + pc2) - M0C2


def mu_from_energy(E_MeV, L_star):
    """Inverse: invariant mu [MeV/G] for a 90-deg electron of energy E_MeV at L."""
    pc2 = E_MeV * (E_MeV + 2.0 * M0C2)           # (pc)^2 = E(E + 2 m0c2)
    return pc2 / (2.0 * M0C2 * dipole_B(L_star))


# ==========================================================================
# Energy-spectrum helpers
# ==========================================================================
def _flux_at_energy(energy, spectrum, E):
    """Log-log interpolate a flux-vs-energy spectrum to energy E [MeV]."""
    energy = np.asarray(energy, float); spectrum = np.asarray(spectrum, float)
    good = np.isfinite(spectrum) & (spectrum > 0) & np.isfinite(energy) & (energy > 0)
    if good.sum() < 2:
        return np.nan
    e, j = energy[good], spectrum[good]
    o = np.argsort(e); e, j = e[o], j[o]
    if E < e[0] or E > e[-1]:                 # outside measured range -> unconstrained
        return np.nan
    return 10.0 ** np.interp(np.log10(E), np.log10(e), np.log10(j))


def _halforbit_mask(doy, L_star, t0, lookback_days=1.0, smooth=5, min_pts=8):
    """Boolean mask for the monotonic L pass bracketing t0 (the last half orbit).

    Non-finite ``L`` records (e.g. a fill value at a day-boundary CDF seam)
    are excluded before the smoothing/sign-walk below -- a single NaN
    adjacent to the search index would otherwise poison the moving average
    there and collapse the detected "half orbit" to just one point.
    """
    good = np.isfinite(L_star)
    m = good & (doy >= t0 - lookback_days) & (doy <= t0 + 0.25)
    if m.sum() < min_pts:
        m = good
    idx = np.where(m)[0]
    d, l = doy[idx], L_star[idx]
    k = int(np.argmin(np.abs(d - t0)))
    ls = np.convolve(l, np.ones(smooth) / smooth, mode="same") if l.size >= smooth else l
    sgn = np.sign(np.diff(ls)); sgn[sgn == 0] = 1
    dir_here = sgn[min(k, len(sgn) - 1)]
    a = k
    while a > 0 and sgn[a - 1] == dir_here:
        a -= 1
    b = k
    while b < len(sgn) and sgn[b] == dir_here:
        b += 1
    out = np.zeros(doy.size, bool)
    out[idx[a:b + 1]] = True
    return out


# ==========================================================================
# Fixed-mu initial condition and boundary
# ==========================================================================
def initial_condition_fixed_mu(fedu, L_star_grid, mu, t0_doy,
                               bin_width=0.1, floor_frac=1e-3, lookback_days=1.0):
    """f0 (PSD on L_grid) at fixed mu [MeV/G], 90 deg, from the last FEDU half orbit.

    For each sample in the pass: E = fixed_mu_energy(L, mu), read the 90-deg
    flux at E, convert f = j/p^2 at that energy. Bin in L, interpolate onto the
    grid, log-linearly extrapolate the top.
    """
    from .boundary import flux_to_psd
    doy, L_star, energy, flux = fedu["doy"], fedu["L_star"], fedu["energy"], fedu["flux"]
    mask = _halforbit_mask(doy, L_star, t0_doy, lookback_days)
    Lp, Fp = L_star[mask], flux[mask]

    L_pts, psd_pts = [], []
    for Lk, spec in zip(Lp, Fp):
        Ek = float(fixed_mu_energy(Lk, mu))
        jk = _flux_at_energy(energy, spec, Ek)
        if not np.isfinite(jk) or jk <= 0:
            continue
        fk = float(flux_to_psd(np.array([jk]), E_MeV=Ek, delta_E_MeV=1.0)[0])
        L_pts.append(float(Lk)); psd_pts.append(fk)
    L_pts, psd_pts = np.array(L_pts), np.array(psd_pts)
    if L_pts.size < 3:
        raise ValueError("too few valid fixed-mu points (check energy coverage vs mu)")

    # median PSD per L bin -> clean monotonic-x profile
    lo = np.floor(L_pts.min() / bin_width) * bin_width
    hi = np.ceil(L_pts.max() / bin_width) * bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    bi = np.digitize(L_pts, edges)
    Lc, val = [], []
    for b in range(1, len(edges)):
        sel = bi == b
        if sel.any():
            Lc.append(0.5 * (edges[b - 1] + edges[b])); val.append(np.median(psd_pts[sel]))
    Lc, val = np.array(Lc), np.array(val)

    lv = np.log10(val)
    f0_log = np.interp(L_star_grid, Lc, lv, left=lv[0], right=np.nan)
    above = L_star_grid > Lc[-1]
    if above.any() and Lc.size >= 2:
        slope = (lv[-1] - lv[-2]) / (Lc[-1] - Lc[-2])
        f0_log[above] = lv[-1] + slope * (L_star_grid[above] - Lc[-1])
    return np.maximum(10.0 ** f0_log, floor_frac * val.max())


def fixed_mu_boundary_series(fedu, L_bnd, mu, tol=0.1):
    """Boundary flux time series at L=L_bnd, energy = fixed_mu_energy(L_bnd, mu).

    Returns (doy, flux, E_bnd). Because L_bnd is fixed, the boundary energy is a
    single value -- pass E_bnd to flux_to_psd when building the boundary.
    """
    doy, L_star, energy, flux = fedu["doy"], fedu["L_star"], fedu["energy"], fedu["flux"]
    E_bnd = float(fixed_mu_energy(L_bnd, mu))
    sel = np.abs(L_star - L_bnd) <= tol
    d_out, j_out = [], []
    for dk, spec in zip(doy[sel], flux[sel]):
        jk = _flux_at_energy(energy, spec, E_bnd)
        if np.isfinite(jk) and jk > 0:
            d_out.append(dk); j_out.append(jk)
    if len(d_out) < 5:
        raise ValueError(f"too few boundary samples near L={L_bnd} at E={E_bnd:.2f} MeV")
    d_out, j_out = np.array(d_out), np.array(j_out)
    o = np.argsort(d_out)
    return d_out[o], j_out[o], E_bnd


def fedu_psd_at_mu(fedu, mu):
    """PSD at fixed mu, 90 deg, for every FEDU record -> (doy, L, psd).

    The comparison-panel analogue of the IC: at each record's L, read the
    90-deg flux at E(L) and convert f = j/p^2. Use this to plot the RBSP data
    in the same PSD-at-mu space as the model. (Loops over all records, so it
    takes a few seconds over a full 6-month set.)
    """
    from .boundary import flux_to_psd
    doy, L_star, energy, flux = fedu["doy"], fedu["L_star"], fedu["energy"], fedu["flux"]
    psd = np.full(doy.size, np.nan)
    for k in range(doy.size):
        Lk = L_star[k]
        if not np.isfinite(Lk):
            continue
        Ek = float(fixed_mu_energy(Lk, mu))
        jk = _flux_at_energy(energy, flux[k], Ek)
        if np.isfinite(jk) and jk > 0:
            psd[k] = float(flux_to_psd(np.array([jk]), E_MeV=Ek, delta_E_MeV=1.0)[0])
    good = np.isfinite(psd)
    return doy[good], L_star[good], psd[good]


if __name__ == "__main__":
    # Physics sanity check (no data needed): E(L) at a few mu values.
    for mu in (200, 400, 800):
        Ls = np.array([2.0, 3.0, 4.0, 5.0, 5.5])
        Es = fixed_mu_energy(Ls, mu)
        print(f"mu={mu:>4} MeV/G:  " +
              "  ".join(f"L={l:.1f}->{e:.2f}MeV" for l, e in zip(Ls, Es)))
