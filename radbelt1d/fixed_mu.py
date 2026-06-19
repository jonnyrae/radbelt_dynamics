"""
Fixed-mu (90-degree) initial condition and boundary for radbelt1d.
==================================================================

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
energy axis.

>>> DATA NEEDED: RBSP L3 FEDU from BOTH MagEIS and REPT, merged so each record
>>> has a 90-deg flux-vs-energy spectrum spanning ~0.1-10 MeV. Confirm the FEDU
>>> variable names / units from print(ds) and set them in load_rbsp_fedu.
"""

import glob
import numpy as np

# ---- constants ----
M0C2 = 0.51099895        # electron rest energy, MeV
B0   = 0.312             # equatorial dipole surface field, Gauss


def dipole_B(L):
    """Equatorial dipole field strength [Gauss] at L."""
    return B0 / np.asarray(L, float) ** 3


def fixed_mu_energy(L, mu):
    """Kinetic energy [MeV] of a 90-deg electron with invariant mu [MeV/G] at L."""
    pc2 = 2.0 * M0C2 * dipole_B(L) * mu          # (pc)^2 in MeV^2
    return np.sqrt(M0C2 ** 2 + pc2) - M0C2


def mu_from_energy(E_MeV, L):
    """Inverse: invariant mu [MeV/G] for a 90-deg electron of energy E_MeV at L."""
    pc2 = E_MeV * (E_MeV + 2.0 * M0C2)           # (pc)^2 = E(E + 2 m0c2)
    return pc2 / (2.0 * M0C2 * dipole_B(L))


# ==========================================================================
# Level-3 FEDU (pitch-angle-resolved) loader + MagEIS/REPT merge
# Confirmed layout (rel04 MagEIS / rel03 REPT, 2017):
#   FEDU shape (time, alpha, energy); both have an exact 90-deg alpha bin.
#   MagEIS: FEDU_CORR, energy in keV, flux per keV  -> converted to MeV here.
#   REPT  : FEDU,      energy in MeV, flux per MeV.
# ==========================================================================
_FILL = -1e30          # CDF fill is ~-1e31; treat anything this negative as bad


def _load_fedu_file(path, fedu_var, energy_unit, year=2017):
    """One L3 file -> dict(doy[N], L[N], energy[nE] MeV, flux[N,nE] at 90 deg)."""
    import cdflib
    cdf = cdflib.CDF(path)
    fedu = np.asarray(cdf.varget(fedu_var), float)          # (time, alpha, energy)
    energy = np.asarray(cdf.varget("FEDU_Energy"), float)
    alpha = np.asarray(cdf.varget("FEDU_Alpha"), float)
    ai = int(np.argmin(np.abs(alpha - 90.0)))               # exact 90-deg bin
    spec = fedu[:, ai, :]                                   # (time, nE)
    if energy_unit.lower() == "kev":
        energy = energy / 1000.0
        spec = spec * 1000.0                                # per-keV -> per-MeV
    egood = np.isfinite(energy) & (energy > 0)
    energy, spec = energy[egood], spec[:, egood]
    spec = np.where(spec > _FILL, spec, np.nan)             # mask fill in flux
    t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")),
                   dtype="datetime64[s]")
    ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
    doy = (t - ref) / np.timedelta64(1, "D") + 1.0
    L = np.asarray(cdf.varget("L"), float)
    L = np.where(L > _FILL, L, np.nan)                      # mask fill in L
    return dict(doy=doy, L=L, energy=energy, flux=spec)


def _load_instrument(pattern, fedu_var, energy_unit, year=2017):
    """All files matching pattern -> one time-concatenated dict, sorted by time."""
    import glob
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"no FEDU files matched {pattern!r}")
    energy_ref = None
    doy_all, L_all, flux_all = [], [], []
    for f in files:
        d = _load_fedu_file(f, fedu_var, energy_unit, year)
        if energy_ref is None:
            energy_ref = d["energy"]
        elif d["energy"].shape != energy_ref.shape or not np.allclose(d["energy"], energy_ref):
            # energy grid should be stable within an instrument; interpolate if not
            d["flux"] = _regrid_energy(d["energy"], d["flux"], energy_ref)
        doy_all.append(d["doy"]); L_all.append(d["L"]); flux_all.append(d["flux"])
    doy = np.concatenate(doy_all); L = np.concatenate(L_all)
    flux = np.concatenate(flux_all, axis=0)
    o = np.argsort(doy)
    return dict(doy=doy[o], L=L[o], energy=energy_ref, flux=flux[o])


def _regrid_energy(src_e, src_flux, dst_e):
    out = np.full((src_flux.shape[0], dst_e.size), np.nan)
    le_s = np.log10(src_e)
    for i in range(src_flux.shape[0]):
        col = src_flux[i]
        g = np.isfinite(col) & (col > 0)
        if g.sum() >= 2:
            out[i] = 10.0 ** np.interp(np.log10(dst_e), le_s[g], np.log10(col[g]),
                                       left=np.nan, right=np.nan)
    return out


def _drop_bad_top_bins(energy, flux, rel_floor=1e-3):
    """Drop top energy bins whose median flux collapses far below the bin beneath
    (MagEIS's highest channels can read ~zero/fill); trims the merge seam."""
    keep = np.ones(energy.size, bool)
    med = np.array([np.nanmedian(flux[:, j][flux[:, j] > 0]) if np.any(flux[:, j] > 0)
                    else np.nan for j in range(energy.size)])
    for j in range(energy.size - 1, 0, -1):
        if not np.isfinite(med[j]) or (np.isfinite(med[j - 1]) and med[j] < rel_floor * med[j - 1]):
            keep[j] = False
        else:
            break
    return energy[keep], flux[:, keep]


def load_rbsp_fedu(mageis_glob="rbsp2017_l3/mageis/*.cdf",
                   rept_glob="rbsp2017_l3/rept/*.cdf",
                   year=2017, prefer="mageis"):
    """Merged 90-deg FEDU spectrum from MagEIS (FEDU_CORR) + REPT (FEDU).

    Returns dict(doy[N], L[N], energy[nE] MeV ascending, flux[N,nE] per MeV),
    on MagEIS's time base, with REPT's high-energy bins interpolated onto it.
    'prefer' sets which instrument wins the overlap ('mageis' -> crossover at
    MagEIS's top valid bin; 'rept' -> REPT from its bottom).
    """
    mag = _load_instrument(mageis_glob, "FEDU_CORR", "keV", year)
    rep = _load_instrument(rept_glob,   "FEDU",      "MeV", year)

    # trim MagEIS's unreliable top bins, then set the crossover energy
    mag["energy"], mag["flux"] = _drop_bad_top_bins(mag["energy"], mag["flux"])
    if prefer == "mageis":
        cross = mag["energy"].max()
        hi = rep["energy"] > cross
        lo_e, lo_f, base_doy, base_L = mag["energy"], mag["flux"], mag["doy"], mag["L"]
        add_e, add_src = rep["energy"][hi], (rep["doy"], rep["flux"][:, hi])
    else:
        cross = rep["energy"].min()
        lo = mag["energy"] < cross
        lo_e, lo_f, base_doy, base_L = mag["energy"][lo], mag["flux"][:, lo], mag["doy"], mag["L"]
        add_e, add_src = rep["energy"], (rep["doy"], rep["flux"])

    # interpolate the added instrument onto the base time grid, per energy channel
    add_doy, add_flux = add_src
    add_on_base = np.full((base_doy.size, add_e.size), np.nan)
    for j in range(add_e.size):
        col = add_flux[:, j]
        g = np.isfinite(col) & (col > 0)
        if g.sum() >= 2:
            add_on_base[:, j] = np.interp(base_doy, add_doy[g], col[g],
                                          left=np.nan, right=np.nan)

    energy = np.concatenate([lo_e, add_e])
    flux = np.concatenate([lo_f, add_on_base], axis=1)
    return dict(doy=base_doy, L=base_L, energy=energy, flux=flux)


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


def _halforbit_mask(doy, L, t0, lookback_days=1.0, smooth=5, min_pts=8):
    """Boolean mask for the monotonic L pass bracketing t0 (the last half orbit)."""
    m = (doy >= t0 - lookback_days) & (doy <= t0 + 0.25)
    if m.sum() < min_pts:
        m = np.ones(doy.size, bool)
    idx = np.where(m)[0]
    d, l = doy[idx], L[idx]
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
def initial_condition_fixed_mu(fedu, L_grid, mu, t0_doy,
                               bin_width=0.1, floor_frac=1e-3, lookback_days=1.0):
    """f0 (PSD on L_grid) at fixed mu [MeV/G], 90 deg, from the last FEDU half orbit.

    For each sample in the pass: E = fixed_mu_energy(L, mu), read the 90-deg
    flux at E, convert f = j/p^2 at that energy. Bin in L, interpolate onto the
    grid, log-linearly extrapolate the top.
    """
    from radbelt1d import flux_to_psd
    doy, L, energy, flux = fedu["doy"], fedu["L"], fedu["energy"], fedu["flux"]
    mask = _halforbit_mask(doy, L, t0_doy, lookback_days)
    Lp, Fp = L[mask], flux[mask]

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
    f0_log = np.interp(L_grid, Lc, lv, left=lv[0], right=np.nan)
    above = L_grid > Lc[-1]
    if above.any() and Lc.size >= 2:
        slope = (lv[-1] - lv[-2]) / (Lc[-1] - Lc[-2])
        f0_log[above] = lv[-1] + slope * (L_grid[above] - Lc[-1])
    return np.maximum(10.0 ** f0_log, floor_frac * val.max())


def fixed_mu_boundary_series(fedu, L_bnd, mu, tol=0.1):
    """Boundary flux time series at L=L_bnd, energy = fixed_mu_energy(L_bnd, mu).

    Returns (doy, flux, E_bnd). Because L_bnd is fixed, the boundary energy is a
    single value -- pass E_bnd to flux_to_psd when building the boundary.
    """
    doy, L, energy, flux = fedu["doy"], fedu["L"], fedu["energy"], fedu["flux"]
    E_bnd = float(fixed_mu_energy(L_bnd, mu))
    sel = np.abs(L - L_bnd) <= tol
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
    from radbelt1d import flux_to_psd
    doy, L, energy, flux = fedu["doy"], fedu["L"], fedu["energy"], fedu["flux"]
    psd = np.full(doy.size, np.nan)
    for k in range(doy.size):
        Lk = L[k]
        if not np.isfinite(Lk):
            continue
        Ek = float(fixed_mu_energy(Lk, mu))
        jk = _flux_at_energy(energy, flux[k], Ek)
        if np.isfinite(jk) and jk > 0:
            psd[k] = float(flux_to_psd(np.array([jk]), E_MeV=Ek, delta_E_MeV=1.0)[0])
    good = np.isfinite(psd)
    return doy[good], L[good], psd[good]


if __name__ == "__main__":
    # Physics sanity check (no data needed): E(L) at a few mu values.
    for mu in (200, 400, 800):
        Ls = np.array([2.0, 3.0, 4.0, 5.0, 5.5])
        Es = fixed_mu_energy(Ls, mu)
        print(f"mu={mu:>4} MeV/G:  " +
              "  ".join(f"L={l:.1f}->{e:.2f}MeV" for l, e in zip(Ls, Es)))

# ---------------------------------------------------------------------------
# NOTE on merging MagEIS + REPT:
# load_rbsp_fedu above keeps ONE energy grid (the first file's). To span the
# full E(L) range you need both instruments' energy channels on a common axis.
# Simplest robust approach: load MagEIS and REPT separately, then for each
# common time, concatenate their (energy, flux) pairs, sort by energy, and drop
# overlapping/duplicate channels -- giving one combined spectrum per record.
# Paste the FEDU variable names + units from one MagEIS and one REPT L3 file and
# I'll finalise that merge.
# ---------------------------------------------------------------------------