"""
Load RBSP-B ECT-REPT FESA (spin-averaged electron flux) near 2 MeV from
downloaded CDFs, for overlay on the radbelt1d model output.

RBSP is a *moving point*: each record is the spacecraft at some L, so this
returns a scatter in (day-of-year, L) -- not a grid. To turn it into a
gridded initial condition or boundary series, see
:func:`radbelt1d.load_rbsp.initial_condition_from_rbsp` /
:func:`radbelt1d.load_rbsp.rbsp_boundary_series` (those physics/analysis
functions stay in :mod:`radbelt1d.load_rbsp`; this module only loads and
parses the raw CDFs).

Usage:
    from radbelt1d.data_loader.rbsp_fesa import load_rbsp_fesa
    rb = load_rbsp_fesa("rbsp2017/**/*.cdf", target_E_MeV=2.0, year=2017)
    # rb["doy"], rb["L"], rb["flux"], rb["E_MeV"], rb["Lstar"], rb["mlt"]
"""

import glob
import numpy as np


def load_rbsp_fesa(pattern, target_E_MeV, year):
    import cdflib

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
    import sys
    if len(sys.argv) < 3:
        print(f"usage: python {sys.argv[0]} <cdf_glob_pattern> <year> "
              f"[target_E_MeV]")
        sys.exit(1)
    pattern = sys.argv[1]
    year = int(sys.argv[2])
    target_E_MeV = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    rb = load_rbsp_fesa(pattern, target_E_MeV, year)
    print(f"files: {rb['n_files']},  points: {rb['flux'].size}")
    print(f"FESA energy band used: {rb['E_MeV']:.3f} MeV  (target 2.0)")
    print(f"day-of-year: {rb['doy'].min():.1f} .. {rb['doy'].max():.1f}")
    print(f"L range: {rb['L'].min():.2f} .. {rb['L'].max():.2f}")
    print(f"flux range: {rb['flux'].min():.3g} .. {rb['flux'].max():.3g}")
