"""
RBSP ECT MagEIS+REPT FEDU (pitch-angle-resolved, Level-3) loader.
====================================================================

Two ways to get a merged, 90-degree FEDU spectrum (see :func:`load_rbsp_fedu`
for the returned shape):

* **Local files already on disk** -- :func:`load_rbsp_fedu` (unchanged
  behaviour/signature from before this module existed), given glob patterns
  for each instrument.
* **Download on demand** -- :func:`download_rbsp_fedu_range`, which fetches
  (and locally caches) the needed daily CDFs directly from NASA SPDF, then
  calls the same merge logic.

Data source
-----------
One file per day, per instrument, filename versions vary unpredictably day
to day (confirmed against the real 2017 directory listings -- REPT alone
has 3 different version strings across just one year, MagEIS has 10), so
this module discovers the exact filename per day from the (cached)
directory listing rather than guessing a fixed pattern::

    https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbspb/l3/ect/rept/sectors/rel03/{year}/
    https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbspb/l3/ect/mageis/sectors/rel03/{year}/

Format, confirmed directly (not just from documentation) against real
``rbspb_rel03_ect-rept-sci-l3_20170101_v5.2.0.cdf`` and
``rbspb_rel03_ect-mageis-l3_20170101_v7.0.0.cdf`` samples::

    FEDU shape (time, alpha, energy); both have an exact 90-deg alpha bin.
    MagEIS: FEDU_CORR, energy in keV, flux per keV  -> converted to MeV here.
    REPT  : FEDU,      energy in MeV, flux per MeV.

One real-data wrinkle this loader handles that a naive reading of the
format wouldn't catch: MagEIS's ``FEDU_Energy`` is **time-varying**
(shape ``(n_records, n_energy)``, not a fixed 1D array) -- channel energies
drift slightly with calibration/gain state. This loader uses one
representative energy grid per file (the first fully-finite record); the
existing cross-*file* regridding step (:func:`_regrid_energy`, for when
consecutive days' grids differ) then absorbs any residual drift the same
way it always has. REPT's energy grid is a fixed 1D array and needs no such
handling.

Download volume and the ``max_days`` guard
-------------------------------------------
Unlike :mod:`radbelt1d.data_loader.goes` (one rolling-window API call) or
:mod:`radbelt1d.data_loader.omni` (one file per *year*, ~1-2 MB), RBSP L3
files are one file per *day* per instrument, at ~30-50 MB each. A 6-month
range would be roughly 180 days x 2 instruments x ~40 MB =~ 14+ GB.
:func:`download_rbsp_fedu_range` refuses ranges longer than ``max_days``
(default 31, i.e. about a month) unless you explicitly raise it, so a typo'd
date range can't silently trigger a multi-GB download.
"""

from __future__ import annotations

import glob
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from ._cache import default_cache_dir
from ._http import fetch_cached

_FILL = -1e30          # CDF fill is ~-1e31; treat anything this negative as bad


# ---------------------------------------------------------------------------
# One file -> arrays
# ---------------------------------------------------------------------------

def _select_representative_energy(energy: np.ndarray) -> np.ndarray:
    """Collapse a (possibly per-record) energy grid to one 1D representative row.

    REPT's ``FEDU_Energy`` is a fixed 1D array (returned unchanged). The
    real MagEIS L3 ``FEDU_Energy`` is 2D, ``(n_records, n_energy)`` --
    channel energies drift slightly record to record with calibration/gain
    state. This picks the first fully-finite (non-fill) record as a single
    representative grid; pure function, no I/O, so it's directly unit
    testable without a real CDF file.
    """
    energy = np.asarray(energy, dtype=float)
    if energy.ndim == 1:
        return energy
    good_rows = np.all(np.isfinite(energy) & (energy > _FILL), axis=1)
    ref_idx = int(np.argmax(good_rows)) if good_rows.any() else 0
    return energy[ref_idx]


def _load_fedu_file(path, fedu_var, energy_unit, year):
    """One L3 file -> dict(doy[N], L[N], energy[nE] MeV, flux[N,nE] at 90 deg)."""
    import cdflib
    cdf = cdflib.CDF(path)
    fedu = np.asarray(cdf.varget(fedu_var), float)          # (time, alpha, energy)
    energy = _select_representative_energy(np.asarray(cdf.varget("FEDU_Energy"), float))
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
    L_star = np.asarray(cdf.varget("L_star"), float)
    L_star = np.where(L_star > _FILL, L_star, np.nan)                      # mask fill in L
    return dict(doy=doy, L_star=L_star, energy=energy, flux=spec)


def _load_instrument(files_or_pattern, fedu_var, energy_unit, year):
    """All matching files -> one time-concatenated dict, sorted by time.

    *files_or_pattern* is either a glob pattern (str) or an explicit
    iterable of file paths -- the latter is what
    :func:`download_rbsp_fedu_range` uses, so merging only ever touches the
    files it just resolved for the requested date range, never whatever
    else happens to be sitting in the cache directory.
    """
    if isinstance(files_or_pattern, str):
        files = sorted(glob.glob(files_or_pattern, recursive=True))
    else:
        files = sorted(str(f) for f in files_or_pattern)
    if not files:
        raise FileNotFoundError(f"no FEDU files found for {files_or_pattern!r}")
    energy_ref = None
    doy_all, L_star_all, flux_all = [], [], []
    for f in files:
        d = _load_fedu_file(f, fedu_var, energy_unit, year)
        if energy_ref is None:
            energy_ref = d["energy"]
        elif d["energy"].shape != energy_ref.shape or not np.allclose(d["energy"], energy_ref):
            # energy grid should be stable within an instrument; interpolate if not
            d["flux"] = _regrid_energy(d["energy"], d["flux"], energy_ref)
            
        doy_all.append(d["doy"]); L_star_all.append(d["L_star"]); flux_all.append(d["flux"])
    doy = np.concatenate(doy_all); L_star = np.concatenate(L_star_all)
    flux = np.concatenate(flux_all, axis=0)
    o = np.argsort(doy)
    return dict(doy=doy[o], L_star=L_star[o], energy=energy_ref, flux=flux[o])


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


def load_rbsp_fedu(mageis_glob, rept_glob, year, prefer="mageis"):
    """Merged 90-deg FEDU spectrum from MagEIS (FEDU_CORR) + REPT (FEDU).

    *mageis_glob*/*rept_glob* are each either a glob pattern (str) matching
    local CDFs, or an explicit iterable of file paths.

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
        lo_e, lo_f, base_doy, base_L_star = mag["energy"], mag["flux"], mag["doy"], mag["L_star"]
        add_e, add_src = rep["energy"][hi], (rep["doy"], rep["flux"][:, hi])
    else:
        cross = rep["energy"].min()
        lo = mag["energy"] < cross
        lo_e, lo_f, base_doy, base_L_star = mag["energy"][lo], mag["flux"][:, lo], mag["doy"], mag["L_star"]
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
    return dict(doy=base_doy, L_star=base_L_star, energy=energy, flux=flux)


# ---------------------------------------------------------------------------
# Download on demand
# ---------------------------------------------------------------------------

_RBSP_BASE = "https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbspb/l3/ect"
_INSTRUMENT_DIR = {
    "rept": f"{_RBSP_BASE}/rept/sectors/rel03/{{year}}/",
    "mageis": f"{_RBSP_BASE}/mageis/sectors/rel03/{{year}}/",
}
_FILENAME_PATTERN = {
    "rept": r"rbspb_rel03_ect-rept-sci-l3_{date}_v[\d.]+\.cdf",
    "mageis": r"rbspb_rel03_ect-mageis-l3_{date}_v[\d.]+\.cdf",
}
_FEDU_VAR = {"rept": "FEDU", "mageis": "FEDU_CORR"}
_ENERGY_UNIT = {"rept": "MeV", "mageis": "keV"}
#: Rough per-day file size (MB), only used to size the max_days warning message.
_APPROX_MB_PER_DAY = {"rept": 50, "mageis": 40}


def _daterange(t_start: datetime, t_end: datetime):
    d = t_start.date()
    end = t_end.date()
    while d <= end:
        yield d
        d += timedelta(days=1)


def _discover_filename(instrument: str, day, cache_dir: Path,
                       cache_hours: float) -> Optional[str]:
    """Return the exact filename for *instrument* on *day*, or None if missing.

    Filenames carry a version suffix that varies unpredictably day to day
    (confirmed against the real SPDF directory listings), so this fetches
    (and caches) the year's directory-listing HTML and searches it, rather
    than guessing a fixed version string.
    """
    year = day.year
    dir_url = _INSTRUMENT_DIR[instrument].format(year=year)
    index_path = cache_dir / f"_index_{instrument}_{year}.html"
    index_text = fetch_cached(dir_url, index_path, cache_hours, binary=False,
                              label=f"{instrument} {year} index")
    pattern = _FILENAME_PATTERN[instrument].format(date=day.strftime("%Y%m%d"))
    match = re.search(pattern, index_text)
    return match.group(0) if match else None


def _download_one_day(instrument: str, day, cache_dir: Path,
                      cache_hours: float) -> Optional[Path]:
    filename = _discover_filename(instrument, day, cache_dir, cache_hours)
    if filename is None:
        return None
    dir_url = _INSTRUMENT_DIR[instrument].format(year=day.year)
    local_path = cache_dir / instrument / filename
    fetch_cached(dir_url + filename, local_path, cache_hours, binary=True,
                label=f"{instrument} {day:%Y-%m-%d}")
    return local_path


def download_rbsp_fedu_range(t_start: datetime, t_end: datetime,
                             cache_dir: Optional[Union[str, Path]] = None,
                             cache_hours: float = 24.0 * 30,
                             max_days: int = 31,
                             prefer: str = "mageis") -> dict:
    """Download (with caching), then merge, MagEIS+REPT FEDU for ``[t_start, t_end]``.

    One CDF per day per instrument is discovered (via the real, cached
    directory listing -- see the module docstring) and downloaded into a
    predictable, package-anchored ``data_cache/rbsp_fedu_cache/`` directory
    (unless *cache_dir* is given), then merged with the same logic as
    :func:`load_rbsp_fedu`. Missing days (instrument off, data gaps) are
    skipped, not treated as errors.

    *max_days* (default 31, about a month) guards against an oversized
    range firing off a very large download by accident -- RBSP L3 files are
    one-per-day per instrument at ~30-50 MB each. Pass a larger value
    explicitly if you really want a longer range.

    Returns the same ``dict(doy, L, energy, flux)`` shape as
    :func:`load_rbsp_fedu`, ready for
    :func:`radbelt1d.fixed_mu.initial_condition_fixed_mu`,
    :func:`radbelt1d.fixed_mu.fixed_mu_boundary_series`, or
    :func:`radbelt1d.sweep.run_mu_sweep`.
    """
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be after t_start ({t_start})")

    n_days = (t_end.date() - t_start.date()).days + 1
    if n_days > max_days:
        est_gb = n_days * sum(_APPROX_MB_PER_DAY.values()) / 1000.0
        raise ValueError(
            f"requested range spans {n_days} days (> max_days={max_days}). "
            f"RBSP L3 FEDU files are one file PER DAY per instrument "
            f"(~{_APPROX_MB_PER_DAY['mageis']}-{_APPROX_MB_PER_DAY['rept']} MB "
            f"each), so this would download roughly {est_gb:.1f} GB. Pass a "
            f"larger max_days= explicitly if you really want this range."
        )

    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir("rbsp_fedu_cache")

    mageis_files, rept_files = [], []
    for day in _daterange(t_start, t_end):
        p = _download_one_day("mageis", day, cache_dir, cache_hours)
        if p is not None:
            mageis_files.append(p)
        p = _download_one_day("rept", day, cache_dir, cache_hours)
        if p is not None:
            rept_files.append(p)

    if not mageis_files:
        raise RuntimeError(f"no MagEIS FEDU files found in [{t_start}, {t_end}]")
    if not rept_files:
        raise RuntimeError(f"no REPT FEDU files found in [{t_start}, {t_end}]")

    print(f"  RBSP FEDU: {len(mageis_files)} MagEIS + {len(rept_files)} REPT "
          f"days, {t_start.date()} .. {t_end.date()}")

    return load_rbsp_fedu(mageis_files, rept_files, t_start.year, prefer=prefer)
