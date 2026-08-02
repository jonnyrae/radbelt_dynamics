"""
GOES satellite outer boundary conditions for the radial diffusion solver.
=========================================================================

Downloads real-time GOES relativistic electron flux from NOAA's Space Weather
Prediction Center (SWPC) JSON endpoints, converts it to phase space density,
optionally computes L* via IRBEM/SpacePy, and returns a
:class:`~radbelt1d.boundary.BoundaryCondition` callable ready to pass to
:meth:`~radbelt1d.solver.RadialDiffusionSolver.solve`.

A parallel Kp download is provided for the solver's loss and magnetopause
models (which still read ``drivers['Kp']``).

Data sources
------------
Real-time SWPC JSON (last 6h / 1d / 3d / 7d, 5-min cadence):
  https://services.swpc.noaa.gov/json/goes/primary/integral-electrons-{period}.json
  https://services.swpc.noaa.gov/json/goes/primary/differential-electrons-{period}.json
  https://services.swpc.noaa.gov/json/planetary_k_index_1m.json

Historical archives (netCDF):
  NCEI GOES-R SEISS: https://www.ncei.noaa.gov/products/goes-r-space-environment-in-situ
  NCEI GOES 1-15:    https://www.ncei.noaa.gov/products/goes-1-15/space-weather-instruments

Optional dependency
-------------------
SpacePy/IRBEM (``pip install spacepy``) is required for accurate L*
computation at the GOES position. Without it, L* = 6.6 (dipole) is used,
which is adequate for quiet times but misses storm-time compression.

Quick start
-----------
>>> from radbelt1d.goes import GOESBoundary
>>> from radbelt1d import RadialDiffusionSolver
>>> bc = GOESBoundary.from_swpc(period='7d')
>>> solver = RadialDiffusionSolver(L_min=1.0, L_max=6.6, N_L=113)
>>> result = solver.solve(
...     t_total_days=bc.t_total_days,
...     f0=bc.initial_condition(solver.L),
...     f_outer_func=bc.boundary,
...     drivers={'Kp': bc.kp_func},
... )
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray

from .boundary import (
    BoundaryCondition,
    TimeSeries,
    build_boundary,
    flux_to_psd,
    L_GEO,
)

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    import urllib.request as _urllib_request
    _HAS_REQUESTS = False

try:
    import spacepy.time as _spt
    import spacepy.coordinates as _spc
    import spacepy.irbempy as _ib
    HAS_IRBEM = True
except ImportError:
    HAS_IRBEM = False


# ---------------------------------------------------------------------------
# GOES satellite metadata
# ---------------------------------------------------------------------------

#: Geographic longitudes (degrees East) for GOES geostationary spacecraft.
GOES_LONGITUDES: dict[int, float] = {
    16: -75.2,    # GOES-East  (decommissioned 2025)
    17: -137.2,   # GOES-West  (decommissioned 2023)
    18: -137.2,   # GOES-West  (operational)
    19: -75.2,    # GOES-East  (operational)
}

#: SWPC JSON base URL.
_SWPC_BASE = "https://services.swpc.noaa.gov/json"

_INTEGRAL_URLS: dict[str, str] = {
    period: f"{_SWPC_BASE}/goes/primary/integral-electrons-{label}.json"
    for period, label in [("6h", "6-hour"), ("1d", "1-day"),
                           ("3d", "3-day"), ("7d", "7-day")]
}
_DIFFERENTIAL_URLS: dict[str, str] = {
    period: f"{_SWPC_BASE}/goes/primary/differential-electrons-{label}.json"
    for period, label in [("6h", "6-hour"), ("1d", "1-day"),
                           ("3d", "3-day"), ("7d", "7-day")]
}
_KP_URL = f"{_SWPC_BASE}/planetary_k_index_1m.json"


# ---------------------------------------------------------------------------
# HTTP fetch with simple file cache
# ---------------------------------------------------------------------------

def _fetch_json(url: str, cache_dir: Union[str, Path] = "goes_cache",
                cache_hours: float = 1.0) -> list | dict:
    """Download JSON from *url* with a simple file cache.

    Re-downloads only if the cached file is older than *cache_hours*.
    Falls back to a stale cache if the network is unavailable.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / url.split("/")[-1]

    if cache_path.exists():
        age_hours = (datetime.now(timezone.utc) -
                     datetime.fromtimestamp(cache_path.stat().st_mtime,
                                            tz=timezone.utc)
                     ).total_seconds() / 3600
        if age_hours < cache_hours:
            print(f"  Using cached: {cache_path}")
            return json.loads(cache_path.read_text())

    print(f"  Downloading: {url}")
    try:
        if _HAS_REQUESTS:
            resp = _requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        else:
            with _urllib_request.urlopen(url, timeout=30) as r:
                data = json.loads(r.read().decode())
        cache_path.write_text(json.dumps(data))
        return data
    except Exception as exc:
        if cache_path.exists():
            print(f"  Network error ({exc}); using stale cache: {cache_path}")
            return json.loads(cache_path.read_text())
        raise


# ---------------------------------------------------------------------------
# SWPC JSON parsers
# ---------------------------------------------------------------------------

def _parse_datetime(s: str) -> Optional[datetime]:
    try:
        s = s.replace("T", " ").replace("Z", "").strip()
        return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def download_integral_electrons(
        period: str = "7d",
        cache_dir: Union[str, Path] = "goes_cache",
        cache_hours: float = 1.0,
) -> tuple[NDArray, NDArray, int]:
    """Download GOES >2 MeV integral electron flux from SWPC.

    Parameters
    ----------
    period : str
        Time window: ``'6h'``, ``'1d'``, ``'3d'``, or ``'7d'``.
    cache_dir, cache_hours
        Passed to the HTTP fetch cache.

    Returns
    -------
    times : ndarray of datetime
    flux : ndarray
        Integral flux >2 MeV in electrons / (cm² s sr).
    satellite : int
        GOES satellite number.
    """
    if period not in _INTEGRAL_URLS:
        raise ValueError(f"period must be one of {list(_INTEGRAL_URLS)}; "
                         f"got '{period}'.")
    data = _fetch_json(_INTEGRAL_URLS[period], cache_dir, cache_hours)

    times, flux, sat = [], [], None
    for rec in data:
        energy = rec.get("energy", "")
        if ">=2" not in energy and ">2" not in energy:
            continue
        t = _parse_datetime(rec.get("time_tag", ""))
        j = rec.get("flux")
        if t is None or j is None or j < 0:
            continue
        times.append(t)
        flux.append(float(j))
        if sat is None:
            sat = rec.get("satellite", 18)

    if not times:
        raise RuntimeError("No >2 MeV records found in SWPC response.")

    order = np.argsort(times)
    times = np.array(times)[order]
    flux = np.array(flux)[order]
    sat = int(sat) if isinstance(sat, (int, float)) else 18
    print(f"  GOES-{sat} >2 MeV: {len(flux)} points, "
          f"{times[0]:%Y-%m-%d %H:%M} – {times[-1]:%Y-%m-%d %H:%M} UTC")
    return times, flux, sat


def download_differential_electrons(
        period: str = "7d",
        cache_dir: Union[str, Path] = "goes_cache",
        cache_hours: float = 1.0,
) -> dict[str, dict]:
    """Download GOES differential electron flux (all channels) from SWPC.

    Returns
    -------
    channels : dict
        ``{channel_name: {'times': ndarray, 'flux': ndarray,
                           'energy': str}}``
    """
    if period not in _DIFFERENTIAL_URLS:
        raise ValueError(f"period must be one of {list(_DIFFERENTIAL_URLS)}; "
                         f"got '{period}'.")
    data = _fetch_json(_DIFFERENTIAL_URLS[period], cache_dir, cache_hours)

    channels: dict[str, dict] = {}
    for rec in data:
        ch = rec.get("channel", "")
        t = _parse_datetime(rec.get("time_tag", ""))
        j = rec.get("flux")
        if t is None or j is None or j < 0:
            continue
        if ch not in channels:
            channels[ch] = {"times": [], "flux": [],
                            "energy": rec.get("energy", "")}
        channels[ch]["times"].append(t)
        channels[ch]["flux"].append(float(j))

    for ch in channels:
        order = np.argsort(channels[ch]["times"])
        channels[ch]["times"] = np.array(channels[ch]["times"])[order]
        channels[ch]["flux"] = np.array(channels[ch]["flux"])[order]

    print(f"  Differential channels: {list(channels)}")
    return channels


def download_kp_index(
        cache_dir: Union[str, Path] = "goes_cache",
        cache_hours: float = 1.0,
) -> tuple[NDArray, NDArray]:
    """Download the SWPC planetary Kp index (last 7 days, 1-min cadence).

    Returns
    -------
    times : ndarray of datetime
    kp : ndarray of float
    """
    data = _fetch_json(_KP_URL, cache_dir, cache_hours)
    times, kp_vals = [], []
    for rec in data:
        t = _parse_datetime(rec.get("time_tag", ""))
        kp = rec.get("kp_index")
        if t is None or kp is None:
            continue
        times.append(t)
        kp_vals.append(float(kp))
    if not times:
        raise RuntimeError("No Kp records found in SWPC response.")
    order = np.argsort(times)
    times = np.array(times)[order]
    kp_vals = np.array(kp_vals)[order]
    print(f"  Kp: {len(kp_vals)} points, "
          f"{times[0]:%Y-%m-%d %H:%M} – {times[-1]:%Y-%m-%d %H:%M} UTC")
    return times, kp_vals


# ---------------------------------------------------------------------------
# IRBEM L* at GOES
# ---------------------------------------------------------------------------

def goes_position_geo(satellite: int = 18) -> tuple[float, float, float]:
    """Return GOES GEO Cartesian position (R_E) for a geosynchronous satellite.

    GOES sits in a circular equatorial geosynchronous orbit at 6.6 R_E; its
    geographic longitude is fixed (see :data:`GOES_LONGITUDES`).
    """
    lon_rad = np.radians(GOES_LONGITUDES.get(satellite, -75.2))
    x = L_GEO * np.cos(lon_rad)
    y = L_GEO * np.sin(lon_rad)
    z = 0.0
    return x, y, z


def compute_lstar_irbem(
        times: NDArray,
        satellite: int = 18,
        ext_mag: str = "T89",
        alpha_deg: float = 90.0,
        batch_size: int = 50,
) -> NDArray[np.floating]:
    """Compute L* at a GOES satellite position for a series of times via IRBEM.

    Requires SpacePy (``pip install spacepy``). Falls back to L* = 6.6 if
    IRBEM is not available.

    Parameters
    ----------
    times : ndarray of datetime
        UTC measurement times.
    satellite : int
        GOES satellite number (determines longitude from :data:`GOES_LONGITUDES`).
    ext_mag : str
        Tsyganenko external field model: ``'T89'`` (Kp-driven, fastest),
        ``'T96'``, ``'T01STORM'``, or ``'TS04'``.
    alpha_deg : float
        Equatorial pitch angle in degrees (90° = locally mirroring).
    batch_size : int
        Number of times per IRBEM batch call.

    Returns
    -------
    lstar : ndarray
        L* values; NaN where the field line is open.
    """
    if not HAS_IRBEM:
        print("  IRBEM not available — using L* = 6.6 (install spacepy for "
              "accurate L*).")
        return np.full(len(times), L_GEO)

    n = len(times)
    lstar = np.full(n, np.nan)
    x, y, z = goes_position_geo(satellite)
    print(f"  Computing L* for {n} times via IRBEM ({ext_mag}), "
          f"GOES-{satellite} at GEO ({x:.2f}, {y:.2f}, {z:.2f}) R_E…")

    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        batch = [t.replace(tzinfo=None) if t.tzinfo else t
                 for t in times[i0:i1]]
        try:
            ticks = _spt.Ticktock(batch)
            coords = _spc.Coords([[x, y, z]] * len(batch), "GEO", "car")
            res = _ib.get_Lstar(ticks, coords, [alpha_deg],
                                extMag=ext_mag, options=[1, 0, 3, 0, 0])
            ls = res["Lstar"][:, 0]
            ls[ls < 0] = np.nan
            lstar[i0:i1] = ls
        except Exception as exc:
            print(f"    Batch {i0}–{i1} failed: {exc}")

    valid = np.isfinite(lstar).sum()
    if valid == 0:
        print("  WARNING: No valid L* computed; falling back to 6.6.")
        lstar[:] = L_GEO
    else:
        print(f"  L* range: {np.nanmin(lstar):.2f} – {np.nanmax(lstar):.2f} "
              f"({valid}/{n} valid)")
    return lstar


# ---------------------------------------------------------------------------
# GOESBoundary — the high-level object
# ---------------------------------------------------------------------------

@dataclass
class GOESBoundary:
    """A ready-to-use boundary condition built from GOES electron flux data.

    The two attributes needed by the solver are exposed directly:

    * :attr:`boundary` — a :class:`~radbelt1d.boundary.BoundaryCondition`
      callable ``f(t_days) -> float``.
    * :attr:`kp_func` — a callable ``Kp(t_days) -> float`` for the solver's
      loss and magnetopause models.

    ``t_days`` is measured in days from :attr:`epoch` (= ``t_start``).

    Build via the :meth:`from_swpc` class method::

        bc = GOESBoundary.from_swpc(period='7d', compute_lstar=False)
        result = solver.solve(
            t_total_days=bc.t_total_days,
            f0=bc.initial_condition(solver.L),
            f_outer_func=bc.boundary,
            drivers={'Kp': bc.kp_func},
        )

    Attributes
    ----------
    boundary : BoundaryCondition
        Callable outer boundary PSD.
    kp_func : callable
        Callable Kp(t_days).
    epoch : datetime
        UTC reference time (t_days = 0).
    t_total_days : float
        Length of the observational window in days.
    satellite : int
        GOES satellite number.
    E_MeV : float
        Representative energy used for the flux → PSD conversion.
    raw : TimeSeries
        Unsmoothed, unmapped PSD time series (for inspection/plotting).
    lstar : ndarray or None
        L* at the satellite position (if computed).
    kp_times : ndarray of datetime
    kp_values : ndarray
    """

    boundary: BoundaryCondition
    kp_func: object               # callable(t_days) -> float
    epoch: datetime
    t_total_days: float
    satellite: int
    E_MeV: float
    raw: TimeSeries
    lstar: Optional[NDArray[np.floating]]
    kp_times: NDArray
    kp_values: NDArray[np.floating]

    def initial_condition(
            self, L_grid: NDArray[np.floating],
            n_powerlaw: float = 4.0,
            inner_attenuation: float = 0.01,
            inner_L: float = 2.0,
    ) -> NDArray[np.floating]:
        """Power-law initial PSD derived from the boundary value at t = 0.

        ``f(L, 0) = f_outer(0) × (L / L_outer)^n_powerlaw``

        with additional attenuation below ``inner_L``.  This is a simple,
        physically motivated initial condition; replace it with a measured
        PSD profile (e.g. from Van Allen Probes) for a more accurate run.

        Parameters
        ----------
        L_grid : ndarray
            Solver L* grid.
        n_powerlaw : float
            Radial PSD gradient exponent (default 4).
        inner_attenuation, inner_L : float
            Multiply PSD by ``inner_attenuation`` below ``inner_L``.

        Returns
        -------
        f0 : ndarray
        """
        L_outer = float(L_grid[-1])
        f_outer_0 = self.boundary(0.0)
        f0 = f_outer_0 * (L_grid / L_outer) ** n_powerlaw
        f0[L_grid < inner_L] *= inner_attenuation
        return f0

    @classmethod
    def from_swpc(
            cls,
            period: str = "7d",
            E_MeV: float = 2.0,
            delta_E_MeV: float = 1.0,
            L_outer: float = L_GEO,
            smooth_hours: float = 1.0,
            compute_lstar: bool = False,
            ext_mag: str = "T89",
            lstar_subsample: int = 6,
            cache_dir: Union[str, Path] = "goes_cache",
            cache_hours: float = 1.0,
    ) -> "GOESBoundary":
        """Download real-time GOES data from SWPC and build a boundary.

        Parameters
        ----------
        period : str
            SWPC data window: ``'6h'``, ``'1d'``, ``'3d'``, or ``'7d'``.
        E_MeV : float
            Representative energy (MeV) for flux → PSD conversion.
        delta_E_MeV : float
            Effective energy width for the integral channel (default 1 MeV).
        L_outer : float
            Solver outer boundary L*. Used for L*-aware mapping when
            ``compute_lstar=True``.
        smooth_hours : float
            Running-mean smoothing window in hours (0 to skip).
        compute_lstar : bool
            If True and SpacePy/IRBEM is installed, compute proper L* at the
            GOES position. Falls back to 6.6 if IRBEM is unavailable.
        ext_mag : str
            External field model for IRBEM (``'T89'``, ``'T96'``, ``'TS04'``).
        lstar_subsample : int
            Sub-sample GOES times by this factor before calling IRBEM (every
            ``lstar_subsample``-th point), then interpolate back. Keeps the
            IRBEM runtime manageable for 7-day, 5-min cadence data (2016 pts).
            Default of 6 gives one L* evaluation per 30 min.
        cache_dir, cache_hours
            HTTP cache location and maximum age.

        Returns
        -------
        GOESBoundary
        """
        print("=" * 65)
        print("  GOES Data-Driven Boundary  (SWPC real-time)")
        print("=" * 65)

        print("\n[1/3] Downloading GOES electron flux…")
        flux_times, flux_vals, satellite = download_integral_electrons(
            period, cache_dir, cache_hours)

        print("\n[2/3] Downloading Kp index…")
        kp_times, kp_vals = download_kp_index(cache_dir, cache_hours)

        # --- common time window ---
        t_start = max(flux_times[0], kp_times[0])
        t_end = min(flux_times[-1], kp_times[-1])
        t_total = (t_end - t_start).total_seconds() / 86400.0
        print(f"\n  Window: {t_start:%Y-%m-%d %H:%M} – "
              f"{t_end:%Y-%m-%d %H:%M} UTC  ({t_total:.2f} days)")

        flux_t_days = np.array(
            [(t - t_start).total_seconds() / 86400 for t in flux_times])
        kp_t_days = np.array(
            [(t - t_start).total_seconds() / 86400 for t in kp_times])

        # --- flux → PSD ---
        psd = flux_to_psd(flux_vals, E_MeV=E_MeV, delta_E_MeV=delta_E_MeV)

        # --- optional L* via IRBEM ---
        print("\n[3/3] Computing L* and building boundary…")
        lstar: Optional[NDArray] = None
        if compute_lstar:
            sub_idx = np.arange(0, len(flux_times), max(lstar_subsample, 1))
            ls_sub = compute_lstar_irbem(flux_times[sub_idx], satellite,
                                         ext_mag=ext_mag)
            # interpolate back to full cadence, fill NaN gaps with 6.6
            lstar = np.interp(flux_t_days,
                              flux_t_days[sub_idx], ls_sub,
                              left=ls_sub[0], right=ls_sub[-1])
        else:
            lstar = np.full(len(flux_t_days), L_GEO)
            print(f"  L* = {L_GEO} (dipole approximation; "
                  f"set compute_lstar=True for IRBEM)")

        raw_ts = TimeSeries(
            t_days=flux_t_days,
            psd=psd,
            epoch=t_start,
            lstar=lstar,
            E_MeV=E_MeV,
            label=f"GOES-{satellite} >{E_MeV:.0f} MeV",
        )

        boundary = build_boundary(raw_ts, L_outer=L_outer,
                                  smooth_hours=smooth_hours)

        # --- Kp callable ---
        kp_arr = np.clip(kp_vals, 0.0, 9.0)

        def kp_func(t_days: float, _t=kp_t_days, _k=kp_arr) -> float:
            return float(np.interp(t_days, _t, _k,
                                   left=_k[0], right=_k[-1]))

        print(f"\n  Boundary ready. PSD range: "
              f"{boundary.psd.min():.2e} – {boundary.psd.max():.2e} "
              f"(c/MeV/cm)³")

        return cls(
            boundary=boundary,
            kp_func=kp_func,
            epoch=t_start,
            t_total_days=t_total,
            satellite=satellite,
            E_MeV=E_MeV,
            raw=raw_ts,
            lstar=lstar,
            kp_times=kp_times,
            kp_values=kp_vals,
        )
