"""
OMNI2 low-resolution space-weather loader for the radial diffusion solver.
============================================================================

Downloads NASA's low-resolution (hourly) OMNI2 dataset and parses it into a
:class:`OMNIData` object exposing every field for general time-series
visualisation, plus ready-to-use ``drivers()``/``driver_arrays()`` for the
`D_LL` formalisms (:mod:`radbelt1d.diffusion`) and the bundled loss /
magnetopause models, which read ``Kp``, ``Bz``, ``V``, ``Pdyn``, and
(approximately -- see below) ``Sym_H``.

Data source
-----------
One file per calendar year, hourly cadence, plain whitespace-separated
columns, no header rows::

    https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat

Format description (55 columns, units, and fill/sentinel values per
column)::

    https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text

Column positions and fill values used here were confirmed directly against
a live sample of ``omni2_2017.dat``, not assumed from the text description
alone.

Sym_H caveat
------------
This low-resolution file does **not** contain Sym-H (that index only
exists in NASA's separate *high*-resolution 1-min/5-min OMNI dataset, a
different URL and format). :meth:`OMNIData.drivers` optionally exposes
hourly **Dst** under the key ``"Sym_H"`` as an approximate stand-in --
Dst and Sym-H measure the same physical quantity (the symmetric ring
current disturbance) at different cadences, and hourly Dst is a common
first-order substitute, but it measurably **understates rapid storm-onset
excursions** relative to the true 1-min Sym-H index that
:func:`radbelt1d.diffusion.murphy_2023` was actually fit against. Treat
results driven this way as illustrative, not a precise reproduction of a
Sym-H-driven run.

Optional dependency
--------------------
``requests`` (``pip install -e ".[goes]"``) is used if available for
downloading; falls back to the standard library's ``urllib`` otherwise,
exactly like :mod:`radbelt1d.data_loader.goes`. Either way, no extra
dependency is required to use this module.

Quick start
-----------
>>> from datetime import datetime, timezone
>>> from radbelt1d.data_loader.omni import OMNIData
>>> omni = OMNIData.from_range(
...     datetime(2017, 9, 1, tzinfo=timezone.utc),
...     datetime(2017, 10, 1, tzinfo=timezone.utc))
>>> drivers = omni.drivers()   # {"Kp": ..., "Bz": ..., "V": ..., "Pdyn": ..., "Sym_H": ...}
>>> result = solver.solve(t_total_days=omni.t_days[-1], f0=f0, drivers=drivers)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ._cache import default_cache_dir
from ._http import fetch_cached


_OMNI_BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"


# ---------------------------------------------------------------------------
# Column layout (confirmed against omni2.text and a live omni2_2017.dat sample)
# ---------------------------------------------------------------------------

#: ``(name, fill_value)`` for every OMNI2 column, in file order. ``None``
#: means the column has no documented fill/sentinel (either an index field,
#: or a flag where every value -- including 0 -- is meaningful).
_OMNI2_FIELDS: tuple[tuple[str, Optional[float]], ...] = (
    ("year", None),
    ("day", None),
    ("hour", None),
    ("bartels_rotation", 9999),
    ("imf_spacecraft_id", 99),
    ("plasma_spacecraft_id", 99),
    ("n_points_imf", 999),
    ("n_points_plasma", 999),
    ("b_mag_avg", 999.9),
    ("b_vector_mag", 999.9),
    ("b_lat_gse", 999.9),
    ("b_lon_gse", 999.9),
    ("bx_gse_gsm", 999.9),
    ("by_gse", 999.9),
    ("bz_gse", 999.9),
    ("by_gsm", 999.9),
    ("bz_gsm", 999.9),
    ("sigma_b_mag", 999.9),
    ("sigma_b_vector", 999.9),
    ("sigma_bx", 999.9),
    ("sigma_by", 999.9),
    ("sigma_bz", 999.9),
    ("proton_temp", 9999999.0),
    ("proton_density", 999.9),
    ("plasma_speed", 9999.0),
    ("plasma_flow_lon", 999.9),
    ("plasma_flow_lat", 999.9),
    ("na_np_ratio", 9.999),
    ("flow_pressure", 99.99),
    ("sigma_t", 9999999.0),
    ("sigma_n", 999.9),
    ("sigma_v", 9999.0),
    ("sigma_phi_v", 999.9),
    ("sigma_theta_v", 999.9),
    ("sigma_na_np", 9.999),
    ("electric_field", 999.99),
    ("plasma_beta", 999.99),
    ("alfven_mach", 999.9),
    ("kp", 99),                       # stored as Kp x 10; divided out below
    ("sunspot_number", 999),
    ("dst", 99999),
    ("ae", 9999),
    ("proton_flux_gt1MeV", 999999.99),
    ("proton_flux_gt2MeV", 99999.99),
    ("proton_flux_gt4MeV", 99999.99),
    ("proton_flux_gt10MeV", 99999.99),
    ("proton_flux_gt30MeV", 99999.99),
    ("proton_flux_gt60MeV", 99999.99),
    ("flag", None),                  # -1, 0-6: 0 is a valid flag, not a fill
    ("ap_index", 999),
    ("f10_7", 999.9),
    ("pc_n_index", 999.9),
    ("al_index", 99999),
    ("au_index", 99999),
    ("magnetosonic_mach", 99.9),
)


def parse_omni2_text(text: str, year: int) -> dict[str, NDArray]:
    """Parse the raw contents of an ``omni2_{year}.dat`` file.

    Pure function, no network access -- safe to unit-test directly with a
    small embedded sample. Returns a dict keyed by every field name in
    :data:`_OMNI2_FIELDS` (fill values replaced with ``NaN``, ``kp``
    divided by 10 to its usual decimal form), plus ``time``
    (``datetime64[s]``, built from year + day-of-year + hour).
    """
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no data rows found for year {year}")

    n_fields = len(_OMNI2_FIELDS)
    cols = np.array(rows, dtype=float)
    if cols.shape[1] != n_fields:
        raise ValueError(
            f"expected {n_fields} columns, got {cols.shape[1]} "
            f"(year {year}); OMNI2 format may have changed."
        )

    out: dict[str, NDArray] = {}
    for j, (name, fill) in enumerate(_OMNI2_FIELDS):
        values = cols[:, j]
        if fill is not None:
            values = np.where(values == fill, np.nan, values)
        out[name] = values

    out["kp"] = out["kp"] / 10.0

    ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
    day_of_year = out.pop("day")
    hour = out.pop("hour")
    out["time"] = (ref
                   + (day_of_year - 1.0).astype("timedelta64[D]")
                   + hour.astype("timedelta64[h]"))
    return out


# ---------------------------------------------------------------------------
# Download with a simple file cache
# ---------------------------------------------------------------------------

def download_omni2_year(year: int, cache_dir: Optional[Union[str, Path]] = None,
                        cache_hours: float = 24.0 * 30) -> dict[str, NDArray]:
    """Download (or reuse a cached copy of) one year of OMNI2 data, parsed.

    If *cache_dir* is ``None`` (default), resolves to a predictable,
    package-anchored ``data_cache/omni_cache`` directory (see
    :func:`radbelt1d.data_loader._cache.default_cache_dir`) rather than one
    relative to the current working directory, so repeated runs from
    different directories (a script vs. a notebook, say) share one cache
    instead of each creating their own copy. *cache_hours* defaults to 30
    days -- a past calendar year's finalized OMNI2 file doesn't change.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir("omni_cache")
    cache_path = cache_dir / f"omni2_{year}.dat"
    url = f"{_OMNI_BASE}/omni2_{year}.dat"
    text = fetch_cached(url, cache_path, cache_hours, binary=False)
    return parse_omni2_text(text, year)


# ---------------------------------------------------------------------------
# OMNIData -- the high-level object
# ---------------------------------------------------------------------------

# A driver value is either a constant or a function of time (days); matches
# radbelt1d.solver.DriverValue.
DriverValue = Union[float, Callable[[float], float]]

#: The field names exposed as solver drivers, and the driver name they map to.
_DRIVER_FIELD_MAP: dict[str, str] = {
    "Kp": "kp",
    "Bz": "bz_gsm",
    "V": "plasma_speed",
    "Pdyn": "flow_pressure",
}


@dataclass
class OMNIData:
    """Parsed OMNI2 hourly data over a requested time window.

    Every field in :data:`_OMNI2_FIELDS` (minus ``day``/``hour``, folded
    into ``time``) is available as an attribute -- e.g. ``.kp``, ``.dst``,
    ``.bz_gsm``, ``.plasma_speed``, ``.flow_pressure``, ``.proton_density``,
    ``.ae``, ``.al_index``, ``.au_index``, ``.f10_7``, and so on -- for
    general space-weather time-series visualisation, not just the handful
    the solver needs.

    Attributes
    ----------
    time : ndarray of datetime64[s]
        UTC timestamp of each hourly record.
    epoch : datetime
        UTC time corresponding to ``t_days = 0`` (the requested window's
        start, by default).
    t_days : ndarray
        Time of each record, in days since ``epoch`` -- directly usable as
        a solver ``t_total_days`` axis when a run starts at ``epoch``.
    fields : dict[str, ndarray]
        All parsed fields, keyed by name (also available as attributes via
        :meth:`__getattr__`).
    """

    time: NDArray
    epoch: datetime
    t_days: NDArray
    fields: dict[str, NDArray] = field(repr=False)

    def __getattr__(self, name: str) -> NDArray:
        try:
            return self.fields[name]
        except KeyError:
            raise AttributeError(
                f"'OMNIData' has no field '{name}'; available fields: "
                f"{', '.join(sorted(self.fields))}"
            ) from None

    def _interp(self, field_name: str) -> Callable[[float], float]:
        """Build a ``t_days -> value`` interpolator, skipping data gaps.

        OMNI2 fill/sentinel values become ``NaN`` in :meth:`fields`
        (preserved there for honest visualisation of gaps), but a driver fed
        to the solver must never be ``NaN`` -- one bad sample would corrupt
        the whole run. Non-finite samples are dropped before interpolating,
        matching the same pattern :mod:`radbelt1d.sweep` uses for its own
        driver interpolators.
        """
        values = self.fields[field_name]
        t_days = self.t_days
        finite = np.isfinite(values)
        t_clean, v_clean = t_days[finite], values[finite]
        return lambda t, _t=t_clean, _v=v_clean: float(np.interp(t, _t, _v))

    def drivers(self, use_dst_as_sym_h: bool = True) -> dict[str, DriverValue]:
        """Build ``{name: callable(t_days) -> float}`` for ``solver.solve(drivers=...)``.

        Always includes ``Kp``, ``Bz``, ``V``, ``Pdyn``. If
        ``use_dst_as_sym_h`` (default), also includes ``Sym_H`` built from
        hourly ``Dst`` -- see the module docstring's caveat: this is an
        approximation, not the true 1-min Sym-H index.
        """
        out = {name: self._interp(field_name)
               for name, field_name in _DRIVER_FIELD_MAP.items()}
        if use_dst_as_sym_h:
            out["Sym_H"] = self._interp("dst")
        return out

    def driver_arrays(self, use_dst_as_sym_h: bool = True
                      ) -> dict[str, tuple[NDArray, NDArray]]:
        """Build ``{name: (t_days, values)}`` -- the raw-array form used by
        :func:`radbelt1d.sweep.run_mu_sweep`'s ``driver_data=`` argument.
        """
        out = {name: (self.t_days, self.fields[field_name])
               for name, field_name in _DRIVER_FIELD_MAP.items()}
        if use_dst_as_sym_h:
            out["Sym_H"] = (self.t_days, self.fields["dst"])
        return out

    @classmethod
    def from_range(cls, t_start: datetime, t_end: datetime,
                   cache_dir: Optional[Union[str, Path]] = None,
                   cache_hours: float = 24.0 * 30) -> "OMNIData":
        """Download/parse OMNI2 data spanning ``[t_start, t_end]``.

        Fetches every calendar year the range touches (via
        :func:`download_omni2_year`, each independently cached), concatenates
        them, and slices to the requested window. ``epoch = t_start``, so
        the returned ``t_days`` lines up directly with a solver run that
        starts at ``t_start``. ``cache_dir=None`` (default) uses a
        predictable, package-anchored ``data_cache/omni_cache`` directory --
        the same folder regardless of whether this is called from a script or a
        notebook, and regardless of their working directory.
        """
        if t_end <= t_start:
            raise ValueError(f"t_end ({t_end}) must be after t_start ({t_start})")

        years = range(t_start.year, t_end.year + 1)
        per_year = [download_omni2_year(y, cache_dir, cache_hours) for y in years]

        field_names = [name for name, _ in _OMNI2_FIELDS
                       if name not in ("day", "hour")]
        merged: dict[str, NDArray] = {
            name: np.concatenate([y[name] for y in per_year])
            for name in field_names
        }
        time = np.concatenate([y["time"] for y in per_year])
        order = np.argsort(time)
        time = time[order]
        merged = {name: values[order] for name, values in merged.items()}

        t_start64 = np.datetime64(t_start.replace(tzinfo=None) if t_start.tzinfo
                                  else t_start)
        t_end64 = np.datetime64(t_end.replace(tzinfo=None) if t_end.tzinfo
                                else t_end)
        mask = (time >= t_start64) & (time <= t_end64)
        if not mask.any():
            raise ValueError(
                f"no OMNI2 records found in [{t_start}, {t_end}]")

        time = time[mask]
        fields_sliced = {name: values[mask] for name, values in merged.items()}
        t_days = (time - t_start64) / np.timedelta64(1, "D")

        print(f"  OMNI2: {mask.sum()} hourly records, "
              f"{t_start.date()} .. {t_end.date()}")

        return cls(time=time, epoch=t_start, t_days=t_days, fields=fields_sliced)
