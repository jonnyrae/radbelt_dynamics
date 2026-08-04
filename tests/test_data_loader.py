"""
Tests for radbelt1d.data_loader -- download/parse code for external sources.
==============================================================================

Run with::

    pytest -v tests/test_data_loader.py

Everything here is network-free by design: OMNI2 parsing is exercised
against an embedded real-format sample, the MagEIS per-record-energy-grid
fix is exercised as a pure function, the RBSP FEDU download's ``max_days``
guard is checked before any network I/O would occur, and the shared HTTP
fetch-with-cache helper is exercised against a local temp file.
"""

from __future__ import annotations

from datetime import datetime, timezone as _tz

import numpy as np
import pytest

from radbelt1d import RadialDiffusionSolver, initial_condition_powerlaw
from radbelt1d.data_loader._http import fetch_cached
from radbelt1d.data_loader.omni import parse_omni2_text, OMNIData
from radbelt1d.data_loader.rbsp_fedu import (
    _select_representative_energy,
    download_rbsp_fedu_range,
)


# ---------------------------------------------------------------------------
# omni: OMNI2 parser and OMNIData (no network required)
# ---------------------------------------------------------------------------

#: Two real rows from omni2_2017.dat (hours 0-1), plus a third, hand-derived
#: row (hour 2) with several columns swapped to their documented fill values,
#: to exercise NaN conversion. Column order/count matches _OMNI2_FIELDS
#: exactly (55 columns); exact spacing doesn't matter since the parser
#: splits on whitespace.
_OMNI2_SAMPLE = """\
2017   1  0 2502 51 52  55  35   7.1   6.4 -21.2 191.0  -5.8  -1.1  -2.3  -0.5  -2.5   0.1   3.0   0.8   2.8   0.9  184960.   7.1  552.   4.0  -2.3 0.044  4.25   12535.   0.4    6.   1.7   0.6 0.003   1.38   1.84  10.4 33  12   -12  132 999999.99 99999.99 99999.99     0.17     0.09     0.06 -1  18  70.1   0.6   -81    51  6.4
2017   1  1 2502 51 52  61  37   6.5   5.8 -34.2 197.0  -4.6  -1.4  -3.3  -0.6  -3.5   0.6   2.6   1.6   1.5   1.3  182557.   6.8  556.   4.3  -1.0 0.048  4.18   21464.   0.6   10.   0.9   1.2 0.005   1.95   2.08  11.2 33  12   -12  329 999999.99 99999.99 99999.99     0.18     0.09     0.07 -1  18  70.1   1.3  -240    89  6.7
2017   1  2 2502 51 52  55  35   7.1   6.4 -21.2 191.0  -5.8  -1.1  -2.3  -0.5  999.9   0.1   3.0   0.8   2.8   0.9  184960. 999.9 9999.   4.0  -2.3 0.044  99.99   12535.   0.4    6.   1.7   0.6 0.003   1.38   1.84  10.4 99  12 99999 132 999999.99 99999.99 99999.99     0.17     0.09     0.06 -1  18  70.1   0.6   -81    51  6.4
"""


def test_parse_omni2_text_matches_real_values():
    out = parse_omni2_text(_OMNI2_SAMPLE, 2017)
    np.testing.assert_array_equal(
        out["time"][:2],
        np.array(["2017-01-01T00:00:00", "2017-01-01T01:00:00"],
                 dtype="datetime64[s]"))
    np.testing.assert_allclose(out["kp"][:2], [3.3, 3.3])
    np.testing.assert_allclose(out["bz_gsm"][:2], [-2.5, -3.5])
    np.testing.assert_allclose(out["dst"][:2], [-12.0, -12.0])
    np.testing.assert_allclose(out["plasma_speed"][:2], [552.0, 556.0])
    np.testing.assert_allclose(out["flow_pressure"][:2], [4.25, 4.18])


def test_parse_omni2_text_fill_values_become_nan():
    out = parse_omni2_text(_OMNI2_SAMPLE, 2017)
    # Row index 2 (hour=2) was built with fill sentinels in these columns.
    assert np.isnan(out["bz_gsm"][2])
    assert np.isnan(out["proton_density"][2])
    assert np.isnan(out["plasma_speed"][2])
    assert np.isnan(out["flow_pressure"][2])
    assert np.isnan(out["kp"][2])
    assert np.isnan(out["dst"][2])
    # Untouched columns on that same row must NOT be converted to NaN.
    assert np.isfinite(out["b_mag_avg"][2])
    assert out["b_mag_avg"][2] == pytest.approx(7.1)


def test_parse_omni2_text_rejects_wrong_column_count():
    with pytest.raises(ValueError):
        parse_omni2_text("2017 1 0 1 2 3\n", 2017)


def _make_omni_data(use_dst_as_sym_h=True):
    fields = parse_omni2_text(_OMNI2_SAMPLE, 2017)
    time = fields.pop("time")
    epoch = datetime(2017, 1, 1, tzinfo=_tz.utc)
    t_days = (time - time[0]) / np.timedelta64(1, "D")
    return OMNIData(time=time, epoch=epoch, t_days=t_days, fields=fields)


def test_omnidata_field_attribute_access():
    omni = _make_omni_data()
    np.testing.assert_allclose(omni.kp[:2], [3.3, 3.3])
    with pytest.raises(AttributeError):
        omni.not_a_real_field


def test_omnidata_drivers_keys_and_values():
    omni = _make_omni_data()
    drivers = omni.drivers(use_dst_as_sym_h=True)
    assert set(drivers) == {"Kp", "Bz", "V", "Pdyn", "Sym_H"}
    assert drivers["Kp"](0.0) == pytest.approx(3.3)
    assert drivers["Bz"](0.0) == pytest.approx(-2.5)
    assert drivers["Sym_H"](0.0) == pytest.approx(-12.0)


def test_omnidata_drivers_without_sym_h():
    omni = _make_omni_data()
    drivers = omni.drivers(use_dst_as_sym_h=False)
    assert set(drivers) == {"Kp", "Bz", "V", "Pdyn"}


def test_omnidata_driver_arrays_shapes():
    omni = _make_omni_data()
    arrays = omni.driver_arrays()
    assert set(arrays) == {"Kp", "Bz", "V", "Pdyn", "Sym_H"}
    for name, (t, v) in arrays.items():
        assert t.shape == v.shape == omni.t_days.shape


def test_omnidata_drivers_feed_the_solver():
    """OMNIData.drivers() plugs directly into solver.solve(drivers=...)."""
    omni = _make_omni_data()
    solver = RadialDiffusionSolver(L_min=1.0, L_max=7.0, N_L=41, dt_hours=1.0,
                                   dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(solver.L, f_ref=1e-4, L_ref=6.6, n=-3.0)
    res = solver.solve(t_total_days=float(omni.t_days[-1]), f0=f0,
                       drivers=omni.drivers(), store_every=10 ** 9)
    assert np.isfinite(res["f"]).all()
    assert (res["f"] >= 0.0).all()


# ---------------------------------------------------------------------------
# rbsp_fedu: MagEIS's real per-record energy grid (no CDF/network required)
# ---------------------------------------------------------------------------

def test_select_representative_energy_passes_through_1d():
    """REPT's fixed 1D energy grid is returned unchanged."""
    energy_1d = np.array([1.8, 2.1, 2.6, 3.4])
    out = _select_representative_energy(energy_1d)
    np.testing.assert_array_equal(out, energy_1d)


def test_select_representative_energy_collapses_2d_grid():
    """Real MagEIS L3 FEDU_Energy is (n_records, n_energy) -- collapse to 1D."""
    fill = -1e31
    energy_2d = np.array([
        [fill, fill, fill, fill],          # leading bad record (should be skipped)
        [31.9, 54.4, 75.2, 101.6],         # first fully-finite record
        [31.8, 54.3, 75.0, 101.5],         # slight calibration drift
    ])
    out = _select_representative_energy(energy_2d)
    assert out.ndim == 1
    np.testing.assert_array_equal(out, energy_2d[1])


def test_select_representative_energy_falls_back_when_all_bad():
    """If every record is fill, don't crash -- fall back to the first row."""
    fill = -1e31
    energy_2d = np.full((3, 4), fill)
    out = _select_representative_energy(energy_2d)
    np.testing.assert_array_equal(out, energy_2d[0])


# ---------------------------------------------------------------------------
# rbsp_fedu: download_rbsp_fedu_range's max_days guard (no network required)
# ---------------------------------------------------------------------------

def test_download_rbsp_fedu_range_rejects_oversized_range(tmp_path):
    """A range longer than max_days must fail fast, before any network I/O."""
    t_start = datetime(2017, 1, 1, tzinfo=_tz.utc)
    t_end = datetime(2017, 7, 1, tzinfo=_tz.utc)   # ~181 days
    with pytest.raises(ValueError, match="max_days"):
        download_rbsp_fedu_range(t_start, t_end, cache_dir=tmp_path, max_days=31)


def test_download_rbsp_fedu_range_rejects_bad_order(tmp_path):
    t_start = datetime(2017, 9, 2, tzinfo=_tz.utc)
    t_end = datetime(2017, 9, 1, tzinfo=_tz.utc)
    with pytest.raises(ValueError):
        download_rbsp_fedu_range(t_start, t_end, cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# _http.fetch_cached: caching behaviour (deterministic, no real network)
# ---------------------------------------------------------------------------

def _forbid_network(monkeypatch):
    """Monkeypatch the fetch layer to raise if it's ever actually called,
    so a passing test proves the network path was never reached."""
    import radbelt1d.data_loader._http as http_mod

    def _raise(*args, **kwargs):
        raise AssertionError("fetch_cached attempted a network call")

    if http_mod._HAS_REQUESTS:
        monkeypatch.setattr(http_mod._requests, "get", _raise)
    else:
        monkeypatch.setattr(http_mod._urllib_request, "urlopen", _raise)


def test_fetch_cached_reuses_fresh_file_without_network(tmp_path, monkeypatch):
    """A cache file younger than cache_hours must be served without any
    network attempt."""
    _forbid_network(monkeypatch)
    cache_path = tmp_path / "cached.txt"
    cache_path.write_text("cached content")
    result = fetch_cached("http://example.invalid/data", cache_path,
                          cache_hours=24.0, binary=False)
    assert result == "cached content"


def test_fetch_cached_binary_roundtrip(tmp_path, monkeypatch):
    _forbid_network(monkeypatch)
    cache_path = tmp_path / "cached.bin"
    cache_path.write_bytes(b"\x00\x01\x02binary")
    result = fetch_cached("http://example.invalid/data", cache_path,
                          cache_hours=24.0, binary=True)
    assert result == b"\x00\x01\x02binary"


def test_fetch_cached_stale_falls_back_on_network_error(tmp_path, monkeypatch):
    """An expired cache with a failing network falls back to the stale copy
    rather than raising."""
    import os
    import radbelt1d.data_loader._http as http_mod

    cache_path = tmp_path / "stale.txt"
    cache_path.write_text("stale content")
    os.utime(cache_path, (0, 0))   # force the cache to look expired (epoch)

    def _raise(*args, **kwargs):
        raise ConnectionError("simulated network failure")

    if http_mod._HAS_REQUESTS:
        monkeypatch.setattr(http_mod._requests, "get", _raise)
    else:
        monkeypatch.setattr(http_mod._urllib_request, "urlopen", _raise)

    result = fetch_cached("http://example.invalid/data", cache_path,
                          cache_hours=1.0, binary=False)
    assert result == "stale content"
