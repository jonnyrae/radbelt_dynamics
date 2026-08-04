"""
Verification and regression tests for radbelt1d.
================================================

Run with::

    pytest -v

Headline test: :func:`test_mms_convergence_drives_real_solver` verifies the
production solver against an exact manufactured solution at second order.

The rest lock in behaviours established during review (storage contract,
stability) plus the driver-based extensions: the multi-linear-regression engine
(:class:`LogLinearDLL`), the Murphy et al. (2023) structure, and the solver's
time-varying driver plumbing.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")   # headless-safe regardless of MPLBACKEND

import numpy as np
import pytest

from radbelt1d import (
    RadialDiffusionSolver,
    BrautigamAlbert,
    Ozeke,
    LinearTerm,
    LogLinearDLL,
    MurphyEtAl2023,
    murphy_2023,
    get_dll_model,
    initial_condition_gaussian,
    initial_condition_powerlaw,
    kp_profile_storm,
    plot_results,
    plot_dll_comparison,
)
from radbelt1d.fixed_mu import dipole_B, fixed_mu_energy, mu_from_energy, _halforbit_mask


def _no_loss(L, drivers):
    """Loss model that disables losses (tau -> inf everywhere)."""
    return np.full_like(np.asarray(L, dtype=float), np.inf)


# ---------------------------------------------------------------------------
# Method of Manufactured Solutions — exercising the production solver
# ---------------------------------------------------------------------------

def _manufactured_problem(L_min, L_max, Kp):
    """Return (f_exact, source) for a Brautigam-Albert manufactured solution."""
    k = np.pi / (L_max - L_min)
    lam = 0.1
    c = 10.0 ** (0.506 * Kp - 9.325)   # BA prefactor; D~ = c L^8

    def f_exact(L, t):
        L = np.asarray(L, dtype=float)
        return np.sin(k * (L - L_min)) * np.exp(-lam * t)

    def source(L_int, t):
        L = np.asarray(L_int, dtype=float)
        e = np.exp(-lam * t)
        s = np.sin(k * (L - L_min))
        cs = np.cos(k * (L - L_min))
        op = c * e * (8.0 * L ** 9 * k * cs - L ** 10 * k ** 2 * s)
        dfdt = -lam * s * e
        return dfdt - op

    return f_exact, source


def test_mms_convergence_drives_real_solver():
    L_min, L_max, Kp = 1.0, 7.0, 3.0
    t_total = 0.5
    f_exact, source = _manufactured_problem(L_min, L_max, Kp)

    N_list = [41, 81, 161, 321]
    errors = []
    for N_L in N_list:
        dL = (L_max - L_min) / (N_L - 1)
        dt_hours = 24.0 * 0.5 * dL
        solver = RadialDiffusionSolver(L_min, L_max, N_L, dt_hours=dt_hours,
                                       dll_model="brautigam_albert",
                                       loss_model=_no_loss)
        f0 = f_exact(solver.L, 0.0)
        res = solver.solve(t_total_days=t_total, f0=f0, Kp_func=Kp,
                           f_inner=0.0, f_outer_func=0.0, source_func=source,
                           store_every=10 ** 9, apply_mp_shadow=False)
        f_num = res["f"][-1]
        f_ref = f_exact(solver.L, res["t"][-1])
        errors.append(np.sqrt(dL * np.sum((f_num[1:-1] - f_ref[1:-1]) ** 2)))

    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.all(orders > 1.7), f"convergence too slow: orders={orders}"
    assert np.all(orders < 2.3), f"convergence suspiciously fast: orders={orders}"
    assert errors[-1] < 1e-4, f"final error too large: {errors[-1]:.2e}"


# ---------------------------------------------------------------------------
# Consistency and storage
# ---------------------------------------------------------------------------

def test_flat_steady_state_is_preserved():
    solver = RadialDiffusionSolver(L_min=2.0, L_max=6.0, N_L=81, dt_hours=1.0,
                                   dll_model="brautigam_albert", loss_model=_no_loss)
    C = 3.7
    f0 = np.full_like(solver.L, C)
    res = solver.solve(t_total_days=5.0, f0=f0, Kp_func=3.0,
                       f_inner=C, f_outer_func=C, store_every=24,
                       apply_mp_shadow=False)
    assert np.max(np.abs(res["f"][-1] - C)) < 1e-10


def test_sparse_storage_returns_true_final_state():
    common = dict(L_min=1.0, L_max=7.0, N_L=101, dt_hours=1.0,
                  dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(np.linspace(1.0, 7.0, 101),
                                    f_ref=5e-5, L_ref=6.6, n=-3.0)
    f0[:10] *= 0.01

    dense = RadialDiffusionSolver(**common).solve(
        t_total_days=2.0, f0=f0, Kp_func=4.0, store_every=1)
    sparse = RadialDiffusionSolver(**common).solve(
        t_total_days=2.0, f0=f0, Kp_func=4.0, store_every=10 ** 9)

    assert not np.allclose(sparse["f"][-1], f0), \
        "solver returned the initial condition instead of the final state"
    assert np.allclose(sparse["f"][-1], dense["f"][-1], rtol=1e-10, atol=1e-30)
    assert sparse["t"][0] == 0.0
    assert sparse["t"][-1] == pytest.approx(dense["t"][-1])


def test_storm_run_is_finite_and_nonnegative():
    solver = RadialDiffusionSolver(L_min=1.0, L_max=8.0, N_L=141,
                                   dt_hours=0.25, dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(solver.L, f_ref=5e-5, L_ref=6.6, n=-3.0)
    f0[solver.L < 2.0] *= 0.01

    t_all = np.arange(0, 10.0, solver.dt)
    Kp_all = kp_profile_storm(t_all, t_onset=2.0, t_peak=2.5,
                              Kp_quiet=2.0, Kp_max=7.0, t_decay=1.5)
    Kp_func = lambda t: float(np.interp(t, t_all, Kp_all))

    res = solver.solve(t_total_days=10.0, f0=f0, Kp_func=Kp_func,
                       f_outer_func=lambda t: 5e-5, store_every=40)
    assert np.isfinite(res["f"]).all()
    assert (res["f"] >= 0.0).all()


# ---------------------------------------------------------------------------
# Kp-based D_LL formalisms (now driver-based)
# ---------------------------------------------------------------------------

def test_brautigam_albert_matches_formula():
    L = np.array([3.0, 5.0, 6.6])
    Kp = 4.0
    expected = 10.0 ** (0.506 * Kp - 9.325) * L ** 10
    np.testing.assert_allclose(BrautigamAlbert()(L, {"Kp": Kp}), expected, rtol=1e-12)


def test_ozeke_component_toggles():
    L = np.linspace(2.0, 7.0, 20)
    d = {"Kp": 5.0}
    full = Ozeke()(L, d)
    e_only = Ozeke(include_magnetic=False)(L, d)
    b_only = Ozeke(include_electric=False)(L, d)
    np.testing.assert_allclose(e_only + b_only, full, rtol=1e-12)
    assert e_only[0] > b_only[0]
    assert np.all(Ozeke(include_electric=False, include_magnetic=False)(L, d) == 0.0)


def test_dll_string_aliases_resolve():
    assert isinstance(get_dll_model("brautigam_albert"), BrautigamAlbert)
    assert isinstance(get_dll_model("ozeke"), Ozeke)
    with pytest.raises(KeyError):
        get_dll_model("not_a_model")
    with pytest.raises(TypeError):
        get_dll_model(12345)


# ---------------------------------------------------------------------------
# Multi-linear-regression engine (Murphy et al. 2023 functional form)
# ---------------------------------------------------------------------------

def test_loglinear_dll_matches_hand_computation():
    # log10(D) = intercept + a_Lstar * L (identity norm) + a_x * x (identity norm)
    model = LogLinearDLL(
        intercept=0.5,
        terms=(LinearTerm("L_star", 1.0), LinearTerm("x", 2.0)),
    )
    L = np.array([2.0, 3.0])
    drivers = {"x": 0.25}
    expected = 10.0 ** (0.5 + 1.0 * L + 2.0 * 0.25)
    np.testing.assert_allclose(model(L, drivers), expected, rtol=1e-12)


def test_loglinear_normalization_applied():
    # With vmin=10, vmax=20, x=15 -> normalised 0.5.
    model = LogLinearDLL(intercept=0.0,
                         terms=(LinearTerm("x", 2.0, vmin=10.0, vmax=20.0),))
    L = np.array([4.0])           # no L_star term, so L only sets output shape
    out = model(L, {"x": 15.0})
    np.testing.assert_allclose(out, 10.0 ** (2.0 * 0.5), rtol=1e-12)


def test_linearterm_rejects_degenerate_normalisation():
    with pytest.raises(ValueError):
        LinearTerm("x", 1.0, vmin=5.0, vmax=5.0)


def test_loglinear_missing_driver_raises():
    model = LogLinearDLL(intercept=0.0, terms=(LinearTerm("Bz", 1.0),))
    with pytest.raises(KeyError):
        model(np.array([4.0]), {"Kp": 3.0})   # 'Bz' absent


def test_murphy_components_sum_and_toggle():
    model = murphy_2023()
    L = np.linspace(3.0, 7.0, 15)
    drivers = {"Sym_H": -50.0, "Bz": -5.0, "V": 600.0, "Pdyn": 4.0}
    total = model(L, drivers)
    b_only = MurphyEtAl2023(model.magnetic, model.electric,
                            include_electric=False)(L, drivers)
    e_only = MurphyEtAl2023(model.magnetic, model.electric,
                            include_magnetic=False)(L, drivers)
    np.testing.assert_allclose(b_only + e_only, total, rtol=1e-12)
    assert np.all(total > 0)


def test_murphy_2023_published_coefficients():
    """Guard the Table S2 transcription: pin a few coefficients exactly."""
    model = murphy_2023()
    b_terms = {t.driver: t for t in model.magnetic.terms}
    e_terms = {t.driver: t for t in model.electric.terms}
    # Magnetic component (spot checks across the table).
    assert model.magnetic.intercept == pytest.approx(-0.33823768)
    assert b_terms["L_star"].coeff == pytest.approx(4.2384115)
    assert b_terms["Sym_H"].coeff == pytest.approx(-6.0111539)
    assert b_terms["Pdyn"].coeff == pytest.approx(8.7776065)
    assert (b_terms["Sym_H"].vmin, b_terms["Sym_H"].vmax) == pytest.approx((-215.0, 78.0))
    # Electric component.
    assert model.electric.intercept == pytest.approx(-1.9675309)
    assert e_terms["L_star"].coeff == pytest.approx(4.6635730)
    assert e_terms["V"].coeff == pytest.approx(1.7016774)
    # B and E carry *independent* normalisation ranges (different data volumes).
    assert b_terms["Sym_H"].vmin != e_terms["Sym_H"].vmin


def test_murphy_2023_reproduces_paper_E_vs_B_findings():
    """Quiet: E_LL > B_LL by ~order of magnitude. Storm main phase: B_LL >= E_LL.

    These are the central qualitative results of Murphy et al. (2023).
    """
    B = murphy_2023(include_electric=False)
    E = murphy_2023(include_magnetic=False)
    L = np.array([4.0, 5.0, 6.0])

    quiet = {"Sym_H": -10.0, "Bz": 1.0, "V": 400.0, "Pdyn": 1.5}
    storm = {"Sym_H": -150.0, "Bz": -15.0, "V": 700.0, "Pdyn": 10.0}

    # Quiet: electric exceeds magnetic, by a factor of several-to-ten+.
    assert np.all(E(L, quiet) > B(L, quiet))
    assert np.all(E(L, quiet) / B(L, quiet) > 5.0)
    # Storm main phase: magnetic catches up to and exceeds electric.
    assert np.all(B(L, storm) >= E(L, storm))


# ---------------------------------------------------------------------------
# Solver driver plumbing
# ---------------------------------------------------------------------------

def test_feature_driven_model_runs_in_solver():
    """A non-Kp D_LL model runs end-to-end when its drivers are supplied."""
    model = murphy_2023()
    solver = RadialDiffusionSolver(L_min=3.0, L_max=7.0, N_L=81,
                                   dt_hours=0.5, dll_model=model)
    f0 = initial_condition_powerlaw(solver.L, f_ref=1e-4, L_ref=6.6, n=-3.0)
    drivers = {
        "Sym_H": -40.0, "Bz": -5.0, "V": 600.0, "Pdyn": 4.0,
        "Kp": 3.0,                       # still needed by the bundled loss/MP
    }
    res = solver.solve(t_total_days=2.0, f0=f0, drivers=drivers,
                       f_outer_func=lambda t: 1e-4, store_every=4)
    assert np.isfinite(res["f"]).all()
    assert (res["f"] >= 0.0).all()


def test_time_varying_driver_changes_solution():
    """Varying a solar-wind driver in time must change the result."""
    model = murphy_2023()

    def run(v_value):
        solver = RadialDiffusionSolver(L_min=3.0, L_max=7.0, N_L=81,
                                       dt_hours=0.5, dll_model=model)
        f0 = initial_condition_powerlaw(solver.L, f_ref=1e-4, L_ref=6.6, n=-3.0)
        drivers = {"Sym_H": -40.0, "Bz": -5.0, "V": v_value, "Pdyn": 4.0, "Kp": 3.0}
        return solver.solve(t_total_days=3.0, f0=f0, drivers=drivers,
                            f_outer_func=lambda t: 1e-4, store_every=10 ** 9)

    slow = run(350.0)["f"][-1]
    fast = run(750.0)["f"][-1]    # higher V -> larger D_LL -> more transport
    assert not np.allclose(slow, fast)


def test_kp_func_still_folds_into_drivers():
    """Backward-compatible Kp_func= path matches an explicit drivers={'Kp':...}."""
    common = dict(L_min=1.0, L_max=7.0, N_L=61, dt_hours=1.0,
                  dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(np.linspace(1.0, 7.0, 61),
                                    f_ref=5e-5, L_ref=6.6, n=-3.0)
    via_kpfunc = RadialDiffusionSolver(**common).solve(
        t_total_days=2.0, f0=f0, Kp_func=4.0, store_every=10 ** 9)
    via_drivers = RadialDiffusionSolver(**common).solve(
        t_total_days=2.0, f0=f0, drivers={"Kp": 4.0}, store_every=10 ** 9)
    np.testing.assert_allclose(via_kpfunc["f"][-1], via_drivers["f"][-1])


# ---------------------------------------------------------------------------
# Boundary condition module
# ---------------------------------------------------------------------------

from radbelt1d import (
    BoundaryCondition,
    TimeSeries,
    flux_to_psd,
    psd_to_flux,
    map_to_solver_boundary,
    build_boundary,
)
from datetime import datetime, timezone as _tz


def _make_ts(n=100, psd_val=1e-4, lstar_val=None):
    """Helper: build a simple constant TimeSeries."""
    t = np.linspace(0, 5.0, n)
    psd = np.full(n, psd_val)
    ls = None if lstar_val is None else np.full(n, lstar_val)
    epoch = datetime(2020, 1, 1, tzinfo=_tz.utc)
    return TimeSeries(t_days=t, psd=psd, epoch=epoch, lstar=ls,
                      E_MeV=2.0, label="test")


def test_flux_to_psd_roundtrip():
    j = np.array([100.0, 1000.0, 5000.0])
    np.testing.assert_allclose(psd_to_flux(flux_to_psd(j)), j, rtol=1e-12)


def test_flux_to_psd_physical_values():
    """At 2 MeV, p = m_e c sqrt(gamma^2-1) ≈ 1.919 MeV/c; f = j / (p^2 * 1 MeV)."""
    gamma = 1.0 + 2.0 / 0.511
    p = 0.511 * np.sqrt(gamma ** 2 - 1.0)
    j = np.array([1000.0])
    expected = 1000.0 / (p ** 2 * 1.0)
    np.testing.assert_allclose(flux_to_psd(j, E_MeV=2.0), expected, rtol=1e-10)


def test_timeseries_callable_interpolates():
    ts = _make_ts(psd_val=2e-4)
    assert ts(0.0) == pytest.approx(2e-4)
    assert ts(5.0) == pytest.approx(2e-4)
    assert ts(2.5) == pytest.approx(2e-4)  # constant → exact at midpoint


def test_timeseries_callable_clamps_outside_range():
    ts = _make_ts()
    assert ts(-1.0) == pytest.approx(ts(0.0))
    assert ts(99.0) == pytest.approx(ts(5.0))


def test_timeseries_satisfies_protocol():
    ts = _make_ts()
    assert isinstance(ts, BoundaryCondition)


def test_timeseries_smooth_reduces_variance():
    """Smoothing a noisy PSD should reduce its standard deviation."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 5, 200)
    psd = 1e-4 + 1e-5 * rng.standard_normal(200)
    ts = TimeSeries(t, psd, datetime(2020, 1, 1, tzinfo=_tz.utc))
    smoothed = ts.smooth(window_hours=1.0)
    assert smoothed.psd.std() < psd.std()


def test_map_to_solver_boundary_direct():
    """L* ≈ L_outer → PSD should pass through unchanged."""
    ts = _make_ts(psd_val=5e-5, lstar_val=6.6)
    mapped = map_to_solver_boundary(ts, L_outer=6.6)
    np.testing.assert_allclose(mapped.psd, ts.psd)


def test_map_to_solver_boundary_dropout():
    """L* well below L_outer → PSD should be attenuated (dropout)."""
    ts = _make_ts(psd_val=5e-5, lstar_val=5.5)   # 1.1 inside the boundary
    mapped = map_to_solver_boundary(ts, L_outer=6.6)
    assert np.all(mapped.psd < ts.psd)
    np.testing.assert_allclose(mapped.psd, ts.psd * 0.01)


def test_map_to_solver_boundary_extrapolation():
    """L* above L_outer → PSD scaled by (L_outer/L*)^n."""
    ts = _make_ts(psd_val=1e-4, lstar_val=7.5)
    mapped = map_to_solver_boundary(ts, L_outer=6.6, psd_gradient_n=4.0)
    expected = 1e-4 * (6.6 / 7.5) ** 4
    np.testing.assert_allclose(mapped.psd, np.full_like(mapped.psd, expected),
                                rtol=1e-10)


def test_map_to_solver_boundary_no_lstar():
    """No L* → identity (pass through)."""
    ts = _make_ts(psd_val=3e-5, lstar_val=None)
    mapped = map_to_solver_boundary(ts, L_outer=6.6)
    np.testing.assert_allclose(mapped.psd, ts.psd)


def test_build_boundary_returns_boundary_condition():
    ts = _make_ts(psd_val=1e-4, lstar_val=6.6)
    bc = build_boundary(ts, L_outer=6.6, smooth_hours=0.5)
    assert isinstance(bc, BoundaryCondition)
    assert bc(2.5) > 0.0


def test_boundary_drives_solver():
    """A TimeSeries used as f_outer_func produces a finite, non-negative result."""
    ts = _make_ts(psd_val=1e-4, lstar_val=6.6)
    bc = build_boundary(ts, L_outer=6.6, smooth_hours=0.0)
    solver = RadialDiffusionSolver(L_min=1.0, L_max=6.6, N_L=81,
                                   dt_hours=0.5, dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(solver.L, f_ref=1e-4, L_ref=6.6, n=-3.0)
    res = solver.solve(t_total_days=5.0, f0=f0, Kp_func=3.0,
                       f_outer_func=bc, store_every=10)
    assert np.isfinite(res["f"]).all()
    assert (res["f"] >= 0.0).all()


# ---------------------------------------------------------------------------
# fixed_mu: pure physics helpers (no RBSP data required)
# ---------------------------------------------------------------------------

def test_dipole_B_matches_formula():
    L = np.array([2.0, 4.0, 6.6])
    np.testing.assert_allclose(dipole_B(L), 0.312 / L ** 3, rtol=1e-12)


def test_mu_from_energy_inverts_fixed_mu_energy():
    for L in (2.0, 3.5, 5.0, 6.6):
        for mu in (100.0, 400.0, 1000.0):
            E = fixed_mu_energy(L, mu)
            assert mu_from_energy(E, L) == pytest.approx(mu, rel=1e-9)


def test_fixed_mu_energy_increases_with_mu_and_decreases_with_L():
    # Larger mu at fixed L -> larger energy.
    assert fixed_mu_energy(4.0, 800.0) > fixed_mu_energy(4.0, 200.0)
    # Same mu at larger L -> weaker B -> lower energy.
    assert fixed_mu_energy(6.0, 400.0) < fixed_mu_energy(3.0, 400.0)


def test_halforbit_mask_ignores_nan_adjacent_to_search_index():
    """Regression test: a NaN in L right next to the t0 search index (e.g. a
    fill-value record at a day-boundary CDF seam -- exactly what real RBSP
    FEDU files have) used to poison the smoothing/sign-walk and collapse the
    detected half orbit to a single point.
    """
    n = 200
    doy = np.linspace(0.0, 2.0, n)
    L = 4.0 + 2.0 * np.sin(2 * np.pi * doy / 0.375)   # ~9h synthetic orbit
    t0 = 1.0
    k = int(np.argmin(np.abs(doy - t0)))
    L_bad = L.copy()
    L_bad[k - 1] = np.nan

    mask = _halforbit_mask(doy, L_bad, t0)
    assert mask.sum() > 10, "half orbit collapsed instead of spanning a real pass"
    assert np.isfinite(L_bad[mask]).all(), "must never select the NaN record itself"


# ---------------------------------------------------------------------------
# viz: smoke tests (figures render without error)
# ---------------------------------------------------------------------------

def _quick_result(Kp=3.0):
    solver = RadialDiffusionSolver(L_min=1.0, L_max=7.0, N_L=41, dt_hours=2.0,
                                   dll_model="brautigam_albert")
    f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
    return solver, solver.solve(t_total_days=2.0, f0=f0, Kp_func=Kp,
                                store_every=4)


def test_plot_results_returns_figure():
    import matplotlib.figure
    _, result = _quick_result()
    fig = plot_results(result)
    assert isinstance(fig, matplotlib.figure.Figure)


def test_plot_dll_comparison_returns_two_figures():
    import matplotlib.figure
    _, result_a = _quick_result(Kp=2.0)
    _, result_b = _quick_result(Kp=6.0)
    fig1, fig2 = plot_dll_comparison(result_a, result_b,
                                     BrautigamAlbert(), Ozeke())
    assert isinstance(fig1, matplotlib.figure.Figure)
    assert isinstance(fig2, matplotlib.figure.Figure)
