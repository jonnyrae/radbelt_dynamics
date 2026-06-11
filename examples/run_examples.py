"""
Example simulations for the radbelt1d package.
==============================================

Requires the package to be installed (``pip install -e .`` from the repo root).
Run all demos::

    python examples/run_examples.py

Figures are written to ``examples/figures/`` (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radbelt1d import (
    RadialDiffusionSolver,
    BrautigamAlbert,
    Ozeke,
    murphy_2023,
    initial_condition_gaussian,
    initial_condition_powerlaw,
    kp_profile_storm,
    plot_results,
    plot_dll_comparison,
)

FIG_DIR = Path(__file__).resolve().parent / "figures"


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


def run_quiet_time():
    """Quiet-time radial diffusion at constant Kp = 2."""
    print("\n" + "=" * 60)
    print("SIMULATION 1: Quiet-Time Radial Diffusion (Kp = 2)")
    print("=" * 60)
    solver = RadialDiffusionSolver(L_min=1.0, L_max=7.0, N_L=121,
                                   dt_hours=0.5, dll_model="brautigam_albert")
    f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
    result = solver.solve(t_total_days=10.0, f0=f0, Kp_func=2.0, store_every=20)
    fig = plot_results(result, "Quiet-Time Diffusion (Kp=2, Brautigam-Albert D_LL)")
    _save(fig, "quiet_time_diffusion.png")
    return result


def run_storm_time():
    """Storm with a time-varying Kp profile and enhanced outer boundary."""
    print("\n" + "=" * 60)
    print("SIMULATION 2: Geomagnetic Storm (Kp 2 -> 7 -> 2)")
    print("=" * 60)
    solver = RadialDiffusionSolver(L_min=1.0, L_max=8.0, N_L=141,
                                   dt_hours=0.25, dll_model="brautigam_albert")
    f0 = initial_condition_powerlaw(solver.L, f_ref=5e-5, L_ref=6.6, n=-3.0)
    f0[solver.L < 2.0] *= 0.01

    t_all = np.arange(0, 10.0, solver.dt)
    Kp_all = kp_profile_storm(t_all, t_onset=2.0, t_peak=2.5,
                              Kp_quiet=2.0, Kp_max=7.0, t_decay=1.5)

    def Kp_func(t):
        return float(np.interp(t, t_all, Kp_all))

    def f_outer(t):
        return 5e-5 * (1.0 + 0.5 * max(Kp_func(t) - 3.0, 0.0))

    result = solver.solve(t_total_days=10.0, f0=f0, Kp_func=Kp_func,
                          f_outer_func=f_outer, store_every=40)
    fig = plot_results(result, "Storm-Time Diffusion (Kp 2 -> 7 -> 2)")
    _save(fig, "storm_time_diffusion.png")
    return result


def run_dll_comparison():
    """Compare Brautigam-Albert vs Ozeke D_LL on identical grids and ICs."""
    print("\n" + "=" * 60)
    print("SIMULATION 3: D_LL Model Comparison (Kp-based)")
    print("=" * 60)
    model_a, model_b = BrautigamAlbert(), Ozeke()
    results = {}
    for key, model in [("a", model_a), ("b", model_b)]:
        solver = RadialDiffusionSolver(L_min=1.0, L_max=7.0, N_L=121,
                                       dt_hours=0.5, dll_model=model)
        f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
        results[key] = solver.solve(t_total_days=5.0, f0=f0, Kp_func=4.0,
                                    store_every=20)
    fig_psd, fig_coef = plot_dll_comparison(results["a"], results["b"],
                                            model_a, model_b,
                                            snap_times=[0.0, 1.0, 2.5, 5.0])
    _save(fig_psd, "dll_comparison_psd.png")
    _save(fig_coef, "dll_comparison_coefficients.png")
    return results


def _synthetic_storm_drivers(solver):
    """Callable solar-wind / geomagnetic drivers for a synthetic storm.

    Includes Kp because the bundled loss and magnetopause models read it.
    """
    t = np.arange(0, 7.0, solver.dt)
    storm = np.exp(-0.5 * ((t - 2.5) / 0.6) ** 2)
    V = 400.0 + 350.0 * storm
    Bz = -2.0 - 12.0 * storm
    Pdyn = 1.5 + 8.0 * storm
    Sym_H = -10.0 - 120.0 * storm
    Kp = kp_profile_storm(t, t_onset=2.0, t_peak=2.6, Kp_quiet=2.0,
                          Kp_max=7.0, t_decay=1.2)

    def interp(arr):
        return lambda tt, _a=arr: float(np.interp(tt, t, _a))

    return {"V": interp(V), "Bz": interp(Bz), "Pdyn": interp(Pdyn),
            "Sym_H": interp(Sym_H), "Kp": interp(Kp)}


def run_feature_driven_diffusion():
    """Feature-driven D_LL using the Murphy et al. (2023) model (Table S2)."""
    print("\n" + "=" * 60)
    print("SIMULATION 4: Feature-Driven D_LL (Murphy et al. 2023)")
    print("  drivers: Sym-H, Bz, V, Pdyn (Table S2 coefficients)")
    print("=" * 60)
    model = murphy_2023()
    solver = RadialDiffusionSolver(L_min=3.0, L_max=7.0, N_L=81,
                                   dt_hours=0.5, dll_model=model)
    f0 = initial_condition_powerlaw(solver.L, f_ref=5e-5, L_ref=6.6, n=-3.0)
    drivers = _synthetic_storm_drivers(solver)
    result = solver.solve(t_total_days=7.0, f0=f0, drivers=drivers,
                          f_outer_func=lambda t: 5e-5, store_every=8)
    fig = plot_results(
        result,
        "Feature-Driven Diffusion (Murphy et al. 2023)\n"
        "D_LL driven by synthetic Sym-H, Bz, V, Pdyn")
    _save(fig, "feature_driven_diffusion.png")
    return result


if __name__ == "__main__":
    print("radbelt1d — example simulations")
    print("=" * 60)
    run_quiet_time()
    run_storm_time()
    run_dll_comparison()
    run_feature_driven_diffusion()
    print("\nAll simulations complete.")
